"""Part E1, Tasks 2 and 3: Validated ticket extraction with feedback retries and trade-off evaluation."""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id, text, max_attempts):
    """Run up to max_attempts extraction calls with validation feedback before MESSAGE:."""
    feedback = ""
    prompt_chars = 0
    last_reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            parsed = parse(raw)
        except ValueError as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: {exc}. Return only a valid JSON object."
            continue

        problems = check(parsed)
        if problems:
            last_reason = "validation"
            feedback = f"Your previous response was invalid: {'; '.join(problems)}."
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": parsed["issue_type"],
            "urgency": parsed["urgency"],
            "prompt_chars": prompt_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": prompt_chars,
    }


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).reset_index(drop=True)

    raw_texts = tickets["text"].astype(str).tolist()
    cleaned_texts = [clean_for_prompt(t) for t in raw_texts]
    chars_before = sum(len(t) for t in raw_texts)
    chars_after = sum(len(t) for t in cleaned_texts)
    reduction_pct = round(100.0 * (chars_before - chars_after) / chars_before, 2)
    prompt_cleaning = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": reduction_pct,
    }
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(prompt_cleaning, f, indent=2)

    tradeoff_rows = []
    results_ma2 = None
    for ma in (1, 2, 3):
        res_list = [
            extract(tid, ctext, ma)
            for tid, ctext in zip(tickets["ticket_id"].tolist(), cleaned_texts)
        ]
        accepted = sum(1 for r in res_list if r["status"] == "accepted")
        rejected = len(res_list) - accepted
        total_attempts = sum(r["attempts"] for r in res_list)
        total_prompt_chars = sum(r["prompt_chars"] for r in res_list)
        tradeoff_rows.append({
            "max_attempts": ma,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": round(total_attempts / len(res_list), 4),
            "prompt_chars": total_prompt_chars,
        })
        if ma == 2:
            results_ma2 = res_list

    tradeoff_df = pd.DataFrame(tradeoff_rows)
    tradeoff_df.to_csv("outputs/extraction_tradeoff.csv", index=False)

    res_df = pd.DataFrame([
        {
            "ticket_id": r["ticket_id"],
            "status": r["status"],
            "attempts": r["attempts"],
            "failure_reason": r["failure_reason"],
            "issue_type": r["issue_type"],
            "urgency": r["urgency"],
        }
        for r in results_ma2
    ])
    res_df.to_csv("outputs/extraction_results.csv", index=False)

    # Quality check against ticket category mapping
    merged = res_df.merge(tickets[["ticket_id", "category"]], on="ticket_id", how="left")
    acc = merged.loc[merged["status"] == "accepted"].copy()
    acc["expected_issue"] = acc["category"].map(CATEGORY_MAP)
    agreement = float((acc["issue_type"] == acc["expected_issue"]).mean())
    quality = {
        "accepted": int(len(acc)),
        "issue_type_agreement": round(agreement, 4),
    }
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2)

    print("Prompt cleaning:", json.dumps(prompt_cleaning, indent=2))
    print("\nExtraction tradeoff:\n", tradeoff_df.to_string(index=False))
    print("\nExtraction quality:", json.dumps(quality, indent=2))
    print("\nmax_attempts=2 status counts:\n", res_df["status"].value_counts().to_dict())


if __name__ == "__main__":
    main()
