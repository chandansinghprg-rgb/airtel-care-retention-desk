"""Part E5: Urgency-only vs risk-aware priority queue evaluation."""
import json
import os

import pandas as pd

URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}
QUEUE_SIZE = 25


def _distinct_churn_rate(queue_df):
    distinct = queue_df.drop_duplicates(subset=["subscriber_id"])
    return len(distinct), float(distinct["churned"].mean())


def main():
    os.makedirs("outputs", exist_ok=True)
    ext = pd.read_csv("outputs/extraction_results.csv")
    tickets = pd.read_csv("data/clean/tickets.csv", usecols=["ticket_id", "subscriber_id", "created_at"])
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv", usecols=["subscriber_id", "churned"])

    base_churn_rate = float(features["churned"].mean())

    accepted = ext.loc[ext["status"] == "accepted", ["ticket_id", "urgency", "issue_type"]].copy()
    merged = (
        accepted
        .merge(tickets, on="ticket_id", how="inner")
        .merge(scores, on="subscriber_id", how="inner")
        .merge(features, on="subscriber_id", how="inner")
    )
    merged["_urg_rank"] = merged["urgency"].map(URGENCY_ORDER)
    merged["_risk_rank"] = merged["risk_band"].map(RISK_ORDER)

    urgency_only = (
        merged.sort_values(["_urg_rank", "created_at", "ticket_id"], ascending=[True, True, True])
        .head(QUEUE_SIZE)
        .reset_index(drop=True)
    )
    risk_aware = (
        merged.sort_values(["_urg_rank", "_risk_rank", "created_at", "ticket_id"], ascending=[True, True, True, True])
        .head(QUEUE_SIZE)
        .reset_index(drop=True)
    )

    out_cols = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    risk_aware[out_cols].to_csv("outputs/priority_queue.csv", index=False)

    u_dist, u_rate = _distinct_churn_rate(urgency_only)
    r_dist, r_rate = _distinct_churn_rate(risk_aware)
    low_in_urgency = int((urgency_only["risk_band"] == "Low").sum())

    evaluation = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": u_dist,
        "urgency_only_churn_rate": round(u_rate, 4),
        "risk_aware_distinct_subscribers": r_dist,
        "risk_aware_churn_rate": round(r_rate, 4),
        "risk_aware_lift": round(r_rate / base_churn_rate, 2),
        "urgency_only_low_band_tickets": low_in_urgency,
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)

    print("Queue evaluation:", json.dumps(evaluation, indent=2))
    print("\nPriority queue head:\n", risk_aware[out_cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
