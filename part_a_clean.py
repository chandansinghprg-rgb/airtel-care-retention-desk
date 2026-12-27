"""Part A, Tasks 3, 5, and 6: Audit, clean subscribers/tickets/usage, and measure imputation cost."""
import hashlib
import json
import os
import random
import re

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all

MISSING = {"", "NA", "null", "None"}
CLEAN_COLS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
]
TICKET_COLS = [
    "ticket_id", "subscriber_id", "created_at", "category", "channel",
    "priority", "city", "agent_id", "resolution_hours", "text",
]


def _is_missing_series(s):
    return s.astype(str).str.strip().isin(MISSING)


def audit_subscribers(raw_path="data/raw_subscribers.csv", plans_path="data/plans.csv"):
    """Task 3: Audit raw subscribers and return the exact 14-check DataFrame."""
    raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    plans = pd.read_csv(plans_path, dtype=str, keep_default_na=False)
    valid_plans = set(plans["plan_id"].str.strip())

    exact_dups = int(raw.duplicated(keep="first").sum())
    dedup_exact = raw.drop_duplicates(keep="first")
    key_dups_after_exact = int(dedup_exact.duplicated(subset=["subscriber_id"], keep="first").sum())

    tenure_missing = _is_missing_series(raw["tenure_months"])
    charges_missing = _is_missing_series(raw["monthly_charges_inr"])
    calls_missing = _is_missing_series(raw["support_calls_30d"])
    plan_missing = _is_missing_series(raw["plan_id"])

    tenure_num = pd.to_numeric(raw["tenure_months"].where(~tenure_missing, np.nan), errors="coerce")
    charges_num = pd.to_numeric(raw["monthly_charges_inr"].where(~charges_missing, np.nan), errors="coerce")
    total_num = pd.to_numeric(raw["total_billed_inr"].where(~_is_missing_series(raw["total_billed_inr"]), np.nan), errors="coerce")

    tenure_in_range = tenure_num.notna() & (tenure_num >= 1) & (tenure_num <= 72)
    tenure_out_of_range = int((tenure_num.notna() & ~tenure_in_range).sum())
    charges_positive = charges_num.notna() & (charges_num > 0)
    charges_not_positive = int((charges_num.notna() & ~charges_positive).sum())

    eligible_billing = tenure_in_range & charges_positive & total_num.notna()
    billing_mismatch = int(
        (eligible_billing & (total_num != tenure_num * charges_num)).sum()
    )

    parsed_dates = pd.to_datetime(raw["signup_date"], format="mixed", errors="coerce")
    unparseable_dates = int(parsed_dates.isna().sum())

    plan_trimmed = raw["plan_id"].str.strip()
    unknown_plan = int((~plan_missing & ~plan_trimmed.isin(valid_plans)).sum())

    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups_after_exact),
        ("missing_tenure_months", int(tenure_missing.sum())),
        ("missing_monthly_charges_inr", int(charges_missing.sum())),
        ("missing_support_calls_30d", int(calls_missing.sum())),
        ("missing_plan_id", int(plan_missing.sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", tenure_out_of_range),
        ("monthly_charges_not_positive", charges_not_positive),
        ("billing_total_mismatch", billing_mismatch),
        ("unparseable_signup_date", unparseable_dates),
        ("unknown_plan_id", unknown_plan),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


def _collapse_spaces(val):
    return re.sub(r"\s+", " ", str(val).strip())


def _clean_contract(val):
    if pd.isna(val):
        return val
    c = str(val).lower().replace(" ", "-")
    if c == "mnth-to-month":
        return "month-to-month"
    return c


def _clean_phone(val):
    if pd.isna(val):
        return val
    digits = re.sub(r"\D", "", str(val))
    return digits[-10:]


def clean_subscribers(raw_df, valid_plans):
    """Apply cleaning rules 1-10 on a copy of raw_df; return (clean_df, rejected_rows, stats)."""
    # Rule 1: Trim every column and collapse repeated inner spaces
    df = raw_df.copy()
    for col in df.columns:
        df[col] = df[col].map(_collapse_spaces)

    # Rule 2: Turn placeholders into missing in every column except cancellation_reason
    for col in df.columns:
        if col == "cancellation_reason":
            continue
        df[col] = df[col].replace(list(MISSING), np.nan)

    # Rule 3: Normalise text fields
    df["name"] = df["name"].map(lambda x: x.title() if pd.notna(x) else x)
    df["phone"] = df["phone"].map(_clean_phone)
    df["contract"] = df["contract"].map(_clean_contract)
    df["city"] = df["city"].map(lambda x: x.title() if pd.notna(x) else x)

    # Rule 4: Drop exact duplicates (keep first), then stale subscriber_id duplicates (keep latest last_updated, tie -> later row)
    n_before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_dups_dropped = n_before_exact - len(df)

    n_before_key = len(df)
    df["_row_order"] = np.arange(len(df))
    df["_last_updated_dt"] = pd.to_datetime(df["last_updated"], format="mixed", errors="coerce")
    df = df.sort_values(["_last_updated_dt", "_row_order"], ascending=[True, True], kind="mergesort")
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last")
    df = df.sort_values("_row_order", kind="mergesort").drop(columns=["_row_order", "_last_updated_dt"]).copy()
    stale_key_dups_dropped = n_before_key - len(df)

    # Rule 5: Reject rows with missing or unknown plan_id
    rejected = []
    missing_plan_mask = df["plan_id"].isna()
    unknown_plan_mask = ~missing_plan_mask & ~df["plan_id"].isin(valid_plans)
    for sid in df.loc[missing_plan_mask, "subscriber_id"]:
        rejected.append({"entity": "subscriber", "record_id": sid, "reason": "missing_plan_id"})
    for sid in df.loc[unknown_plan_mask, "subscriber_id"]:
        rejected.append({"entity": "subscriber", "record_id": sid, "reason": "unknown_plan_id"})
    reject_mask = missing_plan_mask | unknown_plan_mask
    df = df.loc[~reject_mask].copy()
    rejected_subscribers = int(reject_mask.sum())

    # Rule 6: Convert numeric columns; invalid tenure / charges become missing
    for col in ("tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
                "retention_offer_declined", "churned"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    tenure_orig_missing = df["tenure_months"].isna()
    charges_orig_missing = df["monthly_charges_inr"].isna()
    calls_orig_missing = df["support_calls_30d"].isna()

    bad_tenure = df["tenure_months"].notna() & ((df["tenure_months"] < 1) | (df["tenure_months"] > 72))
    bad_charges = df["monthly_charges_inr"].notna() & (df["monthly_charges_inr"] <= 0)

    df.loc[bad_tenure, "tenure_months"] = np.nan
    df.loc[bad_charges, "monthly_charges_inr"] = np.nan

    # Rule 7: Impute with medians and record *_imputed flags
    df["tenure_months_imputed"] = (tenure_orig_missing | bad_tenure).astype(bool)
    df["monthly_charges_inr_imputed"] = (charges_orig_missing | bad_charges).astype(bool)
    df["support_calls_30d_imputed"] = calls_orig_missing.astype(bool)

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].median()
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(df["plan_id"].map(plan_medians))

    # Rule 8: Parse signup_date to YYYY-MM-DD
    parsed_signup = pd.to_datetime(df["signup_date"], format="mixed", errors="coerce")
    df["signup_date_invalid"] = parsed_signup.isna().astype(bool)
    df["signup_date"] = parsed_signup.dt.strftime("%Y-%m-%d").fillna("")

    # Rule 9: billing_mismatch evaluated only where neither tenure nor charges were imputed
    neither_imputed = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    df["billing_mismatch"] = (
        neither_imputed & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    ).astype(bool)

    # Rule 10: Sort by subscriber_id, cast integers, select exact column order
    df = df.sort_values("subscriber_id", kind="mergesort").reset_index(drop=True)
    for col in ("tenure_months", "support_calls_30d", "retention_offer_declined", "churned"):
        df[col] = df[col].astype(int)

    clean_df = df[CLEAN_COLS].copy()
    stats = {
        "exact_duplicates_dropped": int(exact_dups_dropped),
        "stale_key_duplicates_dropped": int(stale_key_dups_dropped),
        "rejected_subscribers": rejected_subscribers,
        "imputed_tenure_months": int(clean_df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean_df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean_df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean_df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean_df["signup_date_invalid"].sum()),
        "subscribers_out": int(len(clean_df)),
    }
    return clean_df, rejected, stats


def clean_tickets(valid_subs):
    rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    df = pd.DataFrame(rows)
    orphan_mask = ~df["subscriber_id"].isin(valid_subs)
    rejected = [
        {"entity": "ticket", "record_id": tid, "reason": "orphan_subscriber"}
        for tid in df.loc[orphan_mask, "ticket_id"]
    ]
    df = df.loc[~orphan_mask].copy()
    df["created_at"] = pd.to_datetime(df["created_at"], errors="raise").dt.strftime("%Y-%m-%dT%H:%M:%S")
    df = df.sort_values("ticket_id", kind="mergesort").reset_index(drop=True)
    df = df[TICKET_COLS].copy()
    return df, rejected


def clean_usage(valid_subs, usage_path="data/monthly_usage.csv"):
    df = pd.read_csv(usage_path)
    orphan_mask = ~df["subscriber_id"].isin(valid_subs)
    rejected = [
        {"entity": "monthly_usage", "record_id": f"{sid}|{month}", "reason": "orphan_subscriber"}
        for sid, month in zip(df.loc[orphan_mask, "subscriber_id"], df.loc[orphan_mask, "month"])
    ]
    df = df.loc[~orphan_mask].copy().reset_index(drop=True)
    return df, rejected


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_imputation_experiment(clean_subs):
    """Task 6: Hide 200 valid monthly_charges_inr values and compare MAE of three imputers."""
    valid = clean_subs.loc[~clean_subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    n = len(valid)
    rng = random.Random(7)
    hidden_idx = rng.sample(range(n), 200)
    hidden_mask = np.zeros(n, dtype=bool)
    hidden_mask[hidden_idx] = True

    train = valid.loc[~hidden_mask]
    test = valid.loc[hidden_mask]
    actual = test["monthly_charges_inr"].astype(float).to_numpy()

    g_mean = train["monthly_charges_inr"].astype(float).mean()
    g_median = train["monthly_charges_inr"].astype(float).median()
    p_medians = train.groupby("plan_id")["monthly_charges_inr"].median()
    p_pred = test["plan_id"].map(p_medians).astype(float).to_numpy()

    rows = [
        ("global_mean", float(np.mean(np.abs(actual - g_mean)))),
        ("global_median", float(np.mean(np.abs(actual - g_median)))),
        ("plan_median", float(np.mean(np.abs(actual - p_pred)))),
    ]
    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


def main():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # Task 3: Audit
    audit_df = audit_subscribers()
    audit_df.to_csv("outputs/audit_report.csv", index=False)

    # Task 5: Run cleaning twice and verify identical SHA-256 hashes
    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    valid_plans = set(plans_df["plan_id"].str.strip())

    out_subs_path = "data/clean/subscribers.csv"

    clean_subs1, rej_subs1, stats = clean_subscribers(raw_df, valid_plans)
    clean_subs1.to_csv(out_subs_path, index=False)
    sha1 = _sha256(out_subs_path)

    clean_subs2, _, _ = clean_subscribers(raw_df, valid_plans)
    clean_subs2.to_csv(out_subs_path, index=False)
    sha2 = _sha256(out_subs_path)

    assert sha1 == sha2, f"Non-repeatable cleaning: {sha1} != {sha2}"

    valid_subs = set(clean_subs2["subscriber_id"])
    clean_tickets_df, rej_tickets = clean_tickets(valid_subs)
    clean_tickets_df.to_csv("data/clean/tickets.csv", index=False)

    clean_usage_df, rej_usage = clean_usage(valid_subs)
    clean_usage_df.to_csv("data/clean/monthly_usage.csv", index=False)

    all_rejected = rej_subs1 + rej_tickets + rej_usage
    pd.DataFrame(all_rejected, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )

    clean_log = {
        **stats,
        "tickets_out": int(len(clean_tickets_df)),
        "usage_rows_out": int(len(clean_usage_df)),
        "rejected_tickets": int(len(rej_tickets)),
        "rejected_usage_rows": int(len(rej_usage)),
        "sha256_run1": sha1,
        "sha256_run2": sha2,
    }
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(clean_log, f, indent=2)

    # Task 6: Imputation experiment
    imp_df = run_imputation_experiment(clean_subs2)
    imp_df["mae_inr"] = imp_df["mae_inr"].round(2)
    imp_df.to_csv("outputs/imputation_experiment.csv", index=False)

    print("Audit complete:", len(audit_df), "checks")
    print("Clean log:", json.dumps(clean_log, indent=2))
    print("Imputation experiment:\n", imp_df.to_string(index=False))


if __name__ == "__main__":
    main()
