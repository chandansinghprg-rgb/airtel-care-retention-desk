"""Part A, Task 4: Schema validation without normalisation."""
import os
from collections import Counter

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = {"", "NA", "null", "None"}


def safe_int(value):
    try:
        return int(value), True
    except (TypeError, ValueError):
        return None, False


def safe_float(value):
    try:
        return float(value), True
    except (TypeError, ValueError):
        return None, False


def validate_record(record, schema):
    """Return a list of (field, rule) violations without normalising any value."""
    violations = []
    for field, spec in schema.items():
        raw_val = record.get(field, "")
        text = "" if raw_val is None else str(raw_val)
        if spec.get("required") and text.strip() in MISSING:
            violations.append((field, "required"))
            continue

        expected_type = spec.get("type")
        val = text
        if expected_type == "int":
            parsed, ok = safe_int(text)
            if not ok:
                violations.append((field, "type"))
                continue
            val = parsed
        elif expected_type == "float":
            parsed, ok = safe_float(text)
            if not ok:
                violations.append((field, "type"))
                continue
            val = parsed

        if "min" in spec and val < spec["min"]:
            violations.append((field, "min"))
        if "max" in spec and val > spec["max"]:
            violations.append((field, "max"))
        if "allowed" in spec and val not in spec["allowed"]:
            violations.append((field, "allowed"))
    return violations


def validate_frame(df, stage):
    counts = Counter()
    rows_with_any = 0
    for rec in df.to_dict(orient="records"):
        v = validate_record(rec, SCHEMA)
        if v:
            rows_with_any += 1
            for pair in v:
                counts[pair] += 1
    rows = [
        {"stage": stage, "field": field, "rule": rule, "violations": count}
        for (field, rule), count in sorted(counts.items())
    ]
    rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any})
    return rows


def main():
    os.makedirs("outputs", exist_ok=True)
    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    clean_df = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)

    report_rows = validate_frame(raw_df, "raw") + validate_frame(clean_df, "clean")
    report = pd.DataFrame(report_rows, columns=["stage", "field", "rule", "violations"])
    report.to_csv("outputs/validation_report.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
