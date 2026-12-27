"""Part B, Tasks 1 and 2: Build SQLite database, load clean data, and prove constraints."""
import os
import sqlite3

import pandas as pd

DB_PATH = "data/care.db"


def connect_db(path=DB_PATH):
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_data(con):
    plans = pd.read_csv("data/plans.csv")
    plans.to_sql("plans", con, if_exists="append", index=False)

    subs = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    sub_rows = []
    for r in subs.to_dict(orient="records"):
        charges_val = float(r["monthly_charges_inr"])
        charges = int(charges_val) if charges_val.is_integer() else charges_val
        sub_rows.append((
            r["subscriber_id"],
            r["name"],
            r["phone"],
            r["city"],
            r["plan_id"],
            r["contract"],
            int(r["tenure_months"]),
            charges,
            int(r["support_calls_30d"]),
            1 if r["autopay"] == "Yes" else 0,
            r["signup_date"] if r["signup_date"] != "" else None,
            r["cancellation_reason"] if r["cancellation_reason"] != "" else None,
            int(r["retention_offer_declined"]),
            int(r["churned"]),
        ))
    con.executemany(
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, support_calls_30d,
            autopay, signup_date, cancellation_reason,
            retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        sub_rows,
    )

    agents = pd.read_csv("data/agents.csv")
    agents.to_sql("agents", con, if_exists="append", index=False)

    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    ticket_rows = []
    for r in tickets.to_dict(orient="records"):
        res_h = float(r["resolution_hours"]) if r["resolution_hours"] != "" else None
        ticket_rows.append((
            r["ticket_id"],
            r["subscriber_id"],
            r["created_at"],
            r["category"],
            r["channel"],
            r["priority"],
            r["city"],
            r["agent_id"],
            res_h,
            r["text"],
        ))
    con.executemany(
        """
        INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category, channel,
            priority, city, agent_id, resolution_hours, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ticket_rows,
    )

    usage = pd.read_csv("data/clean/monthly_usage.csv")
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)
    con.commit()


def run_constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]
    tests = [
        (
            "fk_unknown_plan",
            """INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, autopay,
                retention_offer_declined, churned
            ) VALUES ('S9991', 'Test User', '9000000001', 'Delhi', 'P99', 'month-to-month', 12, 299, 0, 0, 0)""",
        ),
        (
            "pk_duplicate",
            """INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, autopay,
                retention_offer_declined, churned
            ) VALUES ('S0001', 'Test Dup', '9000000002', 'Delhi', 'P01', 'month-to-month', 12, 299, 0, 0, 0)""",
        ),
        (
            "unique_phone",
            f"""INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, autopay,
                retention_offer_declined, churned
            ) VALUES ('S9992', 'Test Phone', '{existing_phone}', 'Delhi', 'P01', 'month-to-month', 12, 299, 0, 0, 0)""",
        ),
        (
            "not_null_name",
            """INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, autopay,
                retention_offer_declined, churned
            ) VALUES ('S9993', NULL, '9000000003', 'Delhi', 'P01', 'month-to-month', 12, 299, 0, 0, 0)""",
        ),
        (
            "fk_unknown_subscriber",
            """INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category, channel,
                priority, city, agent_id, resolution_hours, text
            ) VALUES ('T9999', 'S9999', '2026-10-01T10:00:00', 'billing', 'app', 'Low', 'Delhi', 'A01', 10.0, 'Test ticket')""",
        ),
    ]

    results = []
    for name, sql in tests:
        raised = False
        msg = ""
        try:
            con.execute(sql)
            msg = "unexpectedly succeeded"
        except sqlite3.IntegrityError as exc:
            raised = True
            msg = str(exc)
        finally:
            con.rollback()
        results.append({"test": name, "raised": raised, "message": msg})

    # Sixth test: defaults
    raised = False
    msg = ""
    try:
        con.execute(
            """INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, autopay,
                retention_offer_declined, churned
            ) VALUES ('S9994', 'Default Test', '9000000004', 'Delhi', 'P01', 'month-to-month', 12, 299, 0, 0, 0)"""
        )
        country, calls = con.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9994'"
        ).fetchone()
        msg = f"country={country};support_calls_30d={calls}"
    except sqlite3.IntegrityError as exc:
        raised = True
        msg = str(exc)
    finally:
        con.rollback()
    results.append({"test": "defaults", "raised": raised, "message": msg})

    return pd.DataFrame(results, columns=["test", "raised", "message"])


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    con = connect_db(DB_PATH)
    try:
        with open("schema.sql", encoding="utf-8") as f:
            con.executescript(f.read())
        con.execute("PRAGMA foreign_keys = ON")
        load_data(con)
    finally:
        con.close()

    # Re-open connection to verify FK pragma and run counts & constraint tests
    con = connect_db(DB_PATH)
    try:
        constraint_df = run_constraint_tests(con)
        constraint_df.to_csv("outputs/constraint_tests.csv", index=False)

        tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
        counts = [
            {"table": t, "rows": con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]}
            for t in tables
        ]
        counts_df = pd.DataFrame(counts, columns=["table", "rows"])
        counts_df.to_csv("outputs/db_counts.csv", index=False)
    finally:
        con.close()

    print("DB counts:\n", counts_df.to_string(index=False))
    print("\nConstraint tests:\n", constraint_df.to_string(index=False))


if __name__ == "__main__":
    main()
