"""Part B, Task 4: Reconcile SQL answers against pandas and DuckDB, and benchmark q07 and q08.

Note on rounding: SQLite rounds halves away from zero while pandas (IEEE 754) rounds halves to the
even digit, so on an exact half the two engines can differ by 0.01 (for example, S1861 in q08 is
SQLite -15.63 vs pandas -15.62). Comparisons therefore use tolerance 0.01 + 1e-9.
"""
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def load_queries(path="queries.sql"):
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def frames_match(sql_df, other_df, tol=TOL):
    if list(sql_df.columns) != list(other_df.columns):
        return False
    if len(sql_df) != len(other_df):
        return False
    a = sql_df.reset_index(drop=True)
    b = other_df.reset_index(drop=True)
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            av = a[col].to_numpy(dtype=float)
            bv = b[col].to_numpy(dtype=float)
            if not np.allclose(av, bv, atol=tol, rtol=0, equal_nan=True):
                return False
        else:
            if not (a[col].fillna("").astype(str) == b[col].fillna("").astype(str)).all():
                return False
    return True


def pandas_q02(plans, subscribers):
    merged = plans.merge(subscribers, on="plan_id", how="inner")
    out = (
        merged.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_sum=("churned", "sum"),
        )
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = (100.0 * out["churn_sum"] / out["subscribers"]).round(2)
    return out[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]


def pandas_q03(plans, subscribers):
    merged = plans.merge(subscribers[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    out = (
        merged.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    return out[["plan_id", "plan_name", "subscribers"]]


def pandas_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subscribers):
    df = subscribers[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    df = df.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    df["city_avg_charges_inr"] = df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    out = df.loc[df["row_num"] <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)
    return out[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]]


def pandas_q08(monthly_usage):
    df = monthly_usage.sort_values(["subscriber_id", "month"], ascending=[True, True]).copy()
    g = df.groupby("subscriber_id")["data_gb"]
    df["usage_sep_gb"] = g.shift(1)
    df["usage_3m_avg_gb"] = g.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df["usage_change_pct"] = (100.0 * (df["data_gb"] - df["usage_sep_gb"]) / df["usage_sep_gb"]).round(2)
    df["usage_3m_avg_gb"] = df["usage_3m_avg_gb"].round(2)
    out = df.loc[df["month"] == "2026-10"].sort_values("subscriber_id").reset_index(drop=True)
    out = out.rename(columns={"data_gb": "usage_oct_gb"})
    return out[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]


def duckdb_q07(subscribers):
    q = """
        WITH ranked AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
            FROM subscribers
        )
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
        FROM ranked
        WHERE row_num <= 3
        ORDER BY city ASC, row_num ASC
    """
    return duckdb.sql(q).df()


def duckdb_q08(monthly_usage):
    q = """
        WITH windowed AS (
            SELECT
                subscriber_id,
                month,
                data_gb AS usage_oct_gb,
                LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ASC) AS usage_sep_gb,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month ASC
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS usage_3m_raw
            FROM monthly_usage
        )
        SELECT
            subscriber_id,
            usage_oct_gb,
            usage_sep_gb,
            ROUND(100.0 * (usage_oct_gb - usage_sep_gb) / usage_sep_gb, 2) AS usage_change_pct,
            ROUND(usage_3m_raw, 2) AS usage_3m_avg_gb
        FROM windowed
        WHERE month = '2026-10'
        ORDER BY subscriber_id ASC
    """
    return duckdb.sql(q).df()


def main():
    # Copy q09_features to outputs/subscriber_features.csv
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    try:
        plans = pd.read_sql_query("SELECT * FROM plans", con)
        subscribers = pd.read_sql_query("SELECT * FROM subscribers", con)
        tickets = pd.read_sql_query("SELECT * FROM tickets", con)
        monthly_usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)
        queries = load_queries()

        # Unpaged count for q01
        q01_unpaged = pd.read_sql_query(
            """SELECT subscriber_id FROM subscribers
               WHERE city IN ('Delhi', 'Pune')
                 AND monthly_charges_inr BETWEEN 600 AND 900
                 AND name LIKE 'A%'""",
            con,
        )
        with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
            f.write(f"{len(q01_unpaged)}\n")

        # Reconciliation
        rec_rows = []
        checks = [
            ("q02_plan_summary", "pandas", lambda: pandas_q02(plans, subscribers)),
            ("q03_plan_leftjoin", "pandas", lambda: pandas_q03(plans, subscribers)),
            ("q05_set_operations", "pandas", lambda: pandas_q05(tickets)),
            ("q07_top_per_city", "pandas", lambda: pandas_q07(subscribers)),
            ("q08_usage_trend", "pandas", lambda: pandas_q08(monthly_usage)),
            ("q07_top_per_city", "duckdb", lambda: duckdb_q07(subscribers)),
        ]
        for qname, engine, fn in checks:
            sql_df = pd.read_csv(f"outputs/sql_{qname}.csv")
            other_df = fn()
            ok = frames_match(sql_df, other_df)
            rec_rows.append({
                "query": qname,
                "engine": engine,
                "rows_sql": len(sql_df),
                "rows_other": len(other_df),
                "match": ok,
            })

        rec_df = pd.DataFrame(rec_rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])
        rec_df.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

        # Timing comparison for q07 and q08 across SQLite, pandas, DuckDB
        timings = []
        for qname, pd_fn, duck_fn in [
            ("q07_top_per_city", lambda: pandas_q07(subscribers), lambda: duckdb_q07(subscribers)),
            ("q08_usage_trend", lambda: pandas_q08(monthly_usage), lambda: duckdb_q08(monthly_usage)),
        ]:
            t0 = time.perf_counter()
            pd.read_sql_query(queries[qname], con)
            timings.append({"engine": "sqlite", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

            t0 = time.perf_counter()
            pd_fn()
            timings.append({"engine": "pandas", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

            t0 = time.perf_counter()
            duck_fn()
            timings.append({"engine": "duckdb", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

        timing_df = pd.DataFrame(timings, columns=["engine", "query", "seconds"])
        timing_df.to_csv("outputs/engine_comparison.csv", index=False)
    finally:
        con.close()

    print("Reconciliation:\n", rec_df.to_string(index=False))
    print("\nEngine comparison:\n", timing_df.to_string(index=False))
    print("\nq01 unpaged rows:", len(q01_unpaged))


if __name__ == "__main__":
    main()
