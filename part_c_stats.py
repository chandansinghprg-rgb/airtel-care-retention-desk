"""Part C: Descriptive statistics, outliers, sampling, CLT, hypothesis tests, CIs, and error rates."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed_tickets(path="data/clean/tickets.csv"):
    df = pd.read_csv(path)
    closed = df.loc[df["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    return closed


def task1_descriptives_and_outliers(closed):
    vals = closed["resolution_hours"]
    n = len(vals)
    mean = float(vals.mean())
    median = float(vals.median())
    std_sample = float(vals.std(ddof=1))
    std_pop = float(vals.std(ddof=0))
    skew = float(vals.skew())
    q1 = float(vals.quantile(0.25))
    q3 = float(vals.quantile(0.75))
    iqr = q3 - q1

    desc_rows = [
        ("n", n),
        ("mean", round(mean, 4)),
        ("median", round(median, 4)),
        ("std_sample", round(std_sample, 4)),
        ("std_population", round(std_pop, 4)),
        ("skew", round(skew, 4)),
        ("q1", round(q1, 4)),
        ("q3", round(q3, 4)),
    ]
    desc_df = pd.DataFrame(desc_rows, columns=["metric", "value"])
    desc_df.to_csv("outputs/descriptives.csv", index=False)

    z = np.abs((vals.to_numpy() - mean) / std_pop)
    outlier_rows = [
        ("IQR", 1.0, int((vals > q3 + 1.0 * iqr).sum())),
        ("IQR", 1.5, int((vals > q3 + 1.5 * iqr).sum())),
        ("IQR", 3.0, int((vals > q3 + 3.0 * iqr).sum())),
        ("z-score", 3, int((z > 3).sum())),
    ]
    outlier_df = pd.DataFrame(outlier_rows, columns=["method", "parameter", "count"])
    outlier_df.to_csv("outputs/outliers.csv", index=False)
    return desc_df, outlier_df


def _tvd(pop_shares, sample_series):
    sample_shares = sample_series.value_counts(normalize=True).reindex(pop_shares.index, fill_value=0.0)
    return float(0.5 * np.abs(pop_shares - sample_shares).sum())


def task2_sampling_and_clt(closed):
    pop_mean = float(closed["resolution_hours"].mean())
    pop_shares = closed["city"].value_counts(normalize=True).sort_index()

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = []
    for name, sample_df in [("srs", srs), ("stratified", stratified), ("convenience", convenience)]:
        sampling_rows.append({
            "method": name,
            "n": len(sample_df),
            "mean_error": round(abs(float(sample_df["resolution_hours"].mean()) - pop_mean), 4),
            "city_tvd": round(_tvd(pop_shares, sample_df["city"]), 4),
        })
    sampling_df = pd.DataFrame(sampling_rows, columns=["method", "n", "mean_error", "city_tvd"])
    sampling_df.to_csv("outputs/sampling.csv", index=False)

    values = closed["resolution_hours"].to_numpy(dtype=float)
    pop_std = float(np.std(values, ddof=0))
    rng = np.random.default_rng(42)
    sample_means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    empirical_sd = float(np.std(sample_means, ddof=1))
    theoretical_se = float(pop_std / np.sqrt(50))

    clt = {
        "empirical_sd_of_means": round(empirical_sd, 4),
        "theoretical_se": round(theoretical_se, 4),
        "ratio": round(empirical_sd / theoretical_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(float(closed["resolution_hours"].skew()), 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt, f, indent=2)
    return sampling_df, clt


def _decision(p_value, alpha=ALPHA):
    return "reject_H0" if p_value < alpha else "fail_to_reject_H0"


def task3_hypothesis_tests(closed):
    rows = []

    # T1: one-sample t-test, H0 mean = 24
    x1 = closed["resolution_hours"].to_numpy(dtype=float)
    n1 = len(x1)
    t1 = (np.mean(x1) - 24.0) / (np.std(x1, ddof=1) / np.sqrt(n1))
    df1 = n1 - 1
    p1 = float(2 * stats.t.sf(abs(t1), df1))
    rows.append(("T1", "One-sample t-test: mean resolution_hours vs 24h", float(t1), df1, p1, _decision(p1)))

    # T2: two-sample weekday vs weekend (Welch SE with n1 + n2 - 2 df as specified)
    dt = pd.to_datetime(closed["created_at"])
    is_weekday = dt.dt.day_of_week < 5
    wd = closed.loc[is_weekday, "resolution_hours"].to_numpy(dtype=float)
    we = closed.loc[~is_weekday, "resolution_hours"].to_numpy(dtype=float)
    n_wd, n_we = len(wd), len(we)
    s1_sq = np.var(wd, ddof=1)
    s2_sq = np.var(we, ddof=1)
    t2 = (np.mean(wd) - np.mean(we)) / np.sqrt(s1_sq / n_wd + s2_sq / n_we)
    df2 = n_wd + n_we - 2
    p2 = float(2 * stats.t.sf(abs(t2), df2))
    rows.append(("T2", "Two-sample t-test: weekday vs weekend resolution_hours", float(t2), df2, p2, _decision(p2)))

    # T3: paired t-test on agents (hours_before - hours_after)
    agents = pd.read_csv("data/agents.csv")
    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    n3 = len(diff)
    t3 = np.mean(diff) / (np.std(diff, ddof=1) / np.sqrt(n3))
    df3 = n3 - 1
    p3 = float(2 * stats.t.sf(abs(t3), df3))
    rows.append(("T3", "Paired t-test: agent hours_before vs hours_after", float(t3), df3, p3, _decision(p3)))

    # T4: one-way ANOVA across the 4 metro cities
    metro_df = closed.loc[closed["city"].isin(METROS)].copy()
    groups = [metro_df.loc[metro_df["city"] == c, "resolution_hours"].to_numpy(dtype=float) for c in METROS]
    f_stat, p4 = stats.f_oneway(*groups)
    df4 = len(METROS) - 1
    rows.append(("T4", "One-way ANOVA: resolution_hours across 4 metro cities", float(f_stat), df4, float(p4), _decision(float(p4))))

    # T5: chi-square test of independence (4 metros x channel)
    ct = pd.crosstab(metro_df["city"], metro_df["channel"])
    chi2, p5, dof, _ = stats.chi2_contingency(ct)
    rows.append(("T5", "Chi-square independence: 4 metro cities vs channel", float(chi2), int(dof), float(p5), _decision(float(p5))))

    ht_df = pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value", "decision"])
    ht_df.to_csv("outputs/hypothesis_tests.csv", index=False)
    return ht_df


def task4_intervals_and_error_rates(closed):
    metro_df = closed.loc[closed["city"].isin(METROS)]
    ci_rows = []
    for city in METROS:
        vals = metro_df.loc[metro_df["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        n = len(vals)
        mean = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / np.sqrt(n))
        t_crit = float(stats.t.ppf(0.975, n - 1))
        ci_rows.append({
            "city": city,
            "n": n,
            "mean": round(mean, 4),
            "ci_low": round(mean - t_crit * se, 4),
            "ci_high": round(mean + t_crit * se, 4),
        })
    ci_df = pd.DataFrame(ci_rows, columns=["city", "n", "mean", "ci_low", "ci_high"])
    ci_df.to_csv("outputs/confidence_intervals.csv", index=False)

    base_vals = closed["resolution_hours"].to_numpy(dtype=float)
    base_mean = float(np.mean(base_vals))
    err_rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = base_vals - base_mean + true_mean
        rng = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, sample_size - 1))
        rejects = 0
        for _ in range(2000):
            sample = rng.choice(pop, size=sample_size, replace=True)
            s_mean = np.mean(sample)
            s_std = np.std(sample, ddof=1)
            t_stat = (s_mean - 24.0) / (s_std / np.sqrt(sample_size))
            if abs(t_stat) > t_crit:
                rejects += 1
        err_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(rejects / 2000.0, 4),
        })
    err_df = pd.DataFrame(err_rows, columns=["true_mean", "sample_size", "rejection_rate"])
    err_df.to_csv("outputs/error_rates.csv", index=False)
    return ci_df, err_df


def main():
    os.makedirs("outputs", exist_ok=True)
    closed = load_closed_tickets()
    desc_df, out_df = task1_descriptives_and_outliers(closed)
    samp_df, clt = task2_sampling_and_clt(closed)
    ht_df = task3_hypothesis_tests(closed)
    ci_df, err_df = task4_intervals_and_error_rates(closed)

    print("Descriptives:\n", desc_df.to_string(index=False))
    print("\nOutliers:\n", out_df.to_string(index=False))
    print("\nSampling:\n", samp_df.to_string(index=False))
    print("\nCLT:", json.dumps(clt, indent=2))
    print("\nHypothesis tests:\n", ht_df.to_string(index=False))
    print("\nConfidence intervals:\n", ci_df.to_string(index=False))
    print("\nError rates:\n", err_df.to_string(index=False))


if __name__ == "__main__":
    main()
