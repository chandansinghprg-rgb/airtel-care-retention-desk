"""Part D: Churn model, leakage check, 16-model CV comparison, imbalance handling, and threshold by cost."""
import json
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CANDIDATES = NUMERIC_CANDIDATES + ["line", "contract"]

CONTACT_COST_INR = 500
SAVE_RATE = 0.35
RETAINED_VALUE_INR = 4800


def load_data():
    df = pd.read_csv("outputs/subscriber_features.csv")
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)
    X = pd.get_dummies(df[CANDIDATES], columns=["line", "contract"], drop_first=True).astype(float)
    y = df["churned"].astype(int)
    return df, X, y


def build_pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def task1_split_and_baseline(y_train, y_test):
    lazy_pred = np.zeros_like(y_test)
    info = {
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_pred)), 4),
        "lazy_recall": int(recall_score(y_test, lazy_pred)),
    }
    return info


def task2_leakage(df, X_train, X_test, y_train, y_test, y):
    scan_rows = []
    for col in NUMERIC_CANDIDATES:
        vals = df[col].copy()
        if col == "avg_resolution_hours":
            vals = vals.fillna(vals.median())
        auc = roc_auc_score(y, vals)
        df_auc = max(auc, 1.0 - auc)
        scan_rows.append({
            "feature": col,
            "single_feature_auc": round(float(df_auc), 4),
            "flagged": bool(df_auc >= 0.90),
        })

    for col in ["retention_offer_declined", "cancellation_reason"]:
        if col == "cancellation_reason":
            vals = (df[col].notna() & (df[col].astype(str).str.strip() != "")).astype(int)
        else:
            vals = df[col].astype(float)
        auc = roc_auc_score(y, vals)
        df_auc = max(auc, 1.0 - auc)
        scan_rows.append({
            "feature": col,
            "single_feature_auc": round(float(df_auc), 4),
            "flagged": bool(df_auc >= 0.90),
        })

    scan_df = pd.DataFrame(scan_rows, columns=["feature", "single_feature_auc", "flagged"])
    scan_df = scan_df.sort_values("single_feature_auc", ascending=False).reset_index(drop=True)
    scan_df.to_csv("outputs/leakage_scan.csv", index=False)

    # Compare LR on clean vs with_leaks
    leak_cols = pd.DataFrame({
        "retention_offer_declined": df["retention_offer_declined"].astype(float),
        "cancellation_reason_present": (df["cancellation_reason"].notna() & (df["cancellation_reason"].astype(str).str.strip() != "")).astype(float),
    }, index=df.index)
    X_leak = pd.concat([X_train.join(leak_cols, how="left"), X_test.join(leak_cols, how="left")]).loc[df.index]
    X_leak_tr = X_leak.loc[X_train.index]
    X_leak_te = X_leak.loc[X_test.index]

    comp_rows = []
    for variant, Xtr, Xte in [("clean", X_train, X_test), ("with_leaks", X_leak_tr, X_leak_te)]:
        pipe = build_pipeline(LogisticRegression(max_iter=1000, random_state=42))
        pipe.fit(Xtr, y_train)
        proba = pipe.predict_proba(Xte)[:, 1]
        abs_coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
        largest = float(np.max(abs_coefs))
        others = np.delete(abs_coefs, np.argmax(abs_coefs))
        comp_rows.append({
            "variant": variant,
            "test_auc": round(float(roc_auc_score(y_test, proba)), 4),
            "largest_abs_coefficient": round(largest, 4),
            "median_abs_other_coefficients": round(float(np.median(others)), 4),
        })
    comp_df = pd.DataFrame(
        comp_rows,
        columns=["variant", "test_auc", "largest_abs_coefficient", "median_abs_other_coefficients"],
    )
    comp_df.to_csv("outputs/leakage_model_comparison.csv", index=False)
    return scan_df, comp_df


def task3_compare_models(X_train, y_train, cv):
    models = [
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=42)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=42)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42)),
    ]

    rows = []
    for name, est in models:
        pipe = build_pipeline(est)
        res = cross_validate(
            pipe, X_train, y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        f1_mean = float(np.mean(res["test_f1"]))
        f1_std = float(np.std(res["test_f1"], ddof=1))
        auc_mean = float(np.mean(res["test_roc_auc"]))
        auc_std = float(np.std(res["test_roc_auc"], ddof=1))
        rows.append({
            "model": name,
            "cv_f1_mean": round(f1_mean, 4),
            "cv_f1_std": round(f1_std, 4),
            "cv_auc_mean": round(auc_mean, 4),
            "cv_auc_std": round(auc_std, 4),
            "cv_auc_low": round(auc_mean - 2 * auc_std, 4),
            "cv_auc_high": round(auc_mean + 2 * auc_std, 4),
            "cv_accuracy_mean": round(float(np.mean(res["test_accuracy"])), 4),
            "train_accuracy_mean": round(float(np.mean(res["train_accuracy"])), 4),
            "fit_seconds_mean": round(float(np.mean(res["fit_time"])), 4),
        })
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv("outputs/model_comparison.csv", index=False)
    return comp_df


def task4_imbalance(X_train, X_test, y_train, y_test):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_te_scaled = scaler.transform(imputer.transform(X_test))

    rows = []

    def eval_strategy(name, clf):
        pred = clf.predict(X_te_scaled)
        proba = clf.predict_proba(X_te_scaled)[:, 1]
        rows.append({
            "strategy": name,
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred)), 4),
            "recall": round(float(recall_score(y_test, pred)), 4),
            "f1": round(float(f1_score(y_test, pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        })

    lr_none = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_scaled, y_train)
    eval_strategy("none", lr_none)

    lr_bal = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42).fit(X_tr_scaled, y_train)
    eval_strategy("class_weight_balanced", lr_bal)

    X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_tr_scaled, y_train)
    lr_sm = LogisticRegression(max_iter=1000, random_state=42).fit(X_sm, y_sm)
    eval_strategy("smote", lr_sm)

    imb_df = pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"])
    imb_df.to_csv("outputs/imbalance_comparison.csv", index=False)
    return imb_df, int(len(y_sm)), int(y_sm.sum())


def task5_thresholds(X_train, X_test, y_train, y_test):
    pipe = build_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    y_true = y_test.to_numpy(dtype=int)

    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    rows = []
    for th in thresholds:
        pred = (proba >= th).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        net_val = tp * SAVE_RATE * RETAINED_VALUE_INR - (tp + fp) * CONTACT_COST_INR
        rows.append({
            "threshold": th,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "net_value_inr": round(float(net_val), 2),
        })

    th_df = pd.DataFrame(rows)
    th_df.to_csv("outputs/threshold_table.csv", index=False)

    best_nv_row = th_df.loc[th_df["net_value_inr"].idxmax()]
    max_f1 = th_df["f1"].max()
    f1_row = th_df.loc[th_df["f1"] == max_f1].sort_values("threshold").iloc[0]

    chosen = {
        "threshold": float(best_nv_row["threshold"]),
        "net_value_inr": float(best_nv_row["net_value_inr"]),
        "f1_optimal_threshold": float(f1_row["threshold"]),
        "net_value_at_f1_optimal_inr": float(f1_row["net_value_inr"]),
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)
    return pipe, th_df, chosen


def task6_coefficients_and_scores(df, X, y, fitted_pipe, chosen_threshold, cv):
    coefs = fitted_pipe.named_steps["logisticregression"].coef_[0]
    coef_df = pd.DataFrame({"feature": list(X.columns), "coefficient": np.round(coefs, 4)})
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    oof_pipe = build_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    oof_proba = cross_val_predict(oof_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_auc = float(roc_auc_score(y, oof_proba))

    t = chosen_threshold
    bands = np.where(oof_proba >= t, "High", np.where(oof_proba >= t / 2.0, "Medium", "Low"))
    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": np.round(oof_proba, 4),
        "risk_band": bands,
    })
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    rows_per_band = {}
    churn_rate_per_band = {}
    for band in ["High", "Medium", "Low"]:
        mask = bands == band
        rows_per_band[band] = int(mask.sum())
        churn_rate_per_band[band] = round(float(y.to_numpy()[mask].mean()), 4) if mask.any() else 0.0

    summary = {
        "oof_roc_auc": round(oof_auc, 4),
        "threshold": float(t),
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return coef_df, scores_df, summary


def main():
    os.makedirs("outputs", exist_ok=True)
    df, X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    split_info = task1_split_and_baseline(y_train, y_test)
    scan_df, leak_comp_df = task2_leakage(df, X_train, X_test, y_train, y_test, y)
    model_df = task3_compare_models(X_train, y_train, cv)
    imb_df, sm_rows, sm_churn = task4_imbalance(X_train, X_test, y_train, y_test)

    split_info["smote_train_rows"] = sm_rows
    split_info["smote_train_churners"] = sm_churn
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    fitted_pipe, th_df, chosen = task5_thresholds(X_train, X_test, y_train, y_test)
    coef_df, scores_df, summary = task6_coefficients_and_scores(df, X, y, fitted_pipe, chosen["threshold"], cv)

    print("Split & baseline:", json.dumps(split_info, indent=2))
    print("\nLeakage scan:\n", scan_df.to_string(index=False))
    print("\nLeakage model comparison:\n", leak_comp_df.to_string(index=False))
    print("\nModel comparison:\n", model_df.to_string(index=False))
    print("\nImbalance comparison:\n", imb_df.to_string(index=False))
    print("\nThresholds:\n", th_df.to_string(index=False))
    print("\nChosen threshold:", json.dumps(chosen, indent=2))
    print("\nCoefficients:\n", coef_df.to_string(index=False))
    print("\nChurn scores summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
