"""Customer churn model — improved version.

Balanced logistic regression on engineered features, evaluated with
stratified 5-fold cross-validation. See REPORT.md for the full analysis.

Usage:
    pip install -r requirements.txt
    python churn_model.py
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

THRESHOLD = 0.56  # F1-optimal on cross-validated predictions; 0.5 for max recall


def load(path="customerchurn.csv"):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna().drop(columns=["customerID"])
    y = df["Churn"].map({"Yes": 1, "No": 0})
    return df, y


def features(df):
    d = df.drop(columns=["Churn"]).copy()
    d["tenure_group"] = pd.cut(
        d["tenure"], [-1, 12, 24, 48, 72], labels=["0-1y", "1-2y", "2-4y", "4y+"]
    ).astype(str)
    d["avg_monthly"] = d["TotalCharges"] / (d["tenure"] + 1)
    d["charge_ratio"] = d["MonthlyCharges"] / (d["avg_monthly"] + 1)
    services = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    d["num_services"] = (d[services] == "Yes").sum(axis=1)
    d["is_month_to_month"] = (d["Contract"] == "Month-to-month").astype(int)
    d["is_fiber"] = (d["InternetService"] == "Fiber optic").astype(int)
    d["is_electronic_check"] = (d["PaymentMethod"] == "Electronic check").astype(int)
    return pd.get_dummies(d, drop_first=True)


def build_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=0.01),
    )


def main():
    df, y = load()
    X = features(df)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    proba = cross_val_predict(build_model(), X, y, cv=cv, method="predict_proba")[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    print(f"Rows: {len(df)}  Churn rate: {y.mean():.1%}")
    print(f"ROC-AUC:   {roc_auc_score(y, proba):.4f}")
    print(f"PR-AUC:    {average_precision_score(y, proba):.4f}")
    print(f"Threshold: {THRESHOLD}")
    print(f"Accuracy:  {accuracy_score(y, pred):.4f}")
    print(f"Precision: {precision_score(y, pred):.4f}")
    print(f"Recall:    {recall_score(y, pred):.4f}")
    print(f"F1:        {f1_score(y, pred):.4f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y, pred))


if __name__ == "__main__":
    main()
