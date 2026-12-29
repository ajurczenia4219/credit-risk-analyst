"""Step 2: train and compare two models.

Older loans train the model, newer loans test it, like real lending.
Usage: python train.py               (the real model)
       python train.py --with-term   (shows how much the leaky term column inflates scores)
"""
import json
import sqlite3
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from features import CATEGORICAL, LEAKY, NUMERIC, build_features

TRAIN_YEARS = (2010, 2014)
VALID_YEARS = (2015, 2015)   # tells XGBoost when to stop
TEST_YEARS = (2016, 2017)    # only used for the final score


def get_loans(years):
    with sqlite3.connect("data/loans.db") as con:
        return pd.read_sql(
            """SELECT * FROM loans
               WHERE LoanStatus IN ('PIF', 'CHGOFF')
                 AND ApprovalFY BETWEEN ? AND ? AND GrossApproval > 0""", con, params=years)


def make_prep(numeric):
    return ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAL)])


def score(y, p):
    return {"roc_auc": round(float(roc_auc_score(y, p)), 4),
            "pr_auc": round(float(average_precision_score(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 4)}


def top_decile_capture(y, p):
    """Share of all charge-offs found in the riskiest 10% of loans."""
    ranked = pd.Series(y.to_numpy()).iloc[(-p).argsort()]
    return round(float(ranked.head(len(ranked) // 10).sum() / ranked.sum()), 4)


def main(with_term=False):
    numeric = NUMERIC + ([LEAKY] if with_term else [])
    raw = {k: get_loans(v) for k, v in
           {"train": TRAIN_YEARS, "valid": VALID_YEARS, "test": TEST_YEARS}.items()}
    X = {k: build_features(d)[numeric + CATEGORICAL] for k, d in raw.items()}
    y = {k: (d["LoanStatus"] == "CHGOFF").astype(int) for k, d in raw.items()}
    for k in y:
        if y[k].nunique() < 2:
            raise SystemExit(f"The {k} years need both repaid and charged-off loans.")

    prep = make_prep(numeric)
    X_train, X_valid, X_test = prep.fit_transform(X["train"]), prep.transform(X["valid"]), prep.transform(X["test"])

    logit = LogisticRegression(max_iter=2000).fit(X_train, y["train"])
    xgb = XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=5, subsample=0.8,
                        colsample_bytree=0.8, eval_metric="logloss",
                        early_stopping_rounds=40, random_state=42)
    xgb.fit(X_train, y["train"], eval_set=[(X_valid, y["valid"])], verbose=False)

    p_logit = logit.predict_proba(X_test)[:, 1]
    p_xgb = xgb.predict_proba(X_test)[:, 1]
    results = {
        "loans": {k: len(v) for k, v in y.items()},
        "test_chargeoff_rate": round(float(y["test"].mean()), 4),
        "accuracy_if_we_approve_everyone": round(float(1 - y["test"].mean()), 4),
        "logistic_regression": {**score(y["test"], p_logit), "top_10pct_capture": top_decile_capture(y["test"], p_logit)},
        "xgboost": {**score(y["test"], p_xgb), "top_10pct_capture": top_decile_capture(y["test"], p_xgb)}}
    print(json.dumps(results, indent=2))

    name = "metrics_with_leaky_term.json" if with_term else "metrics.json"
    with open(f"reports/{name}", "w") as f:
        json.dump(results, f, indent=2)
    if not with_term:
        joblib.dump({"prep": prep, "model": xgb, "numeric": numeric,
                     "base_rate": float(y["train"].mean()),
                     "choices": {c: X["train"][c].value_counts().index.tolist() for c in CATEGORICAL}},
                    "models/model.joblib")
        raw["test"].sample(min(200, len(raw["test"])), random_state=42).to_csv(
            "data/test_loans.csv", index=False)
        print("Saved models/model.joblib")


if __name__ == "__main__":
    main(with_term="--with-term" in sys.argv)
