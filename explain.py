"""Step 3: score one loan and show what pushed the risk up or down (SHAP values)."""
import joblib
import pandas as pd
import xgboost

from features import CATEGORICAL, LABELS, build_features


def load_model(path="models/model.joblib"):
    return joblib.load(path)


def assess(bundle, loan, top_n=5):
    """loan is a dict of raw columns. Returns risk and the top factors."""
    X = build_features(pd.DataFrame([loan]))[bundle["numeric"] + CATEGORICAL]
    Xt = bundle["prep"].transform(X)
    prob = float(bundle["model"].predict_proba(Xt)[0, 1])

    # pred_contribs gives exact tree SHAP values, in log-odds. Last column is the base value.
    booster = bundle["model"].get_booster()
    best = bundle["model"].best_iteration + 1
    shap_values = booster.predict(xgboost.DMatrix(Xt), pred_contribs=True,
                                  iteration_range=(0, best))[0][:-1]

    # One-hot encoding splits "State" into many columns. Add them back together.
    totals = {c: 0.0 for c in bundle["numeric"] + CATEGORICAL}
    for name, value in zip(bundle["prep"].get_feature_names_out(), shap_values):
        kind, rest = name.split("__", 1)
        col = rest if kind == "num" else next(c for c in CATEGORICAL if rest.startswith(c + "_"))
        totals[col] += float(value)

    factors = []
    for col, value in sorted(totals.items(), key=lambda kv: -abs(kv[1]))[:top_n]:
        v = X.iloc[0][col]
        factors.append({"factor": LABELS[col],
                        "value": round(float(v), 2) if col in bundle["numeric"] else v,
                        "effect": "raises risk" if value > 0 else "lowers risk",
                        "shap": round(value, 3)})
    return {"default_probability_pct": round(100 * prob, 1),
            "average_default_pct": round(100 * bundle["base_rate"], 1),
            "top_factors": factors}
