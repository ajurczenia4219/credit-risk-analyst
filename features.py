"""Turns raw loan columns into model inputs. Used by training AND the app,
so both always treat a loan the same way."""
import pandas as pd

NUMERIC = ["GrossApproval", "GuaranteePct", "InitialInterestRate", "JobsSupported"]

# TermInMonths is left out of the model because it leaks the answer (see leakage_check.py).
# It is only used by `python train.py --with-term` to show how much it inflates the score.
LEAKY = "TermInMonths"
CATEGORICAL = ["Sector", "BusinessType", "BusinessAge", "ProcessingMethod",
               "RevolverStatus", "ProjectState", "CollateralInd"]

LABELS = {"GrossApproval": "Loan amount ($)", "GuaranteePct": "SBA guarantee (%)",
          "InitialInterestRate": "Interest rate (%)", "TermInMonths": "Term (months)",
          "JobsSupported": "Jobs supported", "Sector": "Industry (NAICS sector)",
          "BusinessType": "Business type", "BusinessAge": "Business age",
          "ProcessingMethod": "Loan program", "RevolverStatus": "Revolving line",
          "ProjectState": "State", "CollateralInd": "Collateral"}

# Left out because they are only known AFTER approval (data leakage):
#   ChargeOffDate, GrossChargeOffAmount, PaidInFullDate, SoldSecMrktInd


def build_features(df):
    out = pd.DataFrame(index=df.index)
    out["GrossApproval"] = df["GrossApproval"]
    out["GuaranteePct"] = 100 * df["SBAGuaranteedApproval"] / df["GrossApproval"]
    for col in ["InitialInterestRate", "JobsSupported"]:
        out[col] = df[col]
    out[NUMERIC] = out[NUMERIC].astype(float)
    if LEAKY in df:
        out[LEAKY] = df[LEAKY].astype(float)
    out["Sector"] = df["NaicsCode"].astype("string").str[:2]
    for col in CATEGORICAL[1:]:
        out[col] = df[col].astype("string").str.strip()
    out[CATEGORICAL] = out[CATEGORICAL].fillna("Unknown").replace("", "Unknown").astype(object)
    return out
