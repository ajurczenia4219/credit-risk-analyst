"""Create FAKE loans so you can test the code before downloading the real file.
Never report results from this data. They mean nothing."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 20_000
df = pd.DataFrame({
    "ApprovalFY": rng.integers(2010, 2020, n),
    "GrossApproval": np.exp(rng.normal(11.8, 1.1, n)).clip(5_000, 5_000_000).round(-2),
    "InitialInterestRate": rng.normal(6.5, 1.3, n).clip(3, 12).round(2),
    "TermInMonths": rng.choice([60, 84, 120, 240, 300], n, p=[.15, .35, .3, .05, .15]),
    "NaicsCode": rng.choice([722511, 236118, 541110, 621210, 484110, 445110, 811111], n),
    "BusinessType": rng.choice(["CORPORATION", "INDIVIDUAL", "PARTNERSHIP"], n, p=[.85, .12, .03]),
    "BusinessAge": rng.choice(["Existing or more than 2 years old", "New Business or 2 years or less",
                               "Startup, Loan Funds will Open Business"], n, p=[.65, .2, .15]),
    "ProcessingMethod": rng.choice(["7a General", "Preferred Lenders Program", "SBA Express Program"], n),
    "RevolverStatus": rng.choice(["N", "Y"], n, p=[.7, .3]),
    "JobsSupported": rng.poisson(8, n),
    "ProjectState": rng.choice(["WI", "IL", "CA", "TX", "NY", "FL"], n),
    "CollateralInd": rng.choice(["Y", "N"], n),
})
df["SBAGuaranteedApproval"] = (df.GrossApproval * rng.choice([.5, .75, .85], n)).round()
z = (-2.9 + .35 * (df.InitialInterestRate - 6.5) + .7 * df.BusinessAge.str.startswith("Startup")
     + .5 * (df.NaicsCode == 722511) - .3 * (np.log(df.GrossApproval) - 11.8))
default = rng.random(n) < 1 / (1 + np.exp(-z))
df["LoanStatus"] = np.where(default, "CHGOFF", "PIF")
df.loc[rng.random(n) < .15, "LoanStatus"] = "EXEMPT"
df.loc[rng.random(n) < .05, "LoanStatus"] = "CANCLD"
df.to_csv("data/sample_loans.csv", index=False)
print("Wrote data/sample_loans.csv (FAKE data)")
