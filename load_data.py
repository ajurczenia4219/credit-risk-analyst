"""Step 1: load the loan CSV into a SQLite database.

Usage: python load_data.py data/YOUR_FILE.csv
"""
import sqlite3
import sys

import pandas as pd

DB = "data/loans.db"

# Only columns we need. Borrower names and addresses are left out on purpose.
COLUMNS = ["ApprovalFY", "GrossApproval", "SBAGuaranteedApproval", "InitialInterestRate",
           "TermInMonths", "NaicsCode", "BusinessType", "BusinessAge", "ProcessingMethod",
           "RevolverStatus", "JobsSupported", "ProjectState", "CollateralInd", "LoanStatus"]


def load(csv_path, db_path=DB):
    # Match column names no matter how they are capitalized.
    header = pd.read_csv(csv_path, nrows=0, encoding="latin-1").columns
    actual = {c.strip().lower(): c for c in header}
    missing = [c for c in COLUMNS if c.lower() not in actual]
    if missing:
        raise SystemExit(f"Missing columns: {missing}\nFile has: {list(header)}")
    rename = {actual[c.lower()]: c for c in COLUMNS}

    total = 0
    with sqlite3.connect(db_path) as con:
        con.execute("DROP TABLE IF EXISTS loans")
        # Read in chunks so a big file doesn't fill up your memory.
        for chunk in pd.read_csv(csv_path, usecols=list(rename), dtype=str,
                                 encoding="latin-1", chunksize=50_000):
            chunk = chunk.rename(columns=rename)[COLUMNS]
            # "P I F" and "PIF" should count as the same status.
            chunk["LoanStatus"] = chunk["LoanStatus"].str.replace(" ", "").str.upper()
            for col in ["ApprovalFY", "GrossApproval", "SBAGuaranteedApproval",
                        "InitialInterestRate", "TermInMonths", "JobsSupported"]:
                chunk[col] = pd.to_numeric(chunk[col].str.replace(r"[$,%]", "", regex=True),
                                           errors="coerce")
            chunk.to_sql("loans", con, if_exists="append", index=False)
            total += len(chunk)
        print(f"Loaded {total:,} loans into {db_path}")
        print(pd.read_sql("SELECT LoanStatus, COUNT(*) AS loans FROM loans "
                          "GROUP BY LoanStatus ORDER BY loans DESC", con).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    load(sys.argv[1])
