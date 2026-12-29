"""Why the loan term is not in the model.

New loans almost always have terms in whole years (60, 84, 120 months...). If charged-off
loans have odd terms like 37 or 58, the column was changed after the loan went bad.
"""
import sqlite3

import pandas as pd

with sqlite3.connect("data/loans.db") as con:
    print(pd.read_sql("""
        SELECT LoanStatus, COUNT(*) AS loans,
               ROUND(100.0 * AVG(CAST(TermInMonths AS INT) % 12 = 0), 1) AS whole_year_term_pct
        FROM loans WHERE LoanStatus IN ('PIF', 'CHGOFF') GROUP BY LoanStatus""", con).to_string(index=False))
