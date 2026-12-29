-- Run with: sqlite3 data/loans.db < explore.sql   (or DB Browser for SQLite)

-- 1. Charge-off rate by approval year, finished loans only
SELECT ApprovalFY, COUNT(*) AS loans,
       ROUND(100.0 * AVG(LoanStatus = 'CHGOFF'), 1) AS chargeoff_pct
FROM loans WHERE LoanStatus IN ('PIF', 'CHGOFF')
GROUP BY ApprovalFY ORDER BY ApprovalFY;

-- 2. Share of each year still unfinished (EXEMPT). High = that year is less reliable.
SELECT ApprovalFY, ROUND(100.0 * AVG(LoanStatus = 'EXEMPT'), 1) AS unfinished_pct
FROM loans GROUP BY ApprovalFY ORDER BY ApprovalFY;

-- 3. Riskiest industries with at least 500 loans
SELECT SUBSTR(NaicsCode, 1, 2) AS sector, COUNT(*) AS loans,
       ROUND(100.0 * AVG(LoanStatus = 'CHGOFF'), 1) AS chargeoff_pct
FROM loans WHERE LoanStatus IN ('PIF', 'CHGOFF')
GROUP BY sector HAVING COUNT(*) >= 500 ORDER BY chargeoff_pct DESC;

-- 4. YOUR TURN: write two more questions of your own here.
