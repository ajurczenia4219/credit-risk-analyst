# AI Credit Risk Analyst

Predicts the chance a small-business loan defaults, explains why, and drafts a credit memo.

_Student learning project. Not for real lending decisions._

## Results

Trained on 204,630 SBA 7(a) loans approved in 2010-2014, tested on 99,917 newer loans from 2016-2017.
8.5% of the test loans were charged off.

| Model | ROC-AUC | PR-AUC | Brier | Defaults caught in riskiest 10% |
|---|---|---|---|---|
| Logistic regression | 0.665 | 0.147 | 0.0762 | 18.9% |
| **XGBoost** | **0.686** | **0.156** | **0.0759** | **21.7%** |

This is a modest score, and an honest one. Public loan records have no credit scores or financial
statements, which are what lenders rely on most.

## The data leak I found

With the loan term included, XGBoost scored **0.965** ROC-AUC. That was too good to be true.

| Outcome | Loans | Term is a whole number of years |
|---|---|---|
| Paid in full | 397,721 | 86.4% |
| Charged off | 34,554 | 10.9% |

New loans are normally written for whole years (60, 84 or 120 months). Failed loans have odd terms like
37 or 58, which suggests the column was changed after the loan went bad. The model was reading the
answer, so I removed it. Run `python leakage_check.py` and `python train.py --with-term` to see it.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Try it with fake loans first
python make_sample_data.py
python load_data.py data/sample_loans.csv
python train.py
streamlit run app.py
```

Then use real data: download **FOIA - 7(a) (FY2010-FY2019)** from
https://data.sba.gov/dataset/7a-504-foia, put it in `data/`, and rerun
`load_data.py` with that file name, then `train.py`.

For AI memos, set `ANTHROPIC_API_KEY` as an environment variable (paid API). Never commit the key.

## Design choices

- **Time split.** Train on 2010-2014, tune on 2015, test on 2016-2017.
- **Not judged on accuracy.** Most loans are repaid, so approving everyone looks accurate and catches no defaults.
- **No leakage.** Loan term, charge-off dates, payoff dates and secondary-market sales are left out.
- **The AI never scores the loan.** It only describes the model's output.

## Limits

- Only approved loans are in the data, so rejected applicants are missing.
- Unfinished loans (`EXEMPT`) are dropped, which can skew recent years.
- The AI memos have not been scored yet. `review_memos.py` is there to measure them by hand.
- SHAP shows what the model used, not what causes default.

## Files

`load_data.py` CSV to SQLite, `explore.sql` SQL analysis, `leakage_check.py` the term check,
`features.py` model inputs, `train.py` training and scoring, `explain.py` SHAP values, `memo.py` AI memo,
`review_memos.py` memo checking, `app.py` Streamlit app.

Data: U.S. Small Business Administration, 7(a) FOIA dataset (public domain), as of September 30, 2026.
