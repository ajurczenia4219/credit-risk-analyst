"""Step 5: the web app. Run with: streamlit run app.py"""
import pandas as pd
import streamlit as st

from explain import assess, load_model
from memo import unsupported_numbers, write_memo

SECTORS = {"11": "Agriculture", "21": "Mining, oil and gas", "22": "Utilities", "23": "Construction",
           "31": "Manufacturing (food, textiles)", "32": "Manufacturing (wood, chemicals)",
           "33": "Manufacturing (metal, machinery)", "42": "Wholesale trade", "44": "Retail (stores, autos, food)",
           "45": "Retail (general, other)", "48": "Transportation", "49": "Couriers and warehousing",
           "51": "Information", "52": "Finance and insurance", "53": "Real estate and rental",
           "54": "Professional services", "55": "Company management", "56": "Administrative services",
           "61": "Education", "62": "Health care", "71": "Arts and recreation",
           "72": "Hotels and restaurants", "81": "Other services", "92": "Public administration"}

st.set_page_config(page_title="Credit Risk Analyst")
st.title("Credit Risk Analyst")
st.caption("Student learning project trained on public SBA 7(a) loans. Not for real lending decisions.")

bundle = st.cache_resource(load_model)()
choices = bundle["choices"]

with st.form("loan"):
    left, right = st.columns(2)
    amount = left.number_input("Loan amount ($)", 1_000, 5_000_000, 150_000, 1_000)
    guarantee = right.slider("SBA guarantee (%)", 0, 100, 75)
    rate = left.number_input("Interest rate (%)", 0.0, 25.0, 7.0, 0.25)
    jobs = right.number_input("Jobs supported", 0, 1000, 5)
    sector = left.selectbox("Industry", choices["Sector"], format_func=lambda s: SECTORS.get(s, f"Sector {s}"))
    age = right.selectbox("Business age", choices["BusinessAge"])
    kind = left.selectbox("Business type", choices["BusinessType"])
    method = right.selectbox("Loan program", choices["ProcessingMethod"])
    state = left.selectbox("State", choices["ProjectState"])
    revolver = right.selectbox("Revolving line of credit", choices["RevolverStatus"])
    collateral = left.selectbox("Collateral", choices["CollateralInd"])
    submitted = st.form_submit_button("Assess loan")

if submitted:
    result = assess(bundle, {
        "GrossApproval": amount, "SBAGuaranteedApproval": amount * guarantee / 100,
        "InitialInterestRate": rate, "JobsSupported": jobs,
        "NaicsCode": sector, "BusinessAge": age, "BusinessType": kind, "ProcessingMethod": method,
        "ProjectState": state, "RevolverStatus": revolver, "CollateralInd": collateral})
    risk, avg = result["default_probability_pct"], result["average_default_pct"]
    st.metric("Estimated default risk", f"{risk}%", f"{risk - avg:+.1f} pts vs. average", delta_color="inverse")
    st.subheader("What drove this score")
    table = pd.DataFrame(result["top_factors"])
    table["value"] = table["value"].astype(str)
    st.dataframe(table, hide_index=True)
    st.subheader("Credit memo")
    try:
        with st.spinner("Writing memo..."):
            memo = write_memo(result)
        st.markdown(memo.replace("$", "\\$"))
        if extra := unsupported_numbers(memo, result):
            st.warning(f"Check these numbers, they weren't in the inputs: {extra}")
    except Exception as error:
        st.error(f"The memo couldn't be written ({type(error).__name__}). The score above still works.")
