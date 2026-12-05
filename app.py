import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Borrower Default Risk Predictor",
    page_icon="💳",
    layout="centered",
)

st.title("Borrower Next-Month Default Predictor")
st.caption("CS4232 — Credit Risk Decision Support App")


@st.cache_resource
def load_pipeline():
    return joblib.load("borrower_model.joblib")


model = load_pipeline()

st.subheader("New Borrower Details")

c1, c2, c3 = st.columns(3)
with c1:
    limit_bal = st.number_input("Credit Limit (LIMIT_BAL)", min_value=1000, max_value=2000000, value=100000, step=5000)
    age = st.number_input("Age", min_value=18, max_value=100, value=32, step=1)
    sex = st.selectbox("Sex", options=[1, 2], format_func=lambda x: "1 - Male" if x == 1 else "2 - Female")

with c2:
    education = st.selectbox(
        "Education",
        options=[1, 2, 3, 4],
        format_func=lambda x: {1: "1 - Graduate School", 2: "2 - University", 3: "3 - High School", 4: "4 - Others"}[x],
    )
    marriage = st.selectbox(
        "Marriage",
        options=[1, 2, 3],
        format_func=lambda x: {1: "1 - Married", 2: "2 - Single", 3: "3 - Others"}[x],
    )
    pay_0 = st.selectbox(
        "Last Month Repayment Status (PAY_0)",
        options=[-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8],
        index=2,
        help="-1 = pay duly, 0 = revolving/no delay, 1 = 1 month delay, 2 = 2 months delay, etc.",
    )

with c3:
    bill_amt1 = st.number_input("Latest Bill Amount (BILL_AMT1)", min_value=-50000, max_value=2000000, value=25000, step=1000)
    pay_amt1 = st.number_input("Latest Payment Amount (PAY_AMT1)", min_value=0, max_value=2000000, value=5000, step=500)
    threshold = st.slider("Default Probability Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

with st.expander("Optional: Prior 5 Months History (PAY_2–PAY_6, BILL_AMT2–6, PAY_AMT2–6)"):
    pay_2 = st.number_input("PAY_2", value=pay_0, step=1)
    pay_3 = st.number_input("PAY_3", value=0, step=1)
    pay_4 = st.number_input("PAY_4", value=0, step=1)
    pay_5 = st.number_input("PAY_5", value=0, step=1)
    pay_6 = st.number_input("PAY_6", value=0, step=1)
    bill_amt2 = st.number_input("BILL_AMT2", value=bill_amt1, step=1000)
    bill_amt3 = st.number_input("BILL_AMT3", value=bill_amt1, step=1000)
    bill_amt4 = st.number_input("BILL_AMT4", value=bill_amt1, step=1000)
    bill_amt5 = st.number_input("BILL_AMT5", value=bill_amt1, step=1000)
    bill_amt6 = st.number_input("BILL_AMT6", value=bill_amt1, step=1000)
    pay_amt2 = st.number_input("PAY_AMT2", value=pay_amt1, step=500)
    pay_amt3 = st.number_input("PAY_AMT3", value=pay_amt1, step=500)
    pay_amt4 = st.number_input("PAY_AMT4", value=pay_amt1, step=500)
    pay_amt5 = st.number_input("PAY_AMT5", value=pay_amt1, step=500)
    pay_amt6 = st.number_input("PAY_AMT6", value=pay_amt1, step=500)

if st.button("Predict Default Risk", type="primary"):
    borrower_df = pd.DataFrame(
        [
            {
                "LIMIT_BAL": limit_bal,
                "SEX": sex,
                "EDUCATION": education,
                "MARRIAGE": marriage,
                "AGE": age,
                "PAY_0": pay_0,
                "PAY_2": pay_2,
                "PAY_3": pay_3,
                "PAY_4": pay_4,
                "PAY_5": pay_5,
                "PAY_6": pay_6,
                "BILL_AMT1": bill_amt1,
                "BILL_AMT2": bill_amt2,
                "BILL_AMT3": bill_amt3,
                "BILL_AMT4": bill_amt4,
                "BILL_AMT5": bill_amt5,
                "BILL_AMT6": bill_amt6,
                "PAY_AMT1": pay_amt1,
                "PAY_AMT2": pay_amt2,
                "PAY_AMT3": pay_amt3,
                "PAY_AMT4": pay_amt4,
                "PAY_AMT5": pay_amt5,
                "PAY_AMT6": pay_amt6,
            }
        ]
    )

    probs = model.predict_proba(borrower_df)[0]
    p_no_default = float(probs[0])
    p_default = float(probs[1])
    pred_class = 1 if p_default >= threshold else 0
    pred_label = "Default (1)" if pred_class == 1 else "No Default (0)"

    st.divider()
    st.subheader(f"Predicted Class: **{pred_label}**")
    col_a, col_b = st.columns(2)
    col_a.metric("No Default (0) Probability", f"{p_no_default:.2%}")
    col_b.metric("Default (1) Probability", f"{p_default:.2%}")