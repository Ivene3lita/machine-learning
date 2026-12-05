import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Maternal Health Risk Triage",
    page_icon="🩺",
    layout="centered"
)

st.title("Antenatal Maternal Health Risk Triage")
st.caption("CS4232 Track B — DataHarbor Analytics Decision Support Prototype")

@st.cache_resource
def load_artifact():
    return joblib.load("maternal_risk_model.joblib")

artifact = load_artifact()
model = artifact["model"]
risk_order = artifact["risk_order"]

st.subheader("Enter Patient Antenatal Vitals")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age (years)", min_value=10, max_value=70, value=28, step=1)
    systolic_bp = st.number_input("Systolic BP (mmHg)", min_value=60, max_value=220, value=120, step=1)
    diastolic_bp = st.number_input("Diastolic BP (mmHg)", min_value=40, max_value=140, value=80, step=1)

with col2:
    bs = st.number_input("Blood Sugar / BS (mmol/L)", min_value=2.0, max_value=25.0, value=7.0, step=0.1)
    body_temp = st.number_input("Body Temperature (°F)", min_value=95.0, max_value=106.0, value=98.0, step=0.1)
    heart_rate = st.number_input("Heart Rate (bpm)", min_value=40, max_value=160, value=76, step=1)

if st.button("Predict Risk Level", type="primary"):
    input_df = pd.DataFrame([{
        "Age": age,
        "SystolicBP": systolic_bp,
        "DiastolicBP": diastolic_bp,
        "BS": bs,
        "BodyTemp": body_temp,
        "HeartRate": heart_rate
    }])

    pred_code = int(model.predict(input_df)[0])
    pred_label = risk_order[pred_code]

    st.divider()
    st.subheader(f"Predicted Risk Level: **{pred_label.upper()}**")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_df)[0]
        prob_df = pd.DataFrame({
            "Risk Level": risk_order,
            "Probability": np.round(probs, 4)
        })
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

st.info(
    "**Clinical Disclaimer:** This prototype supports antenatal screening demonstrations and "
    "does not replace clinical judgment or emergency obstetric evaluation."
)
