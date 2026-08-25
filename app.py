from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Approval Predictor", page_icon="💳", layout="wide")

MODEL_PATH = Path(__file__).with_name("CodeAlpha_CreditScoringModel.joblib")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    assets = ["residential_assets_value", "commercial_assets_value", "luxury_assets_value", "bank_asset_value"]
    df["total_assets"] = df[assets].sum(axis=1)
    df["loan_to_income_ratio"] = df["loan_amount"] / df["income_annum"].clip(lower=1)
    df["loan_to_asset_ratio"] = df["loan_amount"] / df["total_assets"].clip(lower=1)
    return df


@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        st.error("Model file is missing. Run `python train_model.py` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


artifact = load_artifact()
pipeline = artifact["pipeline"]

st.title("💳 Loan Approval Prediction")
st.caption("Enter applicant details to estimate the historical approval probability.")

with st.form("application_form"):
    left, middle, right = st.columns(3)
    with left:
        no_of_dependents = st.number_input("Number of dependents", 0, 20, 1)
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self-employed", ["No", "Yes"])
        income_annum = st.number_input("Annual income", min_value=1, value=5_000_000, step=100_000)
    with middle:
        loan_amount = st.number_input("Loan amount", min_value=1, value=10_000_000, step=100_000)
        loan_term = st.number_input("Loan term (years)", min_value=1, max_value=40, value=10)
        cibil_score = st.slider("CIBIL score", 300, 900, 650)
        residential_assets_value = st.number_input("Residential assets", min_value=0, value=5_000_000, step=100_000)
    with right:
        commercial_assets_value = st.number_input("Commercial assets", min_value=0, value=2_000_000, step=100_000)
        luxury_assets_value = st.number_input("Luxury assets", min_value=0, value=3_000_000, step=100_000)
        bank_asset_value = st.number_input("Bank assets", min_value=0, value=2_000_000, step=100_000)
        threshold = st.slider("Approval threshold", 0.30, 0.80, 0.50, 0.01)
    submitted = st.form_submit_button("Predict", use_container_width=True)

if submitted:
    row = pd.DataFrame([{
        "no_of_dependents": no_of_dependents,
        "education": education,
        "self_employed": self_employed,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value,
    }])
    row = add_features(row).reindex(columns=artifact["model_columns"])
    probability = float(pipeline.predict_proba(row)[0, 1])
    approved = probability >= threshold
    risk = "Low" if probability >= 0.75 else "Medium" if probability >= 0.45 else "High"
    a, b, c = st.columns(3)
    a.metric("Prediction", "Approved ✅" if approved else "Rejected ❌")
    b.metric("Approval probability", f"{probability:.1%}")
    c.metric("Risk category", risk)
    st.progress(probability)
    st.subheader("Calculated indicators")
    x, y = st.columns(2)
    x.metric("Loan-to-income ratio", f"{row['loan_to_income_ratio'].iloc[0]:.2f}")
    y.metric("Total assets", f"{row['total_assets'].iloc[0]:,.0f}")

with st.expander("Model evaluation"):
    metrics = artifact.get("metrics", {})
    if metrics:
        st.dataframe(pd.DataFrame({
            "Metric": ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
            "Score": [metrics.get(k, 0) for k in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]],
        }).style.format({"Score": "{:.3f}"}), hide_index=True)

st.warning("Educational decision-support demo only. It must not be used as the sole basis for real lending decisions. Test fairness, calibration, privacy, and regulatory compliance before any real-world use.")
