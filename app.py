from __future__ import annotations

import json
from pathlib import Path

import joblib
import streamlit as st

from model_utils import MODEL_PATH, build_input_frame


@st.cache_resource
def load_model_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    metrics_path = Path(__file__).resolve().parent / "artifacts" / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    return {}


st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="wide")

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        .title { font-size: 2.2rem; font-weight: 700; }
        .subtitle { color: #7a7a7a; font-size: 1.05rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="title">🚢 Titanic Survival Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">A polished machine learning demo that estimates whether a passenger was likely to survive the Titanic disaster based on profile details.</div>',
    unsafe_allow_html=True,
)

bundle = load_model_bundle()
model = bundle["model"]
metrics = load_metrics()

st.sidebar.header("Model Overview")
st.sidebar.write("This application uses a trained Random Forest classifier and a simple preprocessing pipeline to predict survival probability.")
if metrics:
    st.sidebar.metric("Accuracy", f"{metrics.get('accuracy', 0):.1%}")
    st.sidebar.metric("Precision", f"{metrics.get('precision', 0):.1%}")
    st.sidebar.metric("Recall", f"{metrics.get('recall', 0):.1%}")
    st.sidebar.metric("F1 Score", f"{metrics.get('f1', 0):.1%}")

st.sidebar.markdown("---")
st.sidebar.caption("Built as a professional data science portfolio project.")

col1, col2 = st.columns([1.2, 0.8], gap="large")

with col1:
    st.subheader("Passenger Profile")
    with st.form("prediction_form"):
        name = st.text_input("Full Name", value="Doe, Mr. John")
        pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2)
        sex = st.selectbox("Sex", ["male", "female"], index=0)
        age = st.number_input("Age", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        sibsp = st.number_input("Siblings / Spouses Aboard", min_value=0, max_value=10, value=0)
        parch = st.number_input("Parents / Children Aboard", min_value=0, max_value=10, value=0)
        fare = st.number_input("Fare", min_value=0.0, max_value=500.0, value=20.0, step=1.0)
        embarked = st.selectbox("Embarked", ["S", "C", "Q"], index=0)
        submitted = st.form_submit_button("Predict Survival", use_container_width=True)

with col2:
    st.subheader("Prediction Insight")
    st.info("Enter the passenger details on the left to estimate survival likelihood. The model returns both a class prediction and a probability score.")
    st.markdown("### What the app does")
    st.write("- Preprocesses categorical and numeric variables")
    st.write("- Uses a trained tree-based model for classification")
    st.write("- Returns a human-friendly survival probability")

if submitted:
    features = build_input_frame(
        {
            "name": name,
            "pclass": pclass,
            "sex": sex,
            "age": age,
            "sibsp": sibsp,
            "parch": parch,
            "fare": fare,
            "embarked": embarked,
        }
    )
    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0, 1])

    st.markdown("---")
    st.subheader("Result")
    if prediction == 1:
        st.success(f"Predicted outcome: Survived with {probability:.1%} probability")
    else:
        st.error(f"Predicted outcome: Did not survive with {probability:.1%} probability")

    st.metric("Prediction", "Survives" if prediction == 1 else "Does Not Survive", f"{probability:.1%}")
    st.caption("This application uses a trained Random Forest classifier on the Titanic dataset and is designed for demonstration purposes.")
