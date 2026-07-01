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
        .stApp { background: radial-gradient(circle at top left, #14213d 0%, #0b1020 45%, #060811 100%); }
        .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
        .hero-box {
            background: linear-gradient(135deg, #1e3a5f 0%, #10253f 50%, #0b1528 100%);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 22px;
            padding: 26px 30px;
            color: #f2f6ff;
            box-shadow: 0 12px 28px rgba(0,0,0,0.35);
            margin-bottom: 1.2rem;
        }
        .hero-title { font-size: 2.3rem; font-weight: 800; margin-bottom: 0.35rem; }
        .hero-subtitle { font-size: 1rem; color: #cfe3ff; line-height: 1.6; }
        .feature-card {
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 16px;
            padding: 16px;
            box-shadow: 0 4px 14px rgba(0,0,0,0.18);
            margin-bottom: 0.8rem;
        }
        .feature-title { font-size: 1rem; font-weight: 700; color: #ffffff; }
        .feature-text { font-size: 0.95rem; color: #b8c7da; margin-top: 0.25rem; }
        .stButton > button {
            border-radius: 10px;
            padding: 0.65rem 1rem;
            font-weight: 700;
            background: linear-gradient(90deg, #4f46e5, #2563eb);
            color: white;
            border: none;
            box-shadow: 0 6px 16px rgba(79, 70, 229, 0.35);
        }
        .stButton > button:hover { opacity: 0.95; transform: translateY(-1px); }
        .stTextInput > div > div > input, .stSelectbox > div > div, .stNumberInput > div > div > input {
            background-color: #111827;
            color: #f9fafb;
            border: 1px solid #334155;
        }
        .stSidebar > div {
            background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
            border-right: 1px solid rgba(255,255,255,0.06);
        }
        .stMetric { background: rgba(255,255,255,0.04); border-radius: 12px; padding: 10px; }
        .stAlert, .stSuccess, .stError, .stInfo {
            border-radius: 14px;
            border: 1px solid rgba(255,255,255,0.06);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🚢 Titanic Survival Predictor</div>
        <div class="hero-subtitle">A polished machine learning experience that estimates whether a passenger was likely to survive the Titanic disaster using profile-based predictions.</div>
    </div>
    """,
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
    st.markdown("### Why it stands out")
    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-title">✅ Smart Preprocessing</div>
            <div class="feature-text">Handles categorical and numeric inputs through a clean, reliable pipeline.</div>
        </div>
        <div class="feature-card">
            <div class="feature-title">📊 Clear Predictions</div>
            <div class="feature-text">Provides an interpretable survival outcome along with a confidence-style probability.</div>
        </div>
        <div class="feature-card">
            <div class="feature-title">🎯 Portfolio-Friendly Design</div>
            <div class="feature-text">The interface is built to look modern, polished, and presentation-ready.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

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
