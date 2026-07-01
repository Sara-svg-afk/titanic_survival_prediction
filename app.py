from __future__ import annotations

import joblib
import streamlit as st

from model_utils import MODEL_PATH, build_input_frame


@st.cache_resource
def load_model_bundle():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")

st.title("Titanic Survival Predictor")
st.write("Enter passenger details to estimate the likelihood of survival.")

bundle = load_model_bundle()
model = bundle["model"]

with st.form("prediction_form"):
    name = st.text_input("Name", value="Doe, Mr. John")
    pclass = st.selectbox("Passenger class", [1, 2, 3], index=2)
    sex = st.selectbox("Sex", ["male", "female"], index=0)
    age = st.number_input("Age", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
    sibsp = st.number_input("Siblings/Spouses aboard", min_value=0, max_value=10, value=0)
    parch = st.number_input("Parents/Children aboard", min_value=0, max_value=10, value=0)
    fare = st.number_input("Fare", min_value=0.0, max_value=500.0, value=20.0, step=1.0)
    embarked = st.selectbox("Embarked", ["S", "C", "Q"], index=0)

    submitted = st.form_submit_button("Predict Survival")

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
    st.success(f"Predicted survival: {'Yes' if prediction == 1 else 'No'}")
    st.info(f"Survival probability: {probability:.1%}")
    st.caption("This app uses a trained Random Forest classifier on the Titanic dataset.")
