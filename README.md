# Titanic Survival Prediction Project

This project builds a complete machine learning workflow around the Titanic dataset:

- Load and clean the data
- Explore the dataset with visualizations
- Train and evaluate a predictive model
- Deploy the model with Streamlit

## Project structure

- `model_utils.py` contains dataset loading, cleaning, feature engineering, and preprocessing helpers.
- `train_model.py` trains the model, saves artifacts, and writes evaluation metrics.
- `app.py` provides a Streamlit web app for interactive predictions.
- `artifacts/` stores the trained model, metrics, and EDA images.

## Setup

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Model details

A Random Forest classifier is trained with preprocessing for numeric and categorical features. The training script saves:

- the trained model as `artifacts/titanic_model.joblib`
- evaluation metrics as `artifacts/metrics.json`
- EDA plots under `artifacts/eda/`

## Notes

The app accepts passenger details such as class, sex, age, fare, and family size to predict survival probability.
