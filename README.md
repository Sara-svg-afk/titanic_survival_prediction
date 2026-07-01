# Titanic Survival Prediction Project

This project showcases a complete end-to-end machine learning workflow using the Titanic dataset. It demonstrates how to collect data, clean it, explore it, train a predictive model, evaluate its performance, and deploy it as an interactive web application with Streamlit.

## Highlights

- Data loading and preprocessing with pandas
- Exploratory data analysis with seaborn and matplotlib
- Feature engineering for a classification problem
- Model training, evaluation, and hyperparameter tuning
- A polished Streamlit dashboard for real-time predictions

## Project Structure

- [model_utils.py](model_utils.py) contains the dataset loading, cleaning, feature engineering, and preprocessing logic.
- [train_model.py](train_model.py) trains the classification model and saves evaluation artifacts.
- [app.py](app.py) provides the interactive Streamlit interface.
- [artifacts/](artifacts/) stores the trained model, evaluation metrics, and EDA plots.

## Setup

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Model Details

A Random Forest classifier is trained with preprocessing for both numeric and categorical features. The workflow saves:

- the trained model as [artifacts/titanic_model.joblib](artifacts/titanic_model.joblib)
- evaluation metrics as [artifacts/metrics.json](artifacts/metrics.json)
- EDA visualizations in [artifacts/eda/](artifacts/eda/)

## Example Use Case

Users can input passenger details such as class, sex, age, fare, and family size to receive a survival prediction and a probability score.

## Professional Notes

The application is designed as a portfolio-ready example of a data science project that combines modeling, evaluation, and deployment in one workflow.
