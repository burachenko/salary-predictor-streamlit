# 💼 Salary Predictor — Linear Regression + Streamlit

Final project: a simple **linear regression** model that predicts an expected
**annual salary** from **years of experience**, served through an interactive
**Streamlit** web application.

## What it does

- Trains a `LinearRegression` model (scikit-learn) on a synthetic dataset where
  one feature (years of experience, `0–15`) maps to a target (annual salary, `~$30k–$90k`).
- Serializes the model and datasets with `joblib`.
- Serves predictions in a Streamlit app: pick years of experience with a slider,
  press **Predict value**, and see the predicted salary plus a scatter plot
  comparing the prediction against the closest actual data point.

## Project structure

| File | Purpose |
|------|---------|
| `model.py` | Generates data, trains the model, evaluates it (MSE), saves `*.joblib` |
| `app.py` | Streamlit UI: load model, predict, visualize prediction vs actual |
| `requirements.txt` | Python dependencies |
| `linear_regression_model.joblib` | Trained model (committed so the deployed app can load it) |
| `X.joblib`, `y.joblib` | Saved datasets used by the visualization |

## Run locally

```bash
pip install -r requirements.txt
python model.py          # trains the model and creates the .joblib files
streamlit run app.py     # launches the web app
```

Then open http://localhost:8501 in your browser.

## Deployment

Deployed on **Streamlit Community Cloud** — the app entry point is `app.py`.
The `.joblib` files are committed to the repository so the app can load the
trained model directly without retraining on the server.
