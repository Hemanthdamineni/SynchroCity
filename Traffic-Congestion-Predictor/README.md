# Traffic Congestion Predictor

## Overview

Predict hourly vehicle counts at urban junctions using a clean, reproducible ML pipeline and a simple Streamlit app for demo. The target is `Vehicles` (regression). Inputs are engineered from `DateTime` and the `Junction` identifier.

## Features
- End-to-end notebook (`TrafficPrediction.ipynb`) for data → features → EDA → modeling → tuning → evaluation → artifact saving
- Saved models per junction: `traffic_model_junction_1.pkl` … `traffic_model_junction_4.pkl`
- Streamlit app (`streamlit_app.py`) with single and batch prediction, plus simple visualization

## Data
- File: `traffic.csv` with columns `DateTime`, `Junction`, `Vehicles`, `ID`
- Engineered features: `Year`, `Month`, `Date`, `Hour`, `DayCode`

## Setup
Option A: Using Pixi (recommended)
- Install Pixi: https://pixi.sh
- In project root, run:
  - `pixi install`
  - `pixi run notebook`
  - `pixi run streamit`

Option B: Using pip (if Pixi not available)
- Ensure Python `>=3.10,<3.12`
- Install dependencies:
  - `pip install pandas numpy matplotlib seaborn scikit-learn streamlit ipykernel blinker`
- Run the app:
  - `streamlit run streamlit_app.py`

## Usage
- Single prediction: choose Year, Month, Date, Hour, Junction
- Batch prediction: upload CSV with columns `Year, Month, Date, Hour, Junction`
- The app encodes day-of-week automatically from the date

## Training & Evaluation
- Open and run `TrafficPrediction.ipynb` to reproduce EDA, metrics, and saved models
- Metrics reported: MAE, RMSE, R2, MAPE; diagnostic plots include residuals and actual vs predicted
- Interpretability: permutation importance across features and junctions

## Notes
- If models are missing, run the notebook to regenerate them
- Plots are saved under `plots/`
