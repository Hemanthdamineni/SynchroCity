import streamlit as st
import pandas as pd
import numpy as np
import pickle
import datetime as dt
import calendar
from pathlib import Path

st.set_page_config(page_title="Traffic Congestion Predictor", layout="centered")

# Default day encoding (used if not present in model file)
DEFAULT_DAY_MAP = {
    'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3,
    'Friday': 4, 'Saturday': 5, 'Sunday': 6
}


def _find_models_dir():
    """Find the models directory relative to this script or working directory."""
    # Try relative to script location first
    script_dir = Path(__file__).parent
    models_dir = script_dir / "models"
    if models_dir.exists() and any(models_dir.glob("*.pkl")):
        return models_dir

    # Try relative to working directory
    cwd_models = Path.cwd() / "models"
    if cwd_models.exists() and any(cwd_models.glob("*.pkl")):
        return cwd_models

    # Try parent directory (if running from project root)
    parent_models = script_dir.parent / "Traffic-Congestion-Predictor" / "models"
    if parent_models.exists() and any(parent_models.glob("*.pkl")):
        return parent_models

    return None


@st.cache_resource
def load_models():
    """Load trained models from the models directory."""
    models_dir = _find_models_dir()

    if models_dir is None:
        st.error(
            "Model files not found. Please run training first:\n\n"
            "```bash\n"
            "cd Traffic-Congestion-Predictor\n"
            "python train_models.py\n"
            "```"
        )
        return [], DEFAULT_DAY_MAP

    # Find all model files
    model_files = sorted(models_dir.glob("traffic_model_junction_*.pkl"))

    if not model_files:
        st.error(f"No model files found in {models_dir}")
        return [], DEFAULT_DAY_MAP

    models = []
    le_day = None

    for model_file in model_files:
        try:
            with open(model_file, 'rb') as f:
                obj = pickle.load(f)
                if isinstance(obj, dict):
                    model = obj.get('model', obj)
                    le_day = obj.get('le_day', le_day)
                else:
                    model = obj
                models.append(model)
        except Exception as e:
            st.error(f"Failed to load {model_file.name}: {e}")

    if le_day is None:
        le_day = DEFAULT_DAY_MAP

    if not models:
        st.error("No models could be loaded successfully")
        return [], DEFAULT_DAY_MAP

    return models, le_day

def day_to_code(year:int, month:int, date:int, le_day:dict):
    d = dt.datetime(year, month, date)
    name = calendar.day_name[d.weekday()]
    return le_day.get(name, 0)

def predict_one(models, le_day):
    st.subheader("Single Prediction")
    cols = st.columns(2)
    year = cols[0].number_input("Year", min_value=2015, max_value=2026, value=2017)
    month = cols[1].number_input("Month", min_value=1, max_value=12, value=6)
    date = cols[0].number_input("Date", min_value=1, max_value=31, value=15)
    hour = cols[1].number_input("Hour", min_value=0, max_value=23, value=8)
    junction = st.selectbox("Junction", [1,2,3,4], index=0)
    code = day_to_code(year, month, date, le_day)
    if st.button("Predict"):
        m = models[junction-1]
        X_row = pd.DataFrame([{ 'Year': year, 'Month': month, 'Date': date, 'Hour': hour, 'DayCode': code, 'Day': code }])
        names = getattr(m, 'feature_names_in_', None)
        if names is not None:
            for a,b in [('Day','DayCode'), ('DayCode','Day')]:
                if a in names and a not in X_row.columns and b in X_row.columns:
                    X_row[a] = X_row[b]
            X_row = X_row[[c for c in names]]
        else:
            X_row = X_row[['Year','Month','Date','Hour','DayCode']]
        y = m.predict(X_row)
        y = int(np.ceil(y[0]))
        st.success(f"Predicted vehicles at Junction {junction}: {y}")

def predict_batch(models, le_day):
    st.subheader("Batch Prediction")
    st.caption("Upload CSV with columns: Year, Month, Date, Hour, Junction")
    up = st.file_uploader("CSV", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        req = {"Year","Month","Date","Hour","Junction"}
        if not req.issubset(df.columns):
            st.error("Missing required columns")
            return
        df["DayCode"] = [day_to_code(y,m,d,le_day) for y,m,d in zip(df["Year"],df["Month"],df["Date"]) ]
        preds = []
        for j in [1,2,3,4]:
            sub = df[df["Junction"]==j]
            if len(sub)==0:
                continue
            sub = sub.copy()
            if "Day" not in sub.columns:
                sub["Day"] = sub["DayCode"]
            m = models[j-1]
            names = getattr(m, 'feature_names_in_', None)
            if names is not None:
                for a,b in [("Day","DayCode"),("DayCode","Day")]:
                    if a in names and a not in sub.columns and b in sub.columns:
                        sub[a] = sub[b]
                X = sub[[c for c in names]]
            else:
                X = sub[["Year","Month","Date","Hour","DayCode"]]
            yhat = m.predict(X)
            preds.append(pd.DataFrame({
                "Junction": j,
                "Index": sub.index,
                "Predicted": np.ceil(yhat).astype(int)
            }))
        out = pd.concat(preds, ignore_index=True).set_index("Index").sort_index()
        df_out = df.join(out[["Predicted"]])
        st.dataframe(df_out)
        by_j = df_out.groupby("Junction")["Predicted"].mean().reset_index()
        st.bar_chart(by_j.set_index("Junction"))

def main():
    st.title("Traffic Congestion Predictor")
    models, le_day = load_models()
    tabs = st.tabs(["Predict", "Batch"])
    with tabs[0]:
        predict_one(models, le_day)
    with tabs[1]:
        predict_batch(models, le_day)

if __name__ == "__main__":
    main()
