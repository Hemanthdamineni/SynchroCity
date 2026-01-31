import streamlit as st
import pandas as pd
import numpy as np
import pickle
import datetime as dt
import calendar

st.set_page_config(page_title="Traffic Congestion Predictor", layout="centered")

@st.cache_resource
def load_models():
    default_map = {
        'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3,
        'Friday': 4, 'Saturday': 5, 'Sunday': 6
    }
    candidates = [
        [
            'models/traffic_model_junction_1.pkl',
            'models/traffic_model_junction_2.pkl',
            'models/traffic_model_junction_3.pkl',
            'models/traffic_model_junction_4.pkl',
        ],
        [
            'models/final_model_junction_1.pkl',
            'models/final_model_junction_2.pkl',
            'models/final_model_junction_3.pkl',
            'models/final_model_junction_4.pkl',
        ],
        [
            'final_model_junction_1.pkl',
            'final_model_junction_2.pkl',
            'final_model_junction_3.pkl',
            'final_model_junction_4.pkl',
        ],
    ]
    files = None
    for group in candidates:
        try:
            # verify first file exists
            with open(group[0], 'rb'):
                files = group
                break
        except Exception:
            continue
    if files is None:
        st.error("Model files not found. Ensure models exist in 'models/' or project root.")
        return [], default_map
    models = []
    le_day = None
    for f in files:
        try:
            with open(f, 'rb') as h:
                obj = pickle.load(h)
                if isinstance(obj, dict):
                    model = obj.get('model', obj)
                    le_day = obj.get('le_day', le_day)
                else:
                    model = obj
                models.append(model)
        except Exception as e:
            st.error(f"Failed to load {f}: {e}")
    if le_day is None:
        le_day = default_map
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
