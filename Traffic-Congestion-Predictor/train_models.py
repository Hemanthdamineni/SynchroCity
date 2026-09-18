#!/usr/bin/env python3
"""
Train and save traffic congestion prediction models.

This script trains per-junction regression models on traffic data
and saves them as pickle files for use by the Streamlit app.
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score

# Suppress only deprecation warnings from sklearn, keep other warnings visible
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

DAY_ENCODING = {
    'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3,
    'Friday': 4, 'Saturday': 5, 'Sunday': 6
}


def load_and_preprocess(data_path: str) -> pd.DataFrame:
    """Load traffic data and extract features."""
    df = pd.read_csv(data_path)
    df.drop(['ID'], axis=1, inplace=True)
    df['DateTime'] = pd.to_datetime(df['DateTime'])

    df['Year'] = df['DateTime'].dt.year
    df['Month'] = df['DateTime'].dt.month
    df['Date'] = df['DateTime'].dt.day
    df['Hour'] = df['DateTime'].dt.hour
    df['Day'] = df['DateTime'].dt.strftime('%A').map(DAY_ENCODING)

    return df


def train_junction_model(X_train, y_train):
    """Train an optimized Random Forest with proven good parameters."""
    # Use parameters from notebook's best results
    model = RandomForestRegressor(
        n_estimators=500,
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def main():
    # Setup
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, 'traffic.csv')
    models_dir = os.path.join(script_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)

    print("Loading and preprocessing data...")
    df = load_and_preprocess(data_path)
    print(f"Dataset shape: {df.shape}")

    feature_cols = ['Year', 'Month', 'Date', 'Hour', 'Day']
    target_col = 'Vehicles'

    # Train per-junction models
    for junction_id in [1, 2, 3, 4]:
        print(f"\n{'='*50}")
        print(f"Training model for Junction {junction_id}")
        print(f"{'='*50}")

        df_j = df[df['Junction'] == junction_id]
        X = df_j[feature_cols]
        y = df_j[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        model = train_junction_model(X_train, y_train)

        # Evaluate
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        print(f"Test R² Score: {r2:.4f}")

        # Save model with day encoding
        payload = {'model': model, 'le_day': DAY_ENCODING}
        model_path = os.path.join(models_dir, f'traffic_model_junction_{junction_id}.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(payload, f)
        print(f"Saved: {model_path}")

    print(f"\n{'='*50}")
    print("All models trained and saved successfully!")
    print(f"Models directory: {models_dir}")
    print(f"{'='*50}")


if __name__ == '__main__':
    main()
