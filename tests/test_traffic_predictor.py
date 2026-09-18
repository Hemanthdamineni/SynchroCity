"""Tests for Traffic-Congestion-Predictor models."""

import pytest
import pickle
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

MODELS_DIR = Path(__file__).parent.parent / "Traffic-Congestion-Predictor" / "models"


class TestModelFiles:
    """Test that trained model files exist and are loadable."""

    @pytest.mark.parametrize("junction_id", [1, 2, 3, 4])
    def test_model_file_exists(self, junction_id):
        model_path = MODELS_DIR / f"traffic_model_junction_{junction_id}.pkl"
        assert model_path.exists(), f"Model file for junction {junction_id} not found"

    @pytest.mark.parametrize("junction_id", [1, 2, 3, 4])
    def test_model_loads(self, junction_id):
        model_path = MODELS_DIR / f"traffic_model_junction_{junction_id}.pkl"
        with open(model_path, 'rb') as f:
            payload = pickle.load(f)
        assert 'model' in payload
        assert 'le_day' in payload

    @pytest.mark.parametrize("junction_id", [1, 2, 3, 4])
    def test_model_can_predict(self, junction_id):
        import pandas as pd
        model_path = MODELS_DIR / f"traffic_model_junction_{junction_id}.pkl"
        with open(model_path, 'rb') as f:
            payload = pickle.load(f)
        model = payload['model']

        # Create sample input
        X = pd.DataFrame([{
            'Year': 2017, 'Month': 6, 'Date': 15,
            'Hour': 8, 'Day': 4  # Thursday
        }])
        prediction = model.predict(X)
        assert len(prediction) == 1
        assert prediction[0] > 0


class TestDayEncoding:
    """Test day encoding mapping."""

    def test_all_days_encoded(self):
        expected = {
            'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3,
            'Friday': 4, 'Saturday': 5, 'Sunday': 6
        }
        model_path = MODELS_DIR / "traffic_model_junction_1.pkl"
        with open(model_path, 'rb') as f:
            payload = pickle.load(f)
        assert payload['le_day'] == expected
