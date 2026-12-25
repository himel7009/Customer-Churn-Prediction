"""Checks that a customer gets the same score alone, in a batch, and from the API."""
import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api import app
from src.config import BASE_DIR, BEST_MODEL_PATH, NUMERICAL_COLS, TARGET_COL
from src.data_loader import load_bank_data
from src.features import FeaturePipeline

PROFILE = NUMERICAL_COLS + ["Geography", "Gender"]


@pytest.fixture(scope="module")
def customers():
    return load_bank_data().drop(columns=[TARGET_COL])


@pytest.fixture(scope="module")
def pipeline():
    return FeaturePipeline().load()


@pytest.fixture(scope="module")
def model():
    return joblib.load(BEST_MODEL_PATH)


def test_single_customer_scores_the_same_as_in_a_batch(customers, pipeline, model):
    sample = customers.sample(60, random_state=1)
    batch = model.predict_proba(pipeline.transform(sample)[0])[:, 1]
    alone = [
        model.predict_proba(pipeline.transform(sample.iloc[[i]])[0])[0, 1] for i in range(len(sample))
    ]
    np.testing.assert_allclose(alone, batch, rtol=1e-6)


def test_country_and_gender_reach_the_model(customers, pipeline):
    row = customers[(customers.Geography == "Germany") & (customers.Gender == "Male")].iloc[[0]]
    encoded = pipeline.transform(row)[0].iloc[0]
    assert (encoded.Geography_Germany, encoded.Geography_Spain, encoded.Gender_Male) == (1, 0, 1)


def test_bad_files_get_a_clear_message(customers, pipeline):
    row = customers.iloc[[0]]
    with pytest.raises(ValueError, match="Missing required column.*Age"):
        pipeline.transform(row.drop(columns=["Age"]))
    with pytest.raises(ValueError, match="Unknown Geography: Italy"):
        pipeline.transform(row.assign(Geography="Italy"))
    with pytest.raises(ValueError, match="Balance is empty or not a number"):
        pipeline.transform(row.assign(Balance=None))


def test_api(customers, pipeline, model):
    row = customers[customers.Geography == "Spain"].iloc[[0]]
    expected = float(model.predict_proba(pipeline.transform(row)[0])[0, 1])
    body = row[PROFILE].iloc[0].to_dict()
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/predict", json=body).json()["churn_probability"] == round(expected, 4)
        batch = client.post("/batch-predict", json=[body]).json()
        assert batch["predictions"][0]["churn_probability"] == round(expected, 4)
        assert client.post("/predict", json={**body, "Geography": "Italy"}).status_code == 422
        assert client.post("/batch-predict", json=[]).status_code == 422


def test_dashboard_runs_and_predicts():
    page = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=60).run()
    assert not page.exception
    page.selectbox[0].select("Germany")
    page.button[0].click().run()
    assert not page.exception
    assert any("Risk (" in m.value for m in page.markdown)
