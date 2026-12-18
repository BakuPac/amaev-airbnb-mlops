import pickle
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import train
from api import app


@pytest.fixture
def listings():
    return pd.DataFrame({
        "listing_id": [1, 1, 2, 2, 3, 3],
        "latitude": [55.1] * 6,
        "longitude": [37.2] * 6,
        "accommodates": [2, 3, 2, 4, 4, 5],
        "bathrooms": [1] * 6,
        "bedrooms": [1, 1, 2, 2, 3, 3],
        "beds": [2] * 6,
        "minimum_nights": [1] * 6,
        "neighbourhood_cleansed": ["Centre"] * 6,
        "property_type": ["Apartment"] * 6,
        "room_type": ["Entire home"] * 6,
        "price": [50, 60, 70, 80, 90, 100],
    })


@pytest.fixture
def pipeline(listings):
    features = listings.drop(columns=["listing_id", "price"])
    return train.build_pipeline(n_estimators=3, n_jobs=1).fit(features, listings["price"])


def test_read_and_split_data(listings, monkeypatch):
    rows = pd.concat([listings, listings.iloc[[0]]], ignore_index=True)
    client = Mock()
    client.get_object.return_value = {"Body": BytesIO(rows.to_csv(index=False).encode())}
    monkeypatch.setattr(train.boto3, "client", Mock(return_value=client))
    monkeypatch.setenv("KEY_ID", "test-key")
    monkeypatch.setenv("ACCESS_KEY", "test-secret")

    loaded = train.read_s3_csv("test-bucket", "listings.csv")
    client.get_object.assert_called_once_with(Bucket="test-bucket", Key="listings.csv")
    pd.testing.assert_frame_equal(loaded, rows)

    X_train, X_test, y_train, y_test = train.split_data(loaded)
    train_ids = loaded.loc[X_train.index, "listing_id"]
    test_ids = loaded.loc[X_test.index, "listing_id"]
    assert set(train_ids).isdisjoint(test_ids)
    assert len(X_train) + len(X_test) == len(listings)
    assert X_train.columns.tolist() == listings.columns.drop(["listing_id", "price"]).tolist()
    pd.testing.assert_series_equal(y_train, loaded.loc[X_train.index, "price"])
    pd.testing.assert_series_equal(y_test, loaded.loc[X_test.index, "price"])


def test_pipeline_transforms_and_predicts(listings, pipeline):
    features = listings.drop(columns=["listing_id", "price"]).iloc[:2].copy()
    features.loc[0, "latitude"] = np.nan
    features.loc[1, "room_type"] = "Unseen room type"

    transformed = pipeline.named_steps["preprocessor"].transform(features)
    assert transformed.shape[0] == len(features)
    predictions = pipeline.predict(features)
    assert predictions.shape == (len(features),)
    assert np.isfinite(predictions).all()


def test_pipeline_pickle_round_trip(listings, pipeline, tmp_path):
    features = listings.drop(columns=["listing_id", "price"])
    path = tmp_path / "model.pkl"
    train.save_pipeline(pipeline, path)
    with path.open("rb") as model_file:
        loaded = pickle.load(model_file)
    np.testing.assert_allclose(loaded.predict(features), pipeline.predict(features))


def test_predict_endpoint(listings, pipeline, tmp_path, monkeypatch):
    train.save_pipeline(pipeline, tmp_path / "model.pkl")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    features = listings.drop(columns=["listing_id", "price"]).iloc[[0]].copy()
    features.loc[0, "latitude"] = np.nan
    payload = {**features.iloc[0].to_dict(), "latitude": None}

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {"prediction": pytest.approx(pipeline.predict(features)[0])}
