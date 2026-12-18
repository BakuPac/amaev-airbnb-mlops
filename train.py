import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def read_s3_csv(bucket, key):
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
        aws_access_key_id=os.environ["KEY_ID"],
        aws_secret_access_key=os.environ["ACCESS_KEY"],
    )

    response = s3.get_object(Bucket=bucket, Key=key)
    with response["Body"] as body:
        return pd.read_csv(body)


NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights"
]

CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type"
]


def split_data(df):
    df = df.drop_duplicates().reset_index(drop=True)
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X = df[features]
    y = df["price"]
    groups = df["listing_id"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]
    return X_train, X_test, y_train, y_test


def build_pipeline(**model_params):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                NUMERIC_FEATURES
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            )
        ]
    )

    params = {"n_estimators": 100, "random_state": 42, "n_jobs": -1}
    params.update(model_params)
    model = RandomForestRegressor(**params)

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )


def evaluate(y_true, y_pred):
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2_score(y_true, y_pred),
    }


def save_pipeline(pipeline, model_path):
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as model_file:
        pickle.dump(pipeline, model_file)


def main():
    s3_bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    s3_key = os.getenv("S3_KEY", "prepared/listings.csv")
    model_path = Path(os.getenv("MODEL_DIR", ".")) / "model.pkl"

    df = read_s3_csv(s3_bucket, s3_key)
    X_train, X_test, y_train, y_test = split_data(df)
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    for name, value in evaluate(y_test, pipeline.predict(X_test)).items():
        print(f"{name.upper()}: {value:.4f}")

    save_pipeline(pipeline, model_path)
    print("Модель сохранена:", model_path)


if __name__ == "__main__":
    main()
