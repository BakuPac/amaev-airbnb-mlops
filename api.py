import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, FiniteFloat


class Listing(BaseModel):
    latitude: FiniteFloat | None
    longitude: FiniteFloat | None
    accommodates: FiniteFloat | None
    bathrooms: FiniteFloat | None
    bedrooms: FiniteFloat | None
    beds: FiniteFloat | None
    minimum_nights: FiniteFloat | None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app):
    model_path = Path(os.getenv("MODEL_DIR", ".")) / "model.pkl"

    with model_path.open("rb") as model_file:
        app.state.pipeline = pickle.load(model_file)

    yield


app = FastAPI(lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing, request: Request):
    row = {
        name: float("nan") if value is None else value
        for name, value in listing.model_dump().items()
    }
    features = pd.DataFrame([row])

    prediction = request.app.state.pipeline.predict(features)[0]
    return {"prediction": float(prediction)}
