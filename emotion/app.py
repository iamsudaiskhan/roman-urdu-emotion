"""Small web demo:  uvicorn emotion.app:app"""
import os
from functools import lru_cache
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .model import predict

app = FastAPI(title="Roman Urdu emotion detection")


class Text(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


@lru_cache
def model():
    path = Path(os.environ.get("EMOTION_MODEL", "artifacts/model.joblib"))
    if not path.exists():
        raise HTTPException(503, "No trained model. Run: python -m emotion.train <data.csv>")
    return joblib.load(path)


@app.get("/")
def page():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.post("/predict")
def predict_text(body: Text):
    if not body.text.strip():
        raise HTTPException(422, "Text is empty")
    return predict(model(), body.text)
