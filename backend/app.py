
import os, pickle, numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from tensorflow.keras.models import load_model
from .features import extract_feature_sequence, load_audio_any

CANONICAL = ["happy","sad","angry","neutral","fear","surprise","disgust"]

app = FastAPI(title="Speech Emotion Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictResponse(BaseModel):
    top_emotion: str
    probabilities: dict

def _load_assets():
    models_dir = os.path.join(os.path.dirname(__file__), "saved_models")
    model_path = os.path.join(models_dir, "emotion_lstm.h5")
    le_path = os.path.join(models_dir, "label_encoder.pkl")
    if not (os.path.exists(model_path) and os.path.exists(le_path)):
        return None, None
    model = load_model(model_path)
    with open(le_path, "rb") as f:
        label_encoder = pickle.load(f)
    return model, label_encoder

MODEL, LABEL_ENCODER = _load_assets()

@app.get("/health")
def health():
    return {"status":"ok", "model_loaded": MODEL is not None}

@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    global MODEL, LABEL_ENCODER
    if MODEL is None or LABEL_ENCODER is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train and place files in backend/saved_models.")
    audio_bytes = await file.read()
    try:
        y, sr = load_audio_any(audio_bytes, sr=16000)
        X = extract_feature_sequence(y, sr, n_mfcc=40, max_len=130)
        X = np.expand_dims(X, axis=0)
        probs = MODEL.predict(X, verbose=0)[0]
        classes = list(LABEL_ENCODER.classes_)
        labeled = {cls: float(p) for cls, p in zip(classes, probs)}
        if set(classes) == set(CANONICAL):
            ordered = {k: labeled.get(k, 0.0) for k in CANONICAL}
        else:
            ordered = labeled
        top = max(ordered.items(), key=lambda kv: kv[1])[0]
        return PredictResponse(top_emotion=top, probabilities=ordered)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process audio: {e}")
