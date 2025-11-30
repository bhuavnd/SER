# Speech Emotion Recognition (LSTM)

This is a complete demo that mirrors the attached UI and includes:
- **Frontend**: Tailwind HTML with recording/upload and results
- **Backend**: FastAPI `/predict` with MFCC + LSTM
- **Training**: TensorFlow training on **RAVDESS** (with "calm" merged into "neutral").

## Structure
```
ser-lstm/
  backend/
    app.py
    features.py
    model.py
    saved_models/
    requirements.txt
  training/
    train.py
  frontend/
    index.html
  README.md
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
```

## Dataset
Download the RAVDESS speech audio subset and set:
```bash
export RAVDESS_DIR=/path/to/RAVDESS
# Windows PowerShell: $env:RAVDESS_DIR="C:\path\to\RAVDESS"
```

## Train
```bash
python training/train.py
```
Outputs go to `backend/saved_models/`:
- `emotion_lstm.h5` (best)
- `emotion_lstm_final.h5`
- `label_encoder.pkl`

## Run API
```bash
uvicorn backend.app:app --reload
```

## Open Frontend
Open `frontend/index.html` (it points to `http://127.0.0.1:8000`).

**Tip:** Use short (2–4s) speech clips. We resample to 16kHz, extract 40 MFCCs over 130 frames.
