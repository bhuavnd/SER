
import os, glob, re, pickle, numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import set_random_seed
from backend.features import extract_feature_sequence, load_audio_any
from backend.model import build_lstm_model

DATA_DIR = os.environ.get("RAVDESS_DIR", "./RAVDESS")
SAVE_DIR = os.environ.get("SAVE_DIR", "./backend/saved_models")
TIMESTEPS = 130
N_MFCC = 40
RANDOM_SEED = 42
CLASSES = ["happy","sad","angry","neutral","fear","surprise","disgust"]

set_random_seed(RANDOM_SEED)

EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise"
}

def iter_audio_files(root):
    for path in glob.glob(os.path.join(root, "**", "*.wav"), recursive=True):
        yield path

def label_from_filename(path):
    m = re.search(r"\d{2}-\d{2}-(\d{2})-\d{2}-\d{2}-\d{2}-\d{2}\.wav$", path.replace("\\","/"))
    if not m:
        return None
    code = m.group(1)
    label = EMOTION_MAP.get(code)
    if label == "calm":
        label = "neutral"
    return label

def build_dataset():
    X, y = [], []
    for wav in iter_audio_files(DATA_DIR):
        lab = label_from_filename(wav)
        if lab not in CLASSES:
            continue
        try:
            y_wav, sr = load_audio_any(wav, sr=16000)
            feat = extract_feature_sequence(y_wav, sr, n_mfcc=N_MFCC, max_len=TIMESTEPS)
            X.append(feat); y.append(lab)
        except Exception as e:
            print("skip", wav, e)
    X = np.array(X, dtype="float32"); y = np.array(y)
    print("Dataset:", X.shape, y.shape, sorted(set(y)))
    return X, y

def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    X, y = build_dataset()
    le = LabelEncoder(); y_i = le.fit_transform(y)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y_i, test_size=0.15, random_state=RANDOM_SEED, stratify=y_i)

    classes = np.unique(y_tr)
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_tr)
    class_weight = {int(c): float(w) for c, w in zip(classes, cw)}

    model = build_lstm_model(n_features=N_MFCC, n_classes=len(le.classes_), timesteps=TIMESTEPS)

    ckpt = ModelCheckpoint(os.path.join(SAVE_DIR, "emotion_lstm.h5"), monitor="val_accuracy", save_best_only=True, verbose=1)
    early = EarlyStopping(monitor="val_accuracy", patience=12, restore_best_weights=True)
    rlrop = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, verbose=1)

    model.fit(X_tr, y_tr, validation_data=(X_te, y_te), epochs=60, batch_size=32,
              class_weight=class_weight, callbacks=[ckpt, early, rlrop], verbose=2)

    with open(os.path.join(SAVE_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)
    model.save(os.path.join(SAVE_DIR, "emotion_lstm_final.h5"))
    print("Training complete. Saved to", SAVE_DIR)

if __name__ == "__main__":
    main()
