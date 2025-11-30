
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Masking
from tensorflow.keras.optimizers import Adam

def build_lstm_model(n_features: int = 40, n_classes: int = 7, timesteps: int = 130) -> Sequential:
    m = Sequential([
        Masking(mask_value=0.0, input_shape=(timesteps, n_features)),
        LSTM(128, return_sequences=True),
        Dropout(0.3),
        LSTM(64),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(n_classes, activation="softmax")
    ])
    m.compile(optimizer=Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m
