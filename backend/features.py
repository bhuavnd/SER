
import numpy as np
import librosa
import soundfile as sf
import io

def extract_feature_sequence(y: np.ndarray, sr: int, n_mfcc: int = 40, max_len: int = 130):
    # Compute MFCC sequence (n_mfcc x T) then normalize and pad/trim to max_len; return (T, n_mfcc)
    hop_length = 512
    n_fft = 2048
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length, n_fft=n_fft)
    mfcc = (mfcc - np.mean(mfcc, axis=1, keepdims=True)) / (np.std(mfcc, axis=1, keepdims=True) + 1e-6)
    T = mfcc.shape[1]
    if T < max_len:
        mfcc = np.pad(mfcc, ((0,0),(0,max_len - T)), mode="constant")
    else:
        mfcc = mfcc[:, :max_len]
    return mfcc.T.astype("float32")

def load_audio_any(path_or_bytes, sr: int = 16000):
    # Accept file path or bytes; return mono float32 waveform resampled to sr
    if isinstance(path_or_bytes, (bytes, bytearray)):
        data, fs = sf.read(io.BytesIO(path_or_bytes), dtype="float32", always_2d=False)
        if fs != sr:
            data = librosa.resample(data, orig_sr=fs, target_sr=sr)
        y = librosa.to_mono(data) if getattr(data, "ndim", 1) > 1 else data
        return y, sr
    else:
        y, fs = librosa.load(path_or_bytes, sr=sr, mono=True)
        return y.astype("float32"), sr
