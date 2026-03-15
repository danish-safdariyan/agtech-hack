"""
Audio → 1024-d feature vector for acoustic pest detection.
Uses mel spectrogram (or MFCC) to match typical bioacoustic / Kaggle pipelines.
Tune SAMPLE_RATE, N_FFT, N_MELS, etc. to match your Kaggle training.
"""

import numpy as np

# Match these to your Kaggle notebook for best results
SAMPLE_RATE = 22050  # Hz
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 32
FEATURE_DIM = 1024  # (N_MELS * time_steps) or (32 * 32)
DURATION_SEC = 2.0   # clip length (pad/trim to this)


def load_audio(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load WAV and return mono waveform (samples)."""
    try:
        import librosa
    except ImportError:
        raise ImportError("Install librosa: pip install librosa")
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def waveform_to_mel_spectrogram(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    n_mels: int = N_MELS,
) -> np.ndarray:
    """Compute log-mel spectrogram (n_mels, time)."""
    try:
        import librosa
    except ImportError:
        raise ImportError("Install librosa: pip install librosa")
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.astype(np.float32)


def mel_to_feature_1024(mel: np.ndarray, target_dim: int = FEATURE_DIM) -> np.ndarray:
    """
    Reshape mel spectrogram to a 1024-d vector.
    Mel shape (n_mels, time) → resize to (32, 32) → flatten.
    """
    from scipy.ndimage import zoom
    n_mels, n_time = mel.shape
    # target 32*32 = 1024
    h, w = 32, 32
    if n_mels != h or n_time != w:
        zoom_factors = (h / n_mels, w / n_time)
        mel = zoom(mel, zoom_factors, order=1)
    return mel.flatten()[:target_dim].astype(np.float32)


def mfcc_to_feature_1024(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Alternative: MFCC-based 1024-d feature (13 coeffs × ~79 frames ≈ 1027, truncate).
    Use if your Kaggle model was trained on MFCCs.
    """
    try:
        import librosa
    except ImportError:
        raise ImportError("Install librosa: pip install librosa")
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=N_FFT, hop_length=HOP_LENGTH)
    # (13, time) → flatten and pad/truncate to 1024
    flat = mfcc.flatten()
    if len(flat) >= FEATURE_DIM:
        return flat[:FEATURE_DIM].astype(np.float32)
    out = np.zeros(FEATURE_DIM, dtype=np.float32)
    out[:len(flat)] = flat
    return out


def audio_file_to_embedding(
    path: str,
    use_mfcc: bool = False,
    duration_sec: float = DURATION_SEC,
) -> np.ndarray:
    """
    Load audio file and return 1024-d feature vector for the pest classifier.
    """
    y = load_audio(path)
    # Optional: pad/trim to fixed duration
    n_samples = int(SAMPLE_RATE * duration_sec)
    if len(y) > n_samples:
        y = y[:n_samples]
    elif len(y) < n_samples:
        y = np.pad(y, (0, n_samples - len(y)), mode="constant")
    if use_mfcc:
        return mfcc_to_feature_1024(y)
    mel = waveform_to_mel_spectrogram(y)
    return mel_to_feature_1024(mel)
