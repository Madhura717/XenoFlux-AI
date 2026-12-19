"""Preprocessing helpers for audio, images, and ecological metadata CSVs."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd
from PIL import Image


def save_bytes_to_temp_file(data: bytes, filename: str) -> Path:
    """Write uploaded bytes to a temporary file while keeping its extension."""
    suffix = Path(filename).suffix or ".bin"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(data)
        tmp.flush()
    finally:
        tmp.close()
    return Path(tmp.name)


def compute_mel_spectrogram(
    audio_path: str | Path,
    n_mels: int = 128,
    max_duration_sec: float = 30.0,
) -> dict[str, Any]:
    """Load an audio file with librosa and compute a log-Mel spectrogram.

    Returns a dictionary containing:
    - ``spec_db``: 2D numpy array ``(n_mels, n_frames)`` in decibels
    - ``times``: 1D array of frame timestamps in seconds
    - ``freqs``: 1D array of Mel band center frequencies in Hz
    - ``sample_rate``: loaded sample rate
    - ``duration_sec``: audio duration shown in the spectrogram
    - ``rms_mean``: average root-mean-square signal energy
    """
    y, sr = librosa.load(str(audio_path), sr=None, duration=max_duration_sec, mono=True)
    if y.size == 0:
        raise ValueError("The uploaded audio file contains no samples.")

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, fmax=min(sr / 2, 16000))
    spec_db = librosa.power_to_db(mel, ref=np.max)
    times = librosa.times_like(spec_db, sr=sr)
    freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=0.0, fmax=min(sr / 2, 16000))
    duration_sec = float(librosa.get_duration(y=y, sr=sr))
    rms_mean = float(np.mean(librosa.feature.rms(y=y)))

    return {
        "spec_db": spec_db,
        "times": times,
        "freqs": freqs,
        "sample_rate": int(sr),
        "duration_sec": round(duration_sec, 2),
        "rms_mean": round(rms_mean, 4),
    }


def load_image_from_bytes(image_bytes: bytes) -> tuple[Image.Image, dict[str, Any]]:
    """Decode uploaded image bytes safely using Pillow and return basic metadata."""
    img = Image.open(io.BytesIO(image_bytes))
    img.load()  # Force decoding now so corrupt images fail early.
    info = {
        "width": img.width,
        "height": img.height,
        "mode": img.mode,
        "format": img.format or "Unknown",
    }
    return img, info


def load_metadata_csv(csv_bytes: bytes) -> pd.DataFrame:
    """Parse uploaded ecological metadata CSV bytes into a pandas DataFrame."""
    df = pd.read_csv(io.BytesIO(csv_bytes))
    if df.empty:
        raise ValueError("The uploaded CSV file has no rows.")
    return df
