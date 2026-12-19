"""Audio embedding extractor for WildSense AI.

Uses PANNs (``panns_inference.AudioTagging``) on CPU when installed and
available. If ``torch``, ``panns_inference``, or the checkpoint files are
missing or fail to load (common on Windows without ``~/panns_data``), it
automatically falls back to a librosa MFCC + spectral-statistics embedding
and sets ``USING_FALLBACK = True``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np

from utils.config import (
    LOUDEST_WINDOW_SEC,
    MAX_AUDIO_SEC,
    MIN_AUDIO_SEC,
    TARGET_SAMPLE_RATE,
)

# Wrap optional heavy imports so a missing ~/panns_data folder or missing
# package can never crash the app at import time on Windows.
_PANNS_IMPORT_ERROR: str = ""
try:
    import torch
    from panns_inference import AudioTagging, labels as panns_labels

    _PANNS_AVAILABLE = True
except Exception as exc:  # pragma: no cover - depends on environment
    AudioTagging = None  # type: ignore[assignment,misc]
    panns_labels = None  # type: ignore[assignment]
    _PANNS_AVAILABLE = False
    _PANNS_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

# Public module flags read by the dashboard to display a visible warning banner.
USING_FALLBACK: bool = not _PANNS_AVAILABLE
FALLBACK_REASON: str = (
    f"PANNs not available ({_PANNS_IMPORT_ERROR}). Using librosa MFCC + spectral fallback."
    if not _PANNS_AVAILABLE
    else ""
)

# Lazy-loaded model cache so we only load weights once per Python process.
_MODEL: Any = None
_MODEL_LOAD_FAILED: bool = False


def _load_panns_model() -> Any | None:
    """Lazy-load the PANNs AudioTagging model on CPU, caching it once."""
    global _MODEL, _MODEL_LOAD_FAILED, USING_FALLBACK, FALLBACK_REASON

    if not _PANNS_AVAILABLE:
        USING_FALLBACK = True
        return None
    if _MODEL is not None:
        return _MODEL
    if _MODEL_LOAD_FAILED:
        USING_FALLBACK = True
        return None

    original_torch_load = torch.load

    def _torch_load_weights_unsafe(*args: Any, **kwargs: Any) -> Any:
        # PyTorch >= 2.6 defaults weights_only=True, which breaks older pickle
        # checkpoints like PANNs Cnn14. Using weights_only=False is only safe
        # here because the checkpoint is the official PANNs file we downloaded ourselves.
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    try:
        # checkpoint_path=None lets panns_inference use its default ~/panns_data path.
        torch.load = _torch_load_weights_unsafe
        _MODEL = AudioTagging(checkpoint_path=None, device="cpu")
        USING_FALLBACK = False
        FALLBACK_REASON = ""
        return _MODEL
    except Exception as exc:  # pragma: no cover - depends on local checkpoint
        _MODEL_LOAD_FAILED = True
        USING_FALLBACK = True
        FALLBACK_REASON = (
            f"PANNs model failed to load ({type(exc).__name__}: {exc}). "
            "Using librosa MFCC + spectral fallback."
        )
        return None
    finally:
        torch.load = original_torch_load


def load_audio_clip(path: str | Path) -> tuple[np.ndarray, int]:
    """Load an audio file as 32 kHz mono with safe length handling.

    - Clips shorter than 1 s are zero-padded to 1 s.
    - Clips longer than 30 s are trimmed to the loudest 10 s window.
    """
    audio, sr = librosa.load(str(path), sr=TARGET_SAMPLE_RATE, mono=True)
    audio = np.asarray(audio, dtype=np.float32)

    min_samples = int(MIN_AUDIO_SEC * TARGET_SAMPLE_RATE)
    max_samples = int(MAX_AUDIO_SEC * TARGET_SAMPLE_RATE)
    win_samples = int(LOUDEST_WINDOW_SEC * TARGET_SAMPLE_RATE)

    if audio.size == 0:
        return np.zeros(min_samples, dtype=np.float32), TARGET_SAMPLE_RATE

    # Replace any NaN/Inf values so downstream DSP never crashes.
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

    if audio.size < min_samples:
        pad_total = min_samples - audio.size
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        audio = np.pad(audio, (pad_left, pad_right), mode="constant")
    elif audio.size > max_samples:
        # Fast sliding-window energy scan using cumulative sum of squares.
        energy = np.cumsum(np.square(audio, dtype=np.float64))
        window_energy = energy[win_samples:] - energy[:-win_samples]
        best_start = int(np.argmax(window_energy))
        audio = audio[best_start : best_start + win_samples]

    return audio, int(sr)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Safely L2-normalize a 1D numpy vector."""
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _extract_fallback_embedding(audio: np.ndarray, sr: int) -> np.ndarray:
    """Build a discriminative MFCC + spectral-statistics vector using librosa.

    Drops MFCC c0 (pure loudness offset) and balances feature blocks so
    clips of different frequencies are clearly separated by cosine similarity.
    """
    n_fft = 2048
    hop_length = 512

    # MFCCs (skip c0 which reflects loudness rather than spectral shape).
    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=21, n_fft=n_fft, hop_length=hop_length
    )
    mfcc_body = mfcc[1:]  # shape: (20, frames)
    mfcc_mean = _l2_normalize(np.mean(mfcc_body, axis=1))
    mfcc_std = _l2_normalize(np.std(mfcc_body, axis=1))

    # Coarse Mel spectral profile (normalized power distribution captures pitch cleanly).
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_mels=24, n_fft=n_fft, hop_length=hop_length, fmax=sr / 2
    )
    mel_mean = np.mean(mel, axis=1)
    mel_log = np.log1p(mel_mean * 100.0)
    mel_unit = _l2_normalize(mel_log)

    # Compact spectral summary statistics scaled to [0, 1] before normalizing.
    nyquist = max(sr / 2.0, 1.0)
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length)
    bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length)
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length)
    flatness = librosa.feature.spectral_flatness(y=audio, n_fft=n_fft, hop_length=hop_length)
    zcr = librosa.feature.zero_crossing_rate(y=audio, hop_length=hop_length)
    rms = librosa.feature.rms(y=audio, hop_length=hop_length)

    stats = np.array(
        [
            float(np.mean(centroid)) / nyquist,
            float(np.std(centroid)) / nyquist,
            float(np.mean(bandwidth)) / nyquist,
            float(np.std(bandwidth)) / nyquist,
            float(np.mean(rolloff)) / nyquist,
            float(np.std(rolloff)) / nyquist,
            float(np.mean(flatness)),
            float(np.std(flatness)),
            float(np.mean(zcr)),
            float(np.std(zcr)),
            float(np.mean(rms)),
            float(np.std(rms)),
        ],
        dtype=np.float32,
    )
    stats_unit = _l2_normalize(stats)

    # Concatenate balanced blocks and L2-normalize the final vector.
    combined = np.concatenate(
        [
            mfcc_mean * 0.50,
            mfcc_std * 0.15,
            mel_unit * 0.75,
            stats_unit * 0.35,
        ]
    )
    return _l2_normalize(np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0))


def get_embedding(path: str | Path) -> tuple[np.ndarray, dict[str, float]]:
    """Extract an audio embedding and AudioSet label probabilities.

    Parameters
    ----------
    path:
        Path to an audio recording (``.wav``, ``.mp3``, ``.flac``, etc.).

    Returns
    -------
    tuple[np.ndarray, dict[str, float]]
        ``(embedding, label_probs)`` where ``embedding`` is a 1D float32
        L2-normalized vector and ``label_probs`` maps AudioSet label names
        to probabilities (empty dict ``{}`` when using the librosa fallback).
    """
    global USING_FALLBACK, FALLBACK_REASON

    audio, sr = load_audio_clip(path)
    model = _load_panns_model()

    if model is not None:
        try:
            # PANNs expects shape (batch, samples).
            clipwise_output, embedding_batch = model.inference(audio[None, :])
            emb = _l2_normalize(np.asarray(embedding_batch[0], dtype=np.float32))
            probs_arr = np.asarray(clipwise_output[0], dtype=float)
            label_probs: dict[str, float] = {}
            if panns_labels is not None:
                for label_name, prob in zip(panns_labels, probs_arr):
                    label_probs[str(label_name)] = float(prob)
            USING_FALLBACK = False
            return emb, label_probs
        except Exception as exc:  # pragma: no cover - runtime safety
            USING_FALLBACK = True
            FALLBACK_REASON = (
                f"PANNs inference failed ({type(exc).__name__}: {exc}). "
                "Using librosa MFCC + spectral fallback."
            )

    USING_FALLBACK = True
    emb = _extract_fallback_embedding(audio, sr)
    return emb, {}
