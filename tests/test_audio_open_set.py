"""Tests for the dataset-agnostic audio pipeline and open-set classifier.

Generates synthetic sine-wave and white-noise WAV files in a temp folder,
builds prototypes for 3 fake "species" folders, and verifies:
  (a) a clip from a known folder is classified as KNOWN
  (b) a clip of a very different frequency is classified as UNKNOWN
  (c) pure white noise is classified as NOISE
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from audio import audio_analysis, embedder
from discovery.open_set import build_prototypes, calibrate_thresholds
from scripts.build_prototypes import build_reference_from_path
from utils.data_loader import load_dataset


def _write_wav(path: Path, samples: np.ndarray, sr: int = 32000) -> None:
    """Write a mono 16-bit PCM WAV file using the Python standard library."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _make_sine(freq_hz: float, duration_sec: float = 1.5, sr: int = 32000) -> np.ndarray:
    """Create a clean sine-wave signal at the requested frequency."""
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    return 0.6 * np.sin(2.0 * np.pi * freq_hz * t)


def test_audio_open_set_known_unknown_noise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end check using librosa fallback: KNOWN, UNKNOWN, and NOISE."""
    # Force the deterministic librosa MFCC + spectral fallback so this test
    # does not depend on whether PANNs weights are installed on the machine.
    monkeypatch.setattr(embedder, "_load_panns_model", lambda: None)
    monkeypatch.setattr(embedder, "USING_FALLBACK", True)

    sr = 32000
    dataset_dir = tmp_path / "synthetic_dataset"

    # Build 3 clearly distinct fake "species" folders (3 clips per folder).
    species_freqs = {
        "species_alpha": [430.0, 440.0, 450.0],
        "species_beta": [1180.0, 1200.0, 1220.0],
        "species_gamma": [2780.0, 2800.0, 2820.0],
    }
    for sp_name, freqs in species_freqs.items():
        for i, freq in enumerate(freqs):
            _write_wav(dataset_dir / sp_name / f"clip_{i}.wav", _make_sine(freq, sr=sr), sr=sr)

    # Confirm the auto-detecting data loader recognizes folder-per-species layout.
    df, report = load_dataset(dataset_dir)
    assert report["layout"] == "folder_per_species"
    assert report["rows"] == 9
    assert report["num_classes"] == 3

    # Build prototypes + calibrate thresholds into tmp_path (do not pollute models/).
    proto_path = tmp_path / "prototypes.npz"
    thresh_path = tmp_path / "thresholds.json"
    summary = build_reference_from_path(
        dataset_dir,
        prototypes_path=proto_path,
        thresholds_path=thresh_path,
    )
    assert summary["num_species"] == 3
    assert summary["thresholds"]["samples_used"] == 9

    # Point analyze_audio at the temporary prototype & threshold files.
    monkeypatch.setattr(audio_analysis, "PROTOTYPES_PATH", proto_path)
    monkeypatch.setattr(audio_analysis, "THRESHOLDS_PATH", thresh_path)

    # (a) A clip from a known folder -> KNOWN
    known_clip = dataset_dir / "species_alpha" / "clip_1.wav"
    res_known = audio_analysis.analyze_audio(known_clip)
    assert res_known.status == "KNOWN", res_known.explanation

    # (b) A clip of a very different frequency -> UNKNOWN
    unknown_clip = tmp_path / "unknown_high_freq.wav"
    _write_wav(unknown_clip, _make_sine(7500.0, sr=sr), sr=sr)
    res_unknown = audio_analysis.analyze_audio(unknown_clip)
    assert res_unknown.status == "UNKNOWN", res_unknown.explanation

    # (c) Pure white noise -> NOISE
    rng = np.random.default_rng(42)
    noise_clip = tmp_path / "pure_white_noise.wav"
    _write_wav(noise_clip, rng.normal(0.0, 0.35, size=int(sr * 1.5)), sr=sr)
    res_noise = audio_analysis.analyze_audio(noise_clip)
    assert res_noise.status == "NOISE", res_noise.explanation


def test_open_set_drops_rare_class() -> None:
    """Classes with fewer than 2 samples are moved to the rare list with a warning."""
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.98, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.05, 0.99, 0.0],
            [0.0, 0.0, 1.0],  # singleton rare class
        ],
        dtype=np.float32,
    )
    labels = ["A", "A", "B", "B", "RareOne"]

    with pytest.warns(UserWarning, match="RareOne"):
        proto_data = build_prototypes(embeddings, labels)

    assert "RareOne" in proto_data["rare"]
    assert set(proto_data["prototypes"].keys()) == {"A", "B"}

    thresholds = calibrate_thresholds(embeddings, labels, proto_data)
    assert thresholds["samples_used"] == 4


def test_real_panns_path_does_not_crash(tmp_path: Path) -> None:
    """Smoke-test real PANNs inference when the local checkpoint is present."""
    checkpoint_path = Path.home() / "panns_data" / "Cnn14_mAP=0.431.pth"
    if not checkpoint_path.exists():
        pytest.skip(f"PANNs checkpoint not found at {checkpoint_path}")
    if not embedder._PANNS_AVAILABLE:
        pytest.skip("panns_inference/torch not installed in this environment")

    clip_path = tmp_path / "panns_smoke.wav"
    _write_wav(clip_path, _make_sine(880.0, duration_sec=1.2, sr=32000), sr=32000)

    embedding, label_probs = embedder.get_embedding(clip_path)
    assert isinstance(embedding, np.ndarray)
    assert embedding.ndim == 1 and embedding.size > 0
    assert np.all(np.isfinite(embedding))
    assert isinstance(label_probs, dict)
