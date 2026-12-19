"""Smoke test for the WildSense AI day-one mock pipeline."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from audio.audio_analysis import analyze_audio
from discovery.unknown_detection import classify_open_set, cluster_unknowns
from fusion.fusion import fuse
from utils.config import VALID_STATUSES
from utils.schemas import AudioResult, FusedResult, ImageResult
from vision.image_analysis import analyze_image


def _write_temp_wav(path: Path, freq_hz: float = 440.0, sr: int = 32000) -> Path:
    """Create a short synthetic WAV clip for smoke testing."""
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    samples = np.clip(0.5 * np.sin(2.0 * np.pi * freq_hz * t), -1.0, 1.0)
    pcm = (samples * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _assert_valid_fused_result(result: FusedResult) -> None:
    """Validate dataclass fields and value ranges for a FusedResult."""
    assert isinstance(result, FusedResult)
    assert isinstance(result.observation_id, str) and result.observation_id
    assert result.status in VALID_STATUSES
    assert isinstance(result.top_species, str) and result.top_species
    assert 0.0 <= result.confidence <= 1.0
    assert isinstance(result.top_k, list)
    assert isinstance(result.embedding, list)
    assert all(isinstance(v, float) for v in result.embedding)
    assert isinstance(result.explanation, str) and len(result.explanation) > 0
    assert 0.0 <= result.ecological_plausibility <= 1.0
    assert 0.0 <= result.investigation_priority <= 1.0


def test_mock_pipeline_returns_valid_fused_results(tmp_path: Path) -> None:
    """Pipeline returns valid FusedResult for multimodal and single-modality inputs."""
    audio_path = _write_temp_wav(tmp_path / "sample_bird_call.wav")
    audio_res = analyze_audio(audio_path)
    image_res = analyze_image("sample_camera_trap.jpg")
    metadata = {"habitat": "Shola Forest", "elevation_m": 1920}

    assert isinstance(audio_res, AudioResult)
    assert isinstance(image_res, ImageResult)

    # 1. Both audio and image present
    fused_both = fuse(audio_res, image_res, metadata)
    _assert_valid_fused_result(fused_both)

    # 2. Image only (audio is None)
    fused_image_only = fuse(None, image_res, metadata)
    _assert_valid_fused_result(fused_image_only)

    # 3. Audio only (image is None)
    fused_audio_only = fuse(audio_res, None, metadata)
    _assert_valid_fused_result(fused_audio_only)

    # Verify open-set classification and clustering helpers run cleanly on embeddings.
    prototypes = {"Class A": image_res.embedding}
    open_set_out = classify_open_set(image_res.embedding, prototypes)
    assert open_set_out["status"] in ("KNOWN", "AMBIGUOUS", "UNKNOWN")

    clusters = cluster_unknowns([image_res.embedding, image_res.embedding, image_res.embedding])
    assert len(clusters) == 3
    assert all(isinstance(label, int) for label in clusters)
