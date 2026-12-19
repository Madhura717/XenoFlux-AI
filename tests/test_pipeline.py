"""Smoke test for the WildSense AI day-one mock pipeline."""

from __future__ import annotations

from audio.audio_analysis import analyze_audio
from discovery.unknown_detection import classify_open_set, cluster_unknowns
from fusion.fusion import fuse
from utils.config import VALID_STATUSES
from utils.schemas import AudioResult, FusedResult, ImageResult
from vision.image_analysis import analyze_image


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


def test_mock_pipeline_returns_valid_fused_results() -> None:
    """Mock pipeline returns valid FusedResult for multimodal and single-modality inputs."""
    audio_res = analyze_audio("sample_bird_call.wav")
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

    # Verify open-set classification and clustering helpers run cleanly on mock embeddings.
    prototypes = {"Nilgiri Tahr": image_res.embedding}
    open_set_out = classify_open_set(audio_res.embedding, prototypes)
    assert open_set_out["status"] in ("KNOWN", "AMBIGUOUS", "UNKNOWN")

    clusters = cluster_unknowns([audio_res.embedding, image_res.embedding, fused_both.embedding])
    assert len(clusters) == 3
    assert all(isinstance(label, int) for label in clusters)
