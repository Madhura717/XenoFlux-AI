"""Real, dataset-agnostic audio analysis pipeline for WildSense AI.

Runs:
    embedder.get_embedding(path)
      -> noise_filter.is_noise(label_probs, audio)
      -> open_set.classify_open_set(embedding, prototypes, thresholds)

No species names or dataset layouts are hardcoded here.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

from audio import embedder
from audio.noise_filter import is_noise
from discovery.open_set import classify_open_set, load_state
from utils.config import PROTOTYPES_PATH, THRESHOLDS_PATH
from utils.schemas import AudioResult, ObservationStatus


def analyze_audio(path: str | Path) -> AudioResult:
    """Analyze a field audio recording and return an AudioResult.

    Parameters
    ----------
    path:
        Path to an audio file (e.g., ``.wav``, ``.mp3``, ``.flac``).

    Returns
    -------
    AudioResult
        Structured prediction containing status (``KNOWN``, ``AMBIGUOUS``,
        ``UNKNOWN``, or ``NOISE``), top species, confidence in ``[0, 1]``,
        top-k candidates, embedding vector, and a plain-English explanation.
    """
    file_path = Path(path)
    file_hash = zlib.crc32((file_path.name or "audio").encode("utf-8"))
    obs_id = f"AUD-{file_hash % 10000:04d}"

    if not file_path.exists():
        return AudioResult(
            observation_id=obs_id,
            status="UNKNOWN",
            top_species="Unreadable Audio",
            confidence=0.0,
            top_k=[],
            embedding=[],
            explanation=f"Audio file could not be found: '{file_path}'.",
        )

    # Step 1: Load waveform and extract embedding (+ PANNs label probabilities).
    try:
        audio, sr = embedder.load_audio_clip(file_path)
        embedding_arr, label_probs = embedder.get_embedding(file_path)
        embedding_list = [round(float(x), 6) for x in embedding_arr.tolist()]
    except Exception as exc:
        return AudioResult(
            observation_id=obs_id,
            status="UNKNOWN",
            top_species="Unreadable Audio",
            confidence=0.0,
            top_k=[],
            embedding=[],
            explanation=(
                f"Could not extract audio features from '{file_path.name}': {exc}"
            ),
        )

    # Step 2: Separate environmental noise from biological sound.
    try:
        noisy, noise_reason, noise_score = is_noise(label_probs, audio, sample_rate=sr)
    except Exception as exc:
        noisy, noise_reason, noise_score = (
            False,
            f"Noise filter skipped due to error ({exc}).",
            0.0,
        )

    if noisy:
        return AudioResult(
            observation_id=obs_id,
            status="NOISE",
            top_species="Environmental Noise",
            confidence=round(float(np.clip(noise_score, 0.0, 1.0)), 3),
            top_k=[{"species": "Environmental Noise", "score": round(float(noise_score), 3)}],
            embedding=embedding_list,
            explanation=noise_reason,
        )

    # Step 3: Load saved reference prototypes and run open-set classification.
    state = load_state(PROTOTYPES_PATH, THRESHOLDS_PATH)
    if state is None:
        return AudioResult(
            observation_id=obs_id,
            status="UNKNOWN",
            top_species="Unknown",
            confidence=0.0,
            top_k=[],
            embedding=embedding_list,
            explanation=f"no reference dataset loaded. ({noise_reason})",
        )

    proto_data, thresholds = state
    try:
        open_set_out = classify_open_set(embedding_arr, proto_data, thresholds)
    except Exception as exc:
        return AudioResult(
            observation_id=obs_id,
            status="UNKNOWN",
            top_species="Unknown",
            confidence=0.0,
            top_k=[],
            embedding=embedding_list,
            explanation=f"Open-set classification failed: {exc}",
        )

    top_k_formatted = [
        {"species": str(species), "score": float(sim)}
        for species, sim in open_set_out.get("top_k", [])
    ]
    mode_note = " (fallback MFCC/spectral embedder)" if embedder.USING_FALLBACK else ""
    explanation = f"{open_set_out['explanation']} {noise_reason}{mode_note}"
    status: ObservationStatus = open_set_out["status"]  # type: ignore[assignment]

    return AudioResult(
        observation_id=obs_id,
        status=status,
        top_species=str(open_set_out["top_species"]),
        confidence=float(np.clip(open_set_out["confidence"], 0.0, 1.0)),
        top_k=top_k_formatted,
        embedding=embedding_list,
        explanation=explanation.strip(),
    )
