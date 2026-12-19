"""Audio analysis module for WildSense AI.

Separates environmental noise from biological calls and predicts known
species or flags ambiguous/unknown bioacoustic observations.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

from utils.config import (
    EMBEDDING_DIM,
    ENVIRONMENTAL_NOISE_LABELS,
    KNOWN_SPECIES,
    MOCK_SEED,
)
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
        Structured prediction containing open-set status, top species
        (or environmental noise label), confidence in ``[0, 1]``,
        top-k candidates, embedding vector, and a human-readable explanation.

    Notes
    -----
    TODO (Phase 2): Replace this mock implementation with **BirdNET** (for
    bioacoustic species classification and embeddings) and/or **PANNs**
    (AudioSet tagger to separate environmental noise such as wind, rain,
    and streams from biological vocalizations).
    """
    file_path = Path(path)
    if not file_path.name:
        raise ValueError("Audio path must point to a valid filename.")

    # Derive a deterministic seed from MOCK_SEED + filename so results are
    # reproducible across runs while still varying across different files.
    file_hash = zlib.crc32(file_path.name.encode("utf-8"))
    rng = np.random.default_rng(MOCK_SEED + file_hash)

    # Pick a realistic mock status.
    status: ObservationStatus = str(
        rng.choice(
            ["KNOWN", "AMBIGUOUS", "UNKNOWN", "NOISE"],
            p=[0.45, 0.25, 0.15, 0.15],
        )
    )  # type: ignore[assignment]

    # Build a normalized random embedding representing the audio clip.
    raw_vec = rng.normal(loc=0.0, scale=1.0, size=EMBEDDING_DIM)
    norm = float(np.linalg.norm(raw_vec)) or 1.0
    embedding = [round(float(x / norm), 5) for x in raw_vec]

    # Choose top-k candidates and confidence consistent with the status.
    if status == "NOISE":
        noise_label = str(rng.choice(ENVIRONMENTAL_NOISE_LABELS))
        confidence = round(float(rng.uniform(0.65, 0.96)), 3)
        top_k = [
            {"species": noise_label, "score": confidence},
            {"species": "Background Canopy", "score": round(float(rng.uniform(0.05, 0.25)), 3)},
        ]
        top_species = noise_label
        explanation = (
            f"Mock audio analysis flagged '{file_path.name}' as environmental noise "
            f"({noise_label}). No strong biological vocalization detected."
        )
    else:
        picked = list(rng.choice(KNOWN_SPECIES, size=3, replace=False))
        if status == "KNOWN":
            confidence = round(float(rng.uniform(0.75, 0.96)), 3)
            top_species = str(picked[0])
            explanation = (
                f"Mock audio analysis matched '{file_path.name}' to {top_species} "
                f"with high confidence ({confidence:.0%})."
            )
        elif status == "AMBIGUOUS":
            confidence = round(float(rng.uniform(0.45, 0.71)), 3)
            top_species = str(picked[0])
            explanation = (
                f"Mock audio analysis found overlapping/faint call features in "
                f"'{file_path.name}'. Closest match is {top_species}, but confidence "
                f"is moderate ({confidence:.0%})."
            )
        else:  # UNKNOWN
            confidence = round(float(rng.uniform(0.18, 0.44)), 3)
            top_species = "Unrecognized Vocalization"
            explanation = (
                f"Mock audio analysis detected a biological call in '{file_path.name}' "
                f"that lies outside known species prototypes (closest hint: {picked[0]}). "
                f"Flagged as UNKNOWN for open-set discovery."
            )

        remaining = max(0.01, 1.0 - confidence)
        second_score = round(float(remaining * rng.uniform(0.45, 0.75)), 3)
        third_score = round(float(max(0.01, remaining - second_score)), 3)
        top_k = [
            {"species": str(picked[0]), "score": confidence},
            {"species": str(picked[1]), "score": second_score},
            {"species": str(picked[2]), "score": third_score},
        ]

    obs_id = f"AUD-{file_hash % 10000:04d}"
    return AudioResult(
        observation_id=obs_id,
        status=status,
        top_species=top_species,
        confidence=confidence,
        top_k=top_k,
        embedding=embedding,
        explanation=explanation,
    )
