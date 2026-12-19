"""Camera-trap image analysis module for WildSense AI.

Identifies known wildlife species or flags ambiguous/unknown organisms
from field camera-trap images.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

from utils.config import EMBEDDING_DIM, KNOWN_SPECIES, MOCK_SEED
from utils.schemas import ImageResult, ObservationStatus


def analyze_image(path: str | Path) -> ImageResult:
    """Analyze a camera-trap image and return an ImageResult.

    Parameters
    ----------
    path:
        Path to an image file (e.g., ``.jpg``, ``.png``, ``.webp``).

    Returns
    -------
    ImageResult
        Structured prediction containing open-set status, top species,
        confidence in ``[0, 1]``, top-k candidates, embedding vector,
        and a human-readable explanation.

    Notes
    -----
    TODO (Phase 2): Replace this mock implementation with **BioCLIP**
    (via ``open_clip_torch``) to produce zero-shot taxonomic predictions
    and rich visual embeddings for open-set species discovery.
    """
    file_path = Path(path)
    if not file_path.name:
        raise ValueError("Image path must point to a valid filename.")

    # Use a distinct offset from audio so audio and image mocks differ even
    # when files share similar names.
    file_hash = zlib.crc32(file_path.name.encode("utf-8"))
    rng = np.random.default_rng(MOCK_SEED + 1000 + file_hash)

    status: ObservationStatus = str(
        rng.choice(
            ["KNOWN", "AMBIGUOUS", "UNKNOWN", "NOISE"],
            p=[0.50, 0.22, 0.18, 0.10],
        )
    )  # type: ignore[assignment]

    # Normalized mock image embedding (same dimension as audio embeddings).
    raw_vec = rng.normal(loc=0.0, scale=1.0, size=EMBEDDING_DIM)
    norm = float(np.linalg.norm(raw_vec)) or 1.0
    embedding = [round(float(x / norm), 5) for x in raw_vec]

    if status == "NOISE":
        top_species = "Empty Frame / Motion Blur"
        confidence = round(float(rng.uniform(0.65, 0.94)), 3)
        top_k = [
            {"species": top_species, "score": confidence},
            {"species": "Foliage Trigger", "score": round(float(rng.uniform(0.05, 0.25)), 3)},
        ]
        explanation = (
            f"Mock vision analysis classified '{file_path.name}' as a non-target "
            f"trigger ({top_species})."
        )
    else:
        picked = list(rng.choice(KNOWN_SPECIES, size=3, replace=False))
        if status == "KNOWN":
            confidence = round(float(rng.uniform(0.74, 0.97)), 3)
            top_species = str(picked[0])
            explanation = (
                f"Mock vision analysis recognized {top_species} in '{file_path.name}' "
                f"with high confidence ({confidence:.0%})."
            )
        elif status == "AMBIGUOUS":
            confidence = round(float(rng.uniform(0.45, 0.71)), 3)
            top_species = str(picked[0])
            explanation = (
                f"Mock vision analysis found partial occlusion or low lighting in "
                f"'{file_path.name}'. Best guess is {top_species} ({confidence:.0%})."
            )
        else:  # UNKNOWN
            confidence = round(float(rng.uniform(0.16, 0.44)), 3)
            top_species = "Unidentified Organism"
            explanation = (
                f"Mock vision analysis detected a subject in '{file_path.name}' that "
                f"does not closely match any known species prototype "
                f"(nearest known class: {picked[0]}). Flagged as UNKNOWN."
            )

        remaining = max(0.01, 1.0 - confidence)
        second_score = round(float(remaining * rng.uniform(0.45, 0.75)), 3)
        third_score = round(float(max(0.01, remaining - second_score)), 3)
        top_k = [
            {"species": str(picked[0]), "score": confidence},
            {"species": str(picked[1]), "score": second_score},
            {"species": str(picked[2]), "score": third_score},
        ]

    obs_id = f"IMG-{file_hash % 10000:04d}"
    return ImageResult(
        observation_id=obs_id,
        status=status,
        top_species=top_species,
        confidence=confidence,
        top_k=top_k,
        embedding=embedding,
        explanation=explanation,
    )
