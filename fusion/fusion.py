"""Multimodal fusion module for WildSense AI.

Combines audio predictions, camera-trap image predictions, and ecological
metadata into a single open-set decision with ecological plausibility and
investigation priority scores.
"""

from __future__ import annotations

import zlib
from typing import Any

import numpy as np

from utils.config import MOCK_SEED
from utils.schemas import AudioResult, FusedResult, ImageResult, ObservationStatus


def fuse(
    audio_result: AudioResult | None,
    image_result: ImageResult | None,
    metadata: dict[str, Any] | None = None,
) -> FusedResult:
    """Fuse audio, vision, and ecological metadata into a FusedResult.

    Parameters
    ----------
    audio_result:
        Output from ``audio.audio_analysis.analyze_audio``, or ``None`` if
        no audio file was provided.
    image_result:
        Output from ``vision.image_analysis.analyze_image``, or ``None`` if
        no camera-trap image was provided.
    metadata:
        Optional ecological metadata dictionary (e.g., ``habitat``,
        ``elevation_m``, ``location``, ``timestamp``).

    Returns
    -------
    FusedResult
        Combined prediction with status, top species, confidence, top-k list,
        fused embedding, explanation, ecological plausibility ``[0, 1]``,
        and investigation priority ``[0, 1]``.

    Raises
    ------
    ValueError
        If both ``audio_result`` and ``image_result`` are ``None``.

    Notes
    -----
    TODO (Phase 2): Replace the mock ecological plausibility score with a
    real **GBIF** (Global Biodiversity Information Facility) occurrence API
    lookup conditioned on GPS coordinates, elevation, and season.
    """
    if audio_result is None and image_result is None:
        raise ValueError("Provide at least one modality (audio_result or image_result).")

    meta = metadata or {}

    # Collect available modalities.
    available = [r for r in (audio_result, image_result) if r is not None]
    obs_id_parts = [r.observation_id for r in available]
    observation_id = "FUS-" + "-".join(part.split("-")[-1] for part in obs_id_parts)

    # Deterministic mock ecological plausibility (TODO: replace with GBIF query).
    seed_key = zlib.crc32((observation_id + str(meta.get("habitat", ""))).encode("utf-8"))
    rng = np.random.default_rng(MOCK_SEED + 2000 + seed_key)
    plausibility = round(float(rng.uniform(0.35, 0.98)), 3)

    # Fuse embeddings by averaging available vectors and re-normalizing.
    valid_embeddings = [np.asarray(r.embedding, dtype=float) for r in available if r.embedding]
    if valid_embeddings:
        min_len = min(len(v) for v in valid_embeddings)
        stacked = np.vstack([v[:min_len] for v in valid_embeddings])
        mean_vec = stacked.mean(axis=0)
        norm = float(np.linalg.norm(mean_vec)) or 1.0
        fused_embedding = [round(float(x / norm), 5) for x in mean_vec]
    else:
        fused_embedding = []

    # Merge top-k lists by averaging scores for shared species labels.
    score_buckets: dict[str, list[float]] = {}
    for res in available:
        for item in res.top_k:
            name = str(item.get("species", "Unknown"))
            score = float(item.get("score", 0.0))
            score_buckets.setdefault(name, []).append(score)

    merged_top_k = sorted(
        (
            {"species": name, "score": round(float(sum(scores) / len(scores)), 3)}
            for name, scores in score_buckets.items()
        ),
        key=lambda x: float(x["score"]),
        reverse=True,
    )[:5]

    # Decide fused status, species, confidence, and explanation.
    status: ObservationStatus
    if audio_result is not None and image_result is None:
        status = audio_result.status
        top_species = audio_result.top_species
        confidence = round(float(audio_result.confidence), 3)
        explanation = f"Audio-only observation. {audio_result.explanation}"
    elif image_result is not None and audio_result is None:
        status = image_result.status
        top_species = image_result.top_species
        confidence = round(float(image_result.confidence), 3)
        explanation = f"Image-only observation. {image_result.explanation}"
    else:
        assert audio_result is not None and image_result is not None
        status, top_species, confidence, explanation = _combine_two_modalities(
            audio_result, image_result
        )

    # Calculate investigation priority (0 = low, 1 = urgent for ecologists).
    # UNKNOWN and low-plausibility surprises get the highest priority.
    base_priority = {
        "UNKNOWN": 0.85,
        "AMBIGUOUS": 0.60,
        "KNOWN": 0.20,
        "NOISE": 0.05,
    }[status]
    uncertainty_boost = (1.0 - confidence) * 0.12
    novelty_habitat_boost = (1.0 - plausibility) * 0.08 if status != "NOISE" else 0.0
    investigation_priority = round(
        float(np.clip(base_priority + uncertainty_boost + novelty_habitat_boost, 0.0, 1.0)),
        3,
    )

    if meta:
        habitat = meta.get("habitat", "unspecified habitat")
        elevation = meta.get("elevation_m")
        elev_text = f" at {elevation} m" if elevation is not None else ""
        explanation += (
            f" Ecological context: {habitat}{elev_text} "
            f"(mock GBIF plausibility: {plausibility:.0%})."
        )
    else:
        explanation += (
            f" Mock ecological plausibility: {plausibility:.0%} "
            f"(upload CSV metadata for richer context)."
        )

    return FusedResult(
        observation_id=observation_id,
        status=status,
        top_species=top_species,
        confidence=confidence,
        top_k=merged_top_k,
        embedding=fused_embedding,
        explanation=explanation,
        ecological_plausibility=plausibility,
        investigation_priority=investigation_priority,
    )


def _combine_two_modalities(
    audio_result: AudioResult,
    image_result: ImageResult,
) -> tuple[ObservationStatus, str, float, str]:
    """Internal helper to reconcile audio and image predictions."""
    a_status, i_status = audio_result.status, image_result.status

    if a_status == "NOISE" and i_status == "NOISE":
        return (
            "NOISE",
            "Environmental / Empty Trigger",
            round(float((audio_result.confidence + image_result.confidence) / 2.0), 3),
            "Both audio and camera-trap image were classified as non-biological noise.",
        )

    if a_status == "NOISE":
        return (
            i_status,
            image_result.top_species,
            round(float(image_result.confidence), 3),
            f"Audio was environmental noise ({audio_result.top_species}), so fusion "
            f"relied on the camera-trap image: {image_result.explanation}",
        )

    if i_status == "NOISE":
        return (
            a_status,
            audio_result.top_species,
            round(float(audio_result.confidence), 3),
            f"Image was an empty/blur trigger ({image_result.top_species}), so fusion "
            f"relied on the audio clip: {audio_result.explanation}",
        )

    # Open-set rule: never force an UNKNOWN observation into a known species silently.
    if a_status == "UNKNOWN" and i_status == "UNKNOWN":
        return (
            "UNKNOWN",
            "Unidentified Species (Audio + Image)",
            round(float(min(audio_result.confidence, image_result.confidence)), 3),
            "Both audio and image look unfamiliar compared to known prototypes. "
            "Strongly flagged as UNKNOWN for clustering and expert review.",
        )

    if a_status == "UNKNOWN" or i_status == "UNKNOWN":
        best_known = audio_result if a_status == "KNOWN" else image_result
        unknown_mod = "audio" if a_status == "UNKNOWN" else "image"
        return (
            "AMBIGUOUS" if (a_status == "KNOWN" or i_status == "KNOWN") else "UNKNOWN",
            f"Unconfirmed ({best_known.top_species})"
            if (a_status == "KNOWN" or i_status == "KNOWN")
            else "Unidentified Species",
            round(float((audio_result.confidence + image_result.confidence) / 2.0), 3),
            f"Cross-modal mismatch: {unknown_mod} modality was flagged UNKNOWN while "
            f"the other modality suggested {best_known.top_species}. Kept open for review.",
        )

    if a_status == "KNOWN" and i_status == "KNOWN":
        if audio_result.top_species == image_result.top_species:
            boosted = min(0.99, (audio_result.confidence + image_result.confidence) / 2.0 + 0.05)
            return (
                "KNOWN",
                audio_result.top_species,
                round(float(boosted), 3),
                f"Strong multimodal agreement: both audio and image identified "
                f"{audio_result.top_species}.",
            )
        # Disagreement between two confident modalities -> AMBIGUOUS.
        best = audio_result if audio_result.confidence >= image_result.confidence else image_result
        return (
            "AMBIGUOUS",
            f"{audio_result.top_species} / {image_result.top_species}",
            round(float(best.confidence * 0.8), 3),
            f"Conflicting detections: audio suggested {audio_result.top_species} "
            f"({audio_result.confidence:.0%}), while image suggested "
            f"{image_result.top_species} ({image_result.confidence:.0%}).",
        )

    # At least one AMBIGUOUS (and neither is NOISE or UNKNOWN).
    best = audio_result if audio_result.confidence >= image_result.confidence else image_result
    avg_conf = round(float((audio_result.confidence + image_result.confidence) / 2.0), 3)
    return (
        "AMBIGUOUS",
        best.top_species,
        avg_conf,
        f"Partial certainty across modalities. Audio: {audio_result.top_species} "
        f"({a_status}), Image: {image_result.top_species} ({i_status}).",
    )
