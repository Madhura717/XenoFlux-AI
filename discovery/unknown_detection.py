"""Open-set recognition and unknown observation clustering module.

Prevents unfamiliar wildlife observations from being forced into a known
species label, and groups similar UNKNOWN embeddings into candidate clusters.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import KMeans

from utils.config import AMBIGUOUS_THRESHOLD, KNOWN_THRESHOLD, MOCK_SEED


def classify_open_set(
    embedding: list[float],
    prototypes: dict[str, list[float]],
) -> dict[str, Any]:
    """Compare an observation embedding against known species prototypes.

    Parameters
    ----------
    embedding:
        Feature vector for a single audio or image observation.
    prototypes:
        Mapping of ``species_name -> prototype_embedding`` for known species.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys:
        - ``status``: ``"KNOWN"``, ``"AMBIGUOUS"``, or ``"UNKNOWN"``
        - ``top_species``: Closest species name (or ``"Unknown Species"``)
        - ``confidence``: Similarity score mapped to ``[0, 1]``
        - ``similarity``: Raw cosine similarity to the nearest prototype

    Notes
    -----
    TODO (Phase 2): Calibrate open-set thresholds on validation data (e.g.,
    using Mahalanobis distance or energy-based scoring on real BirdNET/BioCLIP
    embeddings) instead of fixed cosine thresholds.
    """
    if not embedding or not prototypes:
        return {
            "status": "UNKNOWN",
            "top_species": "Unknown Species",
            "confidence": 0.0,
            "similarity": 0.0,
        }

    vec = np.asarray(embedding, dtype=float)
    vec_norm = float(np.linalg.norm(vec))
    if vec_norm == 0.0:
        return {
            "status": "UNKNOWN",
            "top_species": "Unknown Species",
            "confidence": 0.0,
            "similarity": 0.0,
        }

    best_species = "Unknown Species"
    best_sim = -1.0

    for species, proto in prototypes.items():
        proto_vec = np.asarray(proto, dtype=float)
        proto_norm = float(np.linalg.norm(proto_vec))
        if proto_vec.shape != vec.shape or proto_norm == 0.0:
            continue
        sim = float(np.dot(vec, proto_vec) / (vec_norm * proto_norm))
        if sim > best_sim:
            best_sim = sim
            best_species = species

    # Map cosine similarity [-1, 1] cleanly into a [0, 1] display confidence.
    confidence = round(float(np.clip((best_sim + 1.0) / 2.0, 0.0, 1.0)), 3)

    if best_sim >= KNOWN_THRESHOLD:
        status = "KNOWN"
    elif best_sim >= AMBIGUOUS_THRESHOLD:
        status = "AMBIGUOUS"
    else:
        status = "UNKNOWN"
        best_species = "Unknown Species"

    return {
        "status": status,
        "top_species": best_species,
        "confidence": confidence,
        "similarity": round(best_sim, 4),
    }


def cluster_unknowns(embeddings: list[list[float]]) -> list[int]:
    """Group unfamiliar observation embeddings into candidate clusters.

    Parameters
    ----------
    embeddings:
        List of embedding vectors (each a list of floats) belonging to
        observations flagged as ``UNKNOWN`` or ``AMBIGUOUS``.

    Returns
    -------
    list[int]
        Integer cluster label for each embedding (e.g., ``0, 1, 2, ...``).
        Returns ``-1`` when an item cannot be assigned (matching HDBSCAN
        noise convention).

    Notes
    -----
    TODO (Phase 2): Replace this lightweight mock KMeans clustering with
    **UMAP + HDBSCAN** so clusters can have arbitrary shapes and true
    outlier observations are automatically labelled ``-1``.
    """
    n_samples = len(embeddings)
    if n_samples == 0:
        return []
    if n_samples == 1:
        return [0]

    matrix = np.asarray(embeddings, dtype=float)
    n_clusters = min(3, max(2, n_samples // 3))
    n_clusters = min(n_clusters, n_samples)

    # KMeans gives deterministic, beginner-friendly mock clusters right away.
    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=MOCK_SEED)
    labels = model.fit_predict(matrix)
    return [int(label) for label in labels]
