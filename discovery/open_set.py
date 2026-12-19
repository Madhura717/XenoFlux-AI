"""Dataset-agnostic open-set recognition for WildSense AI.

Works on any 1D float embedding vectors (audio, image, or numeric CSV
features). Builds L2-normalized class prototypes, calibrates thresholds
using leave-one-out cosine similarity, classifies observations as
``KNOWN``, ``AMBIGUOUS``, or ``UNKNOWN``, and saves/loads reference state.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from utils.config import PROTOTYPES_PATH, THRESHOLDS_PATH


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Safely L2-normalize a 1D float vector."""
    arr = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def _unwrap_prototypes(prototypes: dict[str, Any]) -> dict[str, np.ndarray]:
    """Accept either the full dict from build_prototypes or a plain mapping."""
    if "prototypes" in prototypes and isinstance(prototypes["prototypes"], dict):
        return {
            str(k): _l2_normalize(np.asarray(v, dtype=np.float32))
            for k, v in prototypes["prototypes"].items()
        }
    return {
        str(k): _l2_normalize(np.asarray(v, dtype=np.float32))
        for k, v in prototypes.items()
    }


def build_prototypes(
    embeddings: np.ndarray | Sequence[Sequence[float]],
    labels: Sequence[str],
    min_samples_per_class: int = 2,
) -> dict[str, Any]:
    """Build L2-normalized mean prototype vectors for each class.

    Classes with fewer than ``min_samples_per_class`` samples are excluded
    from the prototypes and returned in the ``"rare"`` list with a warning.

    Parameters
    ----------
    embeddings:
        2D array-like of shape ``(n_samples, dim)``.
    labels:
        Sequence of class/species names of length ``n_samples``.
    min_samples_per_class:
        Minimum number of examples needed to form a reliable prototype.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys:
        - ``prototypes``: ``{label: np.ndarray}`` (L2-normalized)
        - ``counts``: ``{label: int}`` for included classes
        - ``rare``: ``list[str]`` of dropped classes with too few samples
        - ``warnings``: ``list[str]`` describing any dropped rare classes
    """
    emb_arr = np.asarray(embeddings, dtype=np.float32)
    if emb_arr.ndim != 2 or len(labels) != emb_arr.shape[0]:
        raise ValueError(
            "embeddings must be a 2D array with the same number of rows as labels."
        )

    grouped: dict[str, list[np.ndarray]] = {}
    for vec, raw_label in zip(emb_arr, labels):
        label = str(raw_label).strip()
        if not label:
            continue
        grouped.setdefault(label, []).append(_l2_normalize(vec))

    proto_map: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    rare: list[str] = []
    warn_messages: list[str] = []

    for label in sorted(grouped.keys()):
        vecs = grouped[label]
        if len(vecs) < min_samples_per_class:
            rare.append(label)
            msg = (
                f"Class '{label}' has only {len(vecs)} sample(s) "
                f"(< {min_samples_per_class}); moved to rare list."
            )
            warn_messages.append(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
            continue

        mean_vec = np.mean(np.vstack(vecs), axis=0)
        proto_map[label] = _l2_normalize(mean_vec)
        counts[label] = len(vecs)

    return {
        "prototypes": proto_map,
        "counts": counts,
        "rare": rare,
        "warnings": warn_messages,
    }


def calibrate_thresholds(
    embeddings: np.ndarray | Sequence[Sequence[float]],
    labels: Sequence[str],
    prototypes: dict[str, Any],
    own_percentile: float = 5.0,
    margin_percentile: float = 5.0,
) -> dict[str, Any]:
    """Calibrate open-set thresholds using leave-one-out cosine similarity.

    Parameters
    ----------
    embeddings:
        2D array-like of shape ``(n_samples, dim)``.
    labels:
        Sequence of class labels matching ``embeddings``.
    prototypes:
        Output dict from ``build_prototypes`` or plain ``{label: vector}`` dict.
    own_percentile:
        Percentile of leave-one-out own-class similarity for ``known_threshold``.
    margin_percentile:
        Low percentile of ``(best - second_best)`` similarity on correctly
        matched samples for ``margin_threshold``.

    Returns
    -------
    dict[str, Any]
        Calibrated threshold dictionary containing ``known_threshold``,
        ``margin_threshold``, ``samples_used``, ``correct_samples``,
        ``own_sim_mean``, and ``own_sim_min``.
    """
    emb_arr = np.asarray(embeddings, dtype=np.float32)
    proto_map = _unwrap_prototypes(prototypes)

    if emb_arr.ndim != 2 or len(labels) != emb_arr.shape[0] or not proto_map:
        return {
            "known_threshold": 0.72,
            "margin_threshold": 0.08,
            "samples_used": 0,
            "correct_samples": 0,
            "own_sim_mean": 0.0,
            "own_sim_min": 0.0,
            "num_classes": len(proto_map),
        }

    # Group normalized vectors by included prototype classes.
    by_class: dict[str, list[np.ndarray]] = {k: [] for k in proto_map}
    for vec, raw_label in zip(emb_arr, labels):
        lbl = str(raw_label).strip()
        if lbl in by_class:
            by_class[lbl].append(_l2_normalize(vec))

    own_sims: list[float] = []
    margins_correct: list[float] = []
    samples_used = 0
    correct_samples = 0

    class_names = sorted(proto_map.keys())
    for cls in class_names:
        cls_vecs = by_class.get(cls, [])
        if len(cls_vecs) < 2:
            continue

        # Leave-one-out: evaluate each sample against its class mean WITHOUT itself.
        cls_matrix = np.vstack(cls_vecs)
        cls_sum = np.sum(cls_matrix, axis=0)

        for vec in cls_vecs:
            loo_proto = _l2_normalize(cls_sum - vec)
            own_sim = float(np.dot(vec, loo_proto))
            own_sims.append(own_sim)
            samples_used += 1

            # Compare against LOO own prototype and all other class prototypes.
            sims: list[tuple[str, float]] = []
            for other in class_names:
                p_vec = loo_proto if other == cls else proto_map[other]
                sims.append((other, float(np.dot(vec, p_vec))))
            sims.sort(key=lambda item: item[1], reverse=True)

            best_label, best_sim = sims[0]
            if best_label == cls:
                correct_samples += 1
                if len(sims) >= 2:
                    second_sim = sims[1][1]
                    margins_correct.append(max(0.0, best_sim - second_sim))

    if own_sims:
        known_threshold = float(np.percentile(own_sims, own_percentile))
        known_threshold = float(np.clip(known_threshold, 0.15, 0.99))
        own_sim_mean = float(np.mean(own_sims))
        own_sim_min = float(np.min(own_sims))
    else:
        known_threshold = 0.72
        own_sim_mean = 0.0
        own_sim_min = 0.0

    if margins_correct:
        margin_threshold = float(np.percentile(margins_correct, margin_percentile))
        margin_threshold = float(np.clip(margin_threshold, 0.01, 0.80))
    else:
        margin_threshold = 0.05 if len(class_names) >= 2 else 0.0

    return {
        "known_threshold": round(known_threshold, 4),
        "margin_threshold": round(margin_threshold, 4),
        "samples_used": int(samples_used),
        "correct_samples": int(correct_samples),
        "own_sim_mean": round(own_sim_mean, 4),
        "own_sim_min": round(own_sim_min, 4),
        "num_classes": len(class_names),
        "own_percentile": float(own_percentile),
        "margin_percentile": float(margin_percentile),
    }


def classify_open_set(
    embedding: np.ndarray | Sequence[float],
    prototypes: dict[str, Any],
    thresholds: dict[str, Any] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Classify an embedding as KNOWN, AMBIGUOUS, or UNKNOWN.

    Parameters
    ----------
    embedding:
        1D feature vector from any modality (audio, vision, or tabular).
    prototypes:
        Prototype dict returned by ``build_prototypes`` or plain
        ``{label: vector}`` mapping.
    thresholds:
        Calibrated dict returned by ``calibrate_thresholds``. Uses safe
        defaults if omitted.
    top_k:
        Maximum number of candidate ``(species, similarity)`` pairs returned.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys: ``status``, ``top_species``, ``confidence``,
        ``top_k`` (list of ``(species, similarity)`` tuples), ``similarity``,
        ``margin``, and plain-English ``explanation``.
    """
    proto_map = _unwrap_prototypes(prototypes)
    if not proto_map:
        return {
            "status": "UNKNOWN",
            "top_species": "Unknown",
            "confidence": 0.0,
            "top_k": [],
            "similarity": 0.0,
            "margin": 0.0,
            "explanation": "No reference dataset loaded; cannot classify against known species.",
        }

    vec = _l2_normalize(np.asarray(embedding, dtype=np.float32))
    if float(np.linalg.norm(vec)) < 1e-12:
        return {
            "status": "UNKNOWN",
            "top_species": "Unknown",
            "confidence": 0.0,
            "top_k": [],
            "similarity": 0.0,
            "margin": 0.0,
            "explanation": "Input embedding was empty or all zeros; flagged as UNKNOWN.",
        }

    thresh = thresholds or {}
    known_threshold = float(thresh.get("known_threshold", 0.72))
    margin_threshold = float(thresh.get("margin_threshold", 0.05))
    # Lower band below known_threshold reserved for borderline AMBIGUOUS matches.
    ambiguous_threshold = min(known_threshold - 0.12, known_threshold * 0.82)
    ambiguous_threshold = max(0.15, ambiguous_threshold)

    scored: list[tuple[str, float]] = []
    for species, proto_vec in proto_map.items():
        if proto_vec.shape != vec.shape:
            continue
        sim = float(np.dot(vec, proto_vec))
        scored.append((species, round(sim, 4)))

    if not scored:
        return {
            "status": "UNKNOWN",
            "top_species": "Unknown",
            "confidence": 0.0,
            "top_k": [],
            "similarity": 0.0,
            "margin": 0.0,
            "explanation": (
                "Embedding dimension does not match the saved reference prototypes. "
                "Please rebuild the reference dataset with the same embedder."
            ),
        }

    scored.sort(key=lambda item: item[1], reverse=True)
    top_species, best_sim = scored[0]
    second_sim = scored[1][1] if len(scored) >= 2 else -1.0
    margin = best_sim - second_sim if len(scored) >= 2 else 1.0

    # Map cosine similarity [-1, 1] into a friendly [0, 1] confidence score.
    confidence = round(float(np.clip((best_sim + 1.0) / 2.0, 0.0, 1.0)), 3)

    needs_margin = len(scored) >= 2
    if best_sim >= known_threshold and (not needs_margin or margin >= margin_threshold):
        status = "KNOWN"
        explanation = (
            f"Matched '{top_species}' with cosine similarity {best_sim:.3f} "
            f"(>= known threshold {known_threshold:.3f}) and margin {margin:.3f} "
            f"(>= margin threshold {margin_threshold:.3f})."
        )
    elif best_sim >= known_threshold:
        status = "AMBIGUOUS"
        explanation = (
            f"High similarity ({best_sim:.3f} >= {known_threshold:.3f}) to '{top_species}', "
            f"but the margin over the runner-up '{scored[1][0]}' is small "
            f"({margin:.3f} < margin threshold {margin_threshold:.3f}). Marked AMBIGUOUS."
        )
    elif best_sim >= ambiguous_threshold:
        status = "AMBIGUOUS"
        explanation = (
            f"Closest class '{top_species}' has borderline similarity {best_sim:.3f} "
            f"(below known threshold {known_threshold:.3f}, above ambiguous floor "
            f"{ambiguous_threshold:.3f}; margin={margin:.3f}). Marked AMBIGUOUS."
        )
    else:
        status = "UNKNOWN"
        explanation = (
            f"Unfamiliar observation: best similarity is {best_sim:.3f} to '{top_species}', "
            f"well below known threshold {known_threshold:.3f} and ambiguous floor "
            f"{ambiguous_threshold:.3f} (margin={margin:.3f}). Marked UNKNOWN."
        )

    return {
        "status": status,
        "top_species": top_species if status != "UNKNOWN" else f"Unknown (nearest: {top_species})",
        "confidence": confidence,
        "top_k": scored[:top_k],
        "similarity": round(best_sim, 4),
        "margin": round(margin, 4),
        "explanation": explanation,
    }


def save_state(
    prototypes_data: dict[str, Any],
    thresholds: dict[str, Any],
    prototypes_path: str | Path = PROTOTYPES_PATH,
    thresholds_path: str | Path = THRESHOLDS_PATH,
) -> tuple[Path, Path]:
    """Save prototypes to ``prototypes.npz`` and thresholds to ``thresholds.json``."""
    proto_path = Path(prototypes_path)
    thresh_path = Path(thresholds_path)
    proto_path.parent.mkdir(parents=True, exist_ok=True)
    thresh_path.parent.mkdir(parents=True, exist_ok=True)

    proto_map = _unwrap_prototypes(prototypes_data)
    labels_list = sorted(proto_map.keys())
    if labels_list:
        vectors = np.vstack([proto_map[lbl] for lbl in labels_list]).astype(np.float32)
    else:
        vectors = np.empty((0, 0), dtype=np.float32)

    raw_counts = prototypes_data.get("counts", {})
    counts_arr = np.array([int(raw_counts.get(lbl, 0)) for lbl in labels_list], dtype=np.int32)
    rare_arr = np.array(prototypes_data.get("rare", []), dtype=object)
    warn_arr = np.array(prototypes_data.get("warnings", []), dtype=object)

    np.savez(
        str(proto_path),
        labels=np.array(labels_list, dtype=object),
        vectors=vectors,
        counts=counts_arr,
        rare=rare_arr,
        warnings=warn_arr,
    )

    with thresh_path.open("w", encoding="utf-8") as fh:
        json.dump(thresholds, fh, indent=2)

    return proto_path, thresh_path


def load_state(
    prototypes_path: str | Path = PROTOTYPES_PATH,
    thresholds_path: str | Path = THRESHOLDS_PATH,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Load saved prototypes and thresholds, returning ``None`` if unavailable."""
    proto_path = Path(prototypes_path)
    thresh_path = Path(thresholds_path)
    if not proto_path.exists() or not thresh_path.exists():
        return None

    try:
        with np.load(str(proto_path), allow_pickle=True) as npz:
            labels = [str(x) for x in npz["labels"].tolist()]
            vectors = npz["vectors"]
            counts_arr = npz["counts"].tolist() if "counts" in npz else [0] * len(labels)
            rare = [str(x) for x in npz["rare"].tolist()] if "rare" in npz else []
            warn_list = [str(x) for x in npz["warnings"].tolist()] if "warnings" in npz else []

        proto_map = {
            lbl: _l2_normalize(vectors[i]) for i, lbl in enumerate(labels)
        }
        counts = {lbl: int(counts_arr[i]) for i, lbl in enumerate(labels)}

        with thresh_path.open("r", encoding="utf-8") as fh:
            thresholds = json.load(fh)

        return (
            {
                "prototypes": proto_map,
                "counts": counts,
                "rare": rare,
                "warnings": warn_list,
            },
            thresholds,
        )
    except Exception:
        return None
