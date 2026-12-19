"""CLI script to build and save open-set reference prototypes from any dataset.

Usage:
    python scripts/build_prototypes.py --data path/to/dataset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

# Allow running directly as `python scripts/build_prototypes.py` from repo root.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from audio import embedder  # noqa: E402
from discovery.open_set import (  # noqa: E402
    build_prototypes,
    calibrate_thresholds,
    save_state,
)
from utils.config import PROTOTYPES_PATH, THRESHOLDS_PATH  # noqa: E402
from utils.data_loader import load_dataset  # noqa: E402


def build_reference_from_path(
    data_path: str | Path,
    prototypes_path: str | Path = PROTOTYPES_PATH,
    thresholds_path: str | Path = THRESHOLDS_PATH,
    progress_callback: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Load a dataset, extract embeddings, build prototypes, calibrate, and save.

    This helper is shared by both the CLI and the Streamlit dashboard button
    so both always execute the exact same logic.
    """
    df, report = load_dataset(data_path)
    labelled_df = df[df["label"].notna()].reset_index(drop=True)
    unlabelled_count = int(df["label"].isna().sum())

    if labelled_df.empty:
        raise ValueError("No labelled rows found in dataset; cannot build prototypes.")

    embeddings: list[np.ndarray] = []
    labels: list[str] = []
    skipped_files: list[str] = []

    layout = report.get("layout", "")
    feature_cols: list[str] = report.get("feature_columns", [])

    if layout == "feature_table" and feature_cols:
        # Layout (c): use numeric feature columns directly as embeddings.
        if progress_callback:
            progress_callback(0.4, "Reading numeric feature vectors...")
        feat_matrix = labelled_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
        for row_idx in range(feat_matrix.shape[0]):
            embeddings.append(feat_matrix[row_idx])
            labels.append(str(labelled_df.loc[row_idx, "label"]))
    else:
        # Layouts (a) & (b): extract audio embeddings from each file path.
        audio_df = labelled_df[labelled_df["modality"] == "audio"].reset_index(drop=True)
        if audio_df.empty:
            raise ValueError(
                "No audio files or numeric feature columns found in labelled rows."
            )

        total = len(audio_df)
        for idx, row in audio_df.iterrows():
            file_path = str(row["file_path"])
            label = str(row["label"])
            if progress_callback:
                progress_callback(
                    (idx + 1) / max(total, 1),
                    f"Embedding audio {idx + 1}/{total}: {Path(file_path).name}",
                )
            try:
                emb, _ = embedder.get_embedding(file_path)
                embeddings.append(np.asarray(emb, dtype=np.float32))
                labels.append(label)
            except Exception as exc:
                skipped_files.append(f"{file_path} ({exc})")

    if not embeddings:
        raise ValueError(
            "Failed to extract any embeddings from the dataset. "
            f"Skipped files: {len(skipped_files)}"
        )

    proto_data = build_prototypes(np.vstack(embeddings), labels)
    if not proto_data["prototypes"]:
        raise ValueError(
            "No class had at least 2 samples to build a prototype. "
            f"Rare classes skipped: {proto_data['rare']}"
        )

    thresholds = calibrate_thresholds(np.vstack(embeddings), labels, proto_data)
    proto_file, thresh_file = save_state(
        proto_data,
        thresholds,
        prototypes_path=prototypes_path,
        thresholds_path=thresholds_path,
    )

    return {
        "report": report,
        "num_species": len(proto_data["prototypes"]),
        "species_counts": proto_data["counts"],
        "rare_classes": proto_data["rare"],
        "prototype_warnings": proto_data["warnings"],
        "thresholds": thresholds,
        "unlabelled_count": unlabelled_count,
        "skipped_files": skipped_files,
        "using_fallback": embedder.USING_FALLBACK,
        "fallback_reason": embedder.FALLBACK_REASON,
        "prototypes_path": str(proto_file),
        "thresholds_path": str(thresh_file),
    }


def main() -> None:
    """Parse CLI arguments and run prototype building."""
    parser = argparse.ArgumentParser(
        description="Build open-set reference prototypes from any WildSense AI dataset."
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to dataset folder or CSV/XLSX file.",
    )
    args = parser.parse_args()

    try:
        summary = build_reference_from_path(args.data)
    except Exception as exc:
        print(f"ERROR: Could not build reference prototypes: {exc}", file=sys.stderr)
        sys.exit(1)

    report = summary["report"]
    print("\n=== WildSense AI — Data Quality Report ===")
    print(f"Layout detected    : {report['layout']}")
    print(f"Total rows         : {report['rows']}")
    print(f"Labelled rows      : {report['labelled_rows']}")
    print(f"Missing labels     : {report['missing_labels']}")
    print(f"Duplicates removed : {report['duplicates_removed']}")
    print(f"Imbalance ratio    : {report['imbalance_ratio']}")
    print(f"Species built      : {summary['num_species']}")
    if summary["rare_classes"]:
        print(f"Rare classes (<2)  : {summary['rare_classes']}")
    if summary["skipped_files"]:
        print(f"Skipped files      : {len(summary['skipped_files'])}")
    print(f"Class counts       : {summary['species_counts']}")
    print(f"Thresholds         : {summary['thresholds']}")
    if summary["using_fallback"]:
        print(f"WARNING            : {summary['fallback_reason']}")
    print(f"Saved prototypes   : {summary['prototypes_path']}")
    print(f"Saved thresholds   : {summary['thresholds_path']}\n")


if __name__ == "__main__":
    main()
