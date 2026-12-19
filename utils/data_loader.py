"""Dataset-agnostic loader and cleaner for WildSense AI.

Auto-detects three common hackathon dataset layouts from any root path:
  (a) Folder-per-species (each subfolder name is treated as the label)
  (b) CSV / XLSX containing a file-name column and a label column
  (c) CSV / XLSX containing pre-extracted numeric feature columns + a label column

Returns a standardized DataFrame with columns:
    ``[file_path, label, modality, ...extra metadata or feature columns]``
Rows missing a label are kept with ``label = None`` so they can be routed
to the unlabelled clustering set.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

AUDIO_EXTENSIONS: set[str] = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma"}
IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
TABLE_EXTENSIONS: set[str] = {".csv", ".xlsx", ".xls"}

# Fuzzy keywords used to guess file-path and label columns in unknown tables.
FILE_COL_KEYWORDS: tuple[str, ...] = (
    "file_path",
    "filepath",
    "filename",
    "file_name",
    "audio_path",
    "image_path",
    "path",
    "file",
    "clip",
    "audio",
    "recording",
    "sound_file",
    "image",
    "img",
    "photo",
    "wav",
    "fname",
)

LABEL_COL_KEYWORDS: tuple[str, ...] = (
    "scientific_name",
    "common_name",
    "species",
    "label",
    "class",
    "taxon",
    "category",
    "target",
    "ground_truth",
    "genus",
    "family",
    "name",
    "tag",
    "type",
)

MISSING_TOKENS: set[str] = {"", "nan", "none", "null", "n/a", "na", "-"}


def _clean_single_label(raw: Any) -> str | None:
    """Normalize whitespace in a label and map empty tokens to ``None``."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    text = str(raw).strip()
    if text.lower() in MISSING_TOKENS:
        return None
    # Collapse repeated whitespace/underscores/hyphens into single spaces.
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def _unify_label_casing(labels: pd.Series) -> pd.Series:
    """Unify case/spelling variants (e.g. 'bird_a', 'Bird A') to one canonical label."""
    valid = [str(v) for v in labels.dropna().tolist()]
    if not valid:
        return labels

    # Group by lowercase key and pick the most frequent original spelling (or Title Case).
    by_lower: dict[str, Counter[str]] = {}
    for item in valid:
        key = item.lower()
        by_lower.setdefault(key, Counter())[item] += 1

    canonical: dict[str, str] = {}
    for key, counter in by_lower.items():
        # Prefer the most frequent variant; if tied, use the clean title-cased form.
        top_text, top_count = counter.most_common(1)[0]
        if len(counter) > 1 and top_text.islower():
            canonical[key] = top_text.title()
        else:
            canonical[key] = top_text

    return labels.map(lambda v: canonical[str(v).lower()] if pd.notna(v) else None)


def _guess_column(columns: list[str], keywords: tuple[str, ...]) -> str | None:
    """Pick the best-matching column name using exact then substring keyword checks."""
    lowered = {col: col.strip().lower().replace(" ", "_") for col in columns}

    # 1. Exact match first.
    for kw in keywords:
        for col, low in lowered.items():
            if low == kw:
                return col

    # 2. Substring match next (longer keywords take priority).
    for kw in keywords:
        for col, low in lowered.items():
            if kw in low:
                return col

    return None


def _read_table(path: Path) -> pd.DataFrame:
    """Load a CSV or Excel file safely with pandas."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported table format: {path.suffix}")


def _infer_modality_from_path(file_path: str) -> str:
    """Infer modality ('audio', 'image', or 'unknown') from file extension."""
    ext = Path(file_path).suffix.lower()
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    return "unknown"


def _resolve_file_path(raw_value: Any, base_dir: Path) -> str:
    """Resolve a filename or relative path against the dataset root folder."""
    text = str(raw_value).strip()
    if not text:
        return ""
    candidate = Path(text)
    if candidate.is_absolute() and candidate.exists():
        return str(candidate)
    direct = base_dir / candidate
    if direct.exists():
        return str(direct.resolve())
    # Fallback: search by basename inside the dataset folder (handles nested subfolders).
    matches = list(base_dir.rglob(candidate.name))
    if matches:
        return str(matches[0].resolve())
    return str(direct)


def _build_quality_report(
    df: pd.DataFrame,
    layout: str,
    duplicates_removed: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize dataset quality metrics for CLI and dashboard display."""
    total_rows = int(len(df))
    missing_labels = int(df["label"].isna().sum()) if "label" in df.columns else total_rows
    labelled_rows = total_rows - missing_labels

    class_counts: dict[str, int] = {}
    if labelled_rows > 0:
        vc = df["label"].dropna().value_counts()
        class_counts = {str(k): int(v) for k, v in vc.items()}

    if len(class_counts) >= 2:
        counts_list = list(class_counts.values())
        imbalance_ratio: float | None = round(max(counts_list) / max(min(counts_list), 1), 2)
    else:
        imbalance_ratio = None

    report: dict[str, Any] = {
        "layout": layout,
        "rows": total_rows,
        "labelled_rows": labelled_rows,
        "missing_labels": missing_labels,
        "duplicates_removed": int(duplicates_removed),
        "num_classes": len(class_counts),
        "class_counts": class_counts,
        "imbalance_ratio": imbalance_ratio,
        "warnings": [],
    }
    if missing_labels > 0:
        report["warnings"].append(
            f"{missing_labels} row(s) have missing labels and will be kept in the unlabelled set."
        )
    if imbalance_ratio is not None and imbalance_ratio >= 5.0:
        report["warnings"].append(
            f"Class imbalance detected (max/min ratio = {imbalance_ratio}x)."
        )
    if extra:
        report.update(extra)
    return report


def _clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Strip whitespace, unify label spelling/casing, and remove exact duplicates."""
    df = df.copy()

    # Strip whitespace in all string/object columns.
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)

    # Normalize label column.
    if "label" in df.columns:
        df["label"] = df["label"].map(_clean_single_label)
        df["label"] = _unify_label_casing(df["label"])

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before - len(df)
    return df, duplicates_removed


def _load_from_table(table_path: Path, base_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load either layout (b) file+label table or layout (c) numeric features table."""
    raw_df = _read_table(table_path)
    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    cols = list(raw_df.columns)

    file_col = _guess_column(cols, FILE_COL_KEYWORDS)
    label_col = _guess_column([c for c in cols if c != file_col], LABEL_COL_KEYWORDS)

    # Check if guessed file_col truly looks like file paths/names.
    if file_col is not None:
        sample_vals = raw_df[file_col].dropna().astype(str).head(10).tolist()
        looks_like_files = any(
            Path(v).suffix.lower() in (AUDIO_EXTENSIONS | IMAGE_EXTENSIONS)
            for v in sample_vals
        )
        if not looks_like_files:
            # Could be a numeric feature or non-file metadata column.
            if pd.api.types.is_numeric_dtype(raw_df[file_col]):
                file_col = None

    if file_col is not None:
        # Layout (b): Table pointing to audio/image files.
        out = pd.DataFrame()
        out["file_path"] = raw_df[file_col].map(lambda v: _resolve_file_path(v, base_dir))
        out["label"] = raw_df[label_col] if label_col is not None else None
        out["modality"] = out["file_path"].map(_infer_modality_from_path)

        # Preserve all remaining columns as extra metadata.
        for col in cols:
            if col not in (file_col, label_col) and col not in out.columns:
                out[col] = raw_df[col]

        out, dupes = _clean_dataframe(out)
        report = _build_quality_report(
            out,
            layout="table_with_files",
            duplicates_removed=dupes,
            extra={
                "source_table": str(table_path),
                "file_column": file_col,
                "label_column": label_col,
                "feature_columns": [],
            },
        )
        return out, report

    # Layout (c): Pre-extracted numeric feature CSV/XLSX (+ optional label column).
    feature_cols = [
        c for c in cols if c != label_col and pd.api.types.is_numeric_dtype(raw_df[c])
    ]
    if not feature_cols:
        raise ValueError(
            f"Could not detect media file paths or numeric feature columns in '{table_path.name}'."
        )

    out = pd.DataFrame()
    out["file_path"] = ""
    out["label"] = raw_df[label_col] if label_col is not None else None
    out["modality"] = "features"

    for col in cols:
        if col != label_col and col not in out.columns:
            out[col] = raw_df[col]

    out, dupes = _clean_dataframe(out)
    report = _build_quality_report(
        out,
        layout="feature_table",
        duplicates_removed=dupes,
        extra={
            "source_table": str(table_path),
            "file_column": None,
            "label_column": label_col,
            "feature_columns": feature_cols,
        },
    )
    return out, report


def _load_from_species_folders(root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load layout (a): each subfolder name represents a species/class label."""
    rows: list[dict[str, Any]] = []
    for subdir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        label = subdir.name
        # Support nested folders inside each class folder as well.
        for media_file in sorted(subdir.rglob("*")):
            if not media_file.is_file():
                continue
            ext = media_file.suffix.lower()
            if ext in AUDIO_EXTENSIONS:
                modality = "audio"
            elif ext in IMAGE_EXTENSIONS:
                modality = "image"
            else:
                continue
            rows.append(
                {
                    "file_path": str(media_file.resolve()),
                    "label": label,
                    "modality": modality,
                }
            )

    if not rows:
        raise ValueError(f"No audio or image files found inside subfolders of '{root}'.")

    out = pd.DataFrame(rows)
    out, dupes = _clean_dataframe(out)
    report = _build_quality_report(
        out,
        layout="folder_per_species",
        duplicates_removed=dupes,
        extra={
            "source_table": None,
            "file_column": None,
            "label_column": "folder_name",
            "feature_columns": [],
        },
    )
    return out, report


def load_dataset(root_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Auto-detect dataset layout and return ``(dataframe, quality_report)``.

    Parameters
    ----------
    root_path:
        Path to either a dataset directory or a single CSV/XLSX metadata/feature file.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        Standardized DataFrame with columns ``[file_path, label, modality, ...]``
        and a data-quality report dictionary.
    """
    path = Path(root_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: '{path}'")

    try:
        # Case 1: User pointed directly to a CSV/XLSX file.
        if path.is_file():
            if path.suffix.lower() not in TABLE_EXTENSIONS:
                raise ValueError(
                    f"Unsupported file type '{path.suffix}'. Pass a folder or a CSV/XLSX file."
                )
            return _load_from_table(path, path.parent)

        # Case 2: Folder-per-species layout (2+ subfolders containing media, or 1+ with media).
        subdirs = [p for p in path.iterdir() if p.is_dir() and not p.name.startswith(".")]
        subfolders_have_media = any(
            any(
                f.is_file() and f.suffix.lower() in (AUDIO_EXTENSIONS | IMAGE_EXTENSIONS)
                for f in sub.rglob("*")
            )
            for sub in subdirs
        )

        # Prefer an explicit metadata CSV/XLSX at the root if present and valid;
        # otherwise use folder-per-species when subfolders contain media files.
        tables = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in TABLE_EXTENSIONS
        )

        if subdirs and subfolders_have_media and not tables:
            return _load_from_species_folders(path)

        if tables:
            try:
                return _load_from_table(tables[0], path)
            except Exception:
                if subdirs and subfolders_have_media:
                    return _load_from_species_folders(path)
                raise

        if subdirs and subfolders_have_media:
            return _load_from_species_folders(path)

        raise ValueError(
            f"Could not detect a supported dataset layout inside '{path}'. "
            "Expected species subfolders with audio/image files, or a CSV/XLSX file."
        )
    except Exception:
        raise
