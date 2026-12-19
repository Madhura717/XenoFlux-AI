"""Interactive Streamlit dashboard for WildSense AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

from audio import embedder
from audio.audio_analysis import analyze_audio
from discovery.open_set import load_state
from discovery.unknown_detection import cluster_unknowns
from fusion.fusion import fuse
from scripts.build_prototypes import build_reference_from_path
from utils.config import (
    EMBEDDING_DIM,
    MOCK_SEED,
    PROJECT_NAME,
    PROJECT_SUBTITLE,
    STATUS_COLORS,
)
from utils.preprocessing import (
    compute_mel_spectrogram,
    load_image_from_bytes,
    load_metadata_csv,
    save_bytes_to_temp_file,
)
from utils.schemas import AudioResult, FusedResult, ImageResult
from vision.image_analysis import analyze_image


def _status_badge_html(status: str) -> str:
    """Return an HTML pill badge coloured by observation status."""
    color = STATUS_COLORS.get(status, "#6B7280")
    return (
        f'<span style="background-color:{color};color:white;padding:4px 12px;'
        f'border-radius:999px;font-weight:700;font-size:0.85rem;'
        f'letter-spacing:0.04em;display:inline-block;">{status}</span>'
    )


def _render_result_card(
    title: str,
    result: AudioResult | ImageResult | FusedResult,
) -> None:
    """Display a clean card with status badge, confidence bar, and explanation."""
    with st.container(border=True):
        st.markdown(f"#### {title}")
        col_badge, col_species = st.columns([1, 3])
        with col_badge:
            st.markdown(_status_badge_html(result.status), unsafe_allow_html=True)
        with col_species:
            st.markdown(f"**{result.top_species}**  \n`{result.observation_id}`")

        st.progress(
            float(np.clip(result.confidence, 0.0, 1.0)),
            text=f"Confidence: {result.confidence:.1%}",
        )
        st.caption(result.explanation)

        if result.top_k:
            with st.expander("Top-k candidates"):
                df_k = pd.DataFrame(result.top_k)
                if "score" in df_k.columns:
                    df_k["score"] = df_k["score"].map(lambda v: f"{float(v):.3f}")
                st.dataframe(df_k, use_container_width=True, hide_index=True)


def _build_demo_observations(n_items: int = 18) -> list[dict[str, Any]]:
    """Generate deterministic placeholder observations for empty-state dashboard demos."""
    rng = np.random.default_rng(MOCK_SEED)
    habitats = ["Habitat A", "Habitat B", "Habitat C", "Habitat D"]
    statuses = ["KNOWN", "AMBIGUOUS", "UNKNOWN", "NOISE"]
    status_probs = [0.35, 0.25, 0.28, 0.12]
    records: list[dict[str, Any]] = []

    # Create 3 gentle synthetic embedding clusters so the 2D scatter looks meaningful.
    centers = rng.normal(0.0, 1.8, size=(3, EMBEDDING_DIM))

    for idx in range(n_items):
        cluster_hint = idx % 3
        status = str(rng.choice(statuses, p=status_probs))
        confidence = round(float(rng.uniform(0.25, 0.94)), 3)
        plausibility = round(float(rng.uniform(0.35, 0.96)), 3)
        base_priority = {"UNKNOWN": 0.85, "AMBIGUOUS": 0.60, "KNOWN": 0.20, "NOISE": 0.05}[status]
        priority = round(float(np.clip(base_priority + (1.0 - confidence) * 0.12, 0.0, 1.0)), 3)
        label = (
            f"Demo Class {cluster_hint + 1}"
            if status in ("KNOWN", "AMBIGUOUS")
            else ("Unknown Observation" if status == "UNKNOWN" else "Environmental Noise")
        )
        vec = centers[cluster_hint] + rng.normal(0.0, 0.45, size=EMBEDDING_DIM)
        norm = float(np.linalg.norm(vec)) or 1.0
        emb = [round(float(x / norm), 5) for x in vec]

        records.append(
            {
                "observation_id": f"DEMO-{idx:03d}",
                "species": label,
                "status": status,
                "confidence": confidence,
                "ecological_plausibility": plausibility,
                "investigation_priority": priority,
                "habitat": str(rng.choice(habitats)),
                "elevation_m": int(rng.integers(1100, 2350)),
                "site": f"SITE-{cluster_hint + 1:02d}",
                "explanation": "Demo placeholder observation shown until a dataset is loaded.",
                "embedding": emb,
            }
        )
    return records


def _safe_cleanup(path: Path | None) -> None:
    """Remove a temporary file without crashing the UI."""
    if path is not None and path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def render_dashboard() -> None:
    """Render the complete sidebar and 5-tab WildSense AI dashboard."""
    st.title(f"🌿 {PROJECT_NAME}")
    st.caption(PROJECT_SUBTITLE)
    st.info(
        "Audio analysis is **live & dataset-agnostic** (embedding → noise filter → "
        "open-set prototype matching). Vision and ecological plausibility currently "
        "use mock scaffolds."
    )
    if embedder.USING_FALLBACK:
        st.warning(
            f"⚠️ **Fallback audio embedder active:** {embedder.FALLBACK_REASON}"
        )

    # ---- Sidebar Uploads & Reference Dataset ----
    with st.sidebar:
        st.header("Reference dataset")
        ref_path_input = st.text_input(
            "Dataset folder or CSV/XLSX path",
            value="",
            placeholder="e.g. data/raw/my_dataset",
            help="Supports folder-per-species, file+label CSV/XLSX, or numeric feature CSV.",
        )
        if st.button("Build / rebuild reference", use_container_width=True):
            if not ref_path_input.strip():
                st.error("Please enter a valid dataset folder or CSV/XLSX path.")
            else:
                progress_bar = st.progress(0.0, text="Loading dataset...")
                try:
                    def _on_progress(frac: float, msg: str) -> None:
                        progress_bar.progress(float(np.clip(frac, 0.0, 1.0)), text=msg)

                    summary = build_reference_from_path(
                        ref_path_input.strip(),
                        progress_callback=_on_progress,
                    )
                    progress_bar.progress(1.0, text="Reference built!")
                    st.session_state["reference_summary"] = summary
                    st.success(
                        f"Built reference for {summary['num_species']} class(es)!"
                    )
                except Exception as exc:
                    progress_bar.empty()
                    st.error(f"Could not build reference dataset: {exc}")

        if "reference_summary" in st.session_state:
            ref_sum = st.session_state["reference_summary"]
            rep = ref_sum["report"]
            with st.expander("Data-quality report", expanded=True):
                st.write(f"**Layout:** `{rep.get('layout', 'unknown')}`")
                st.write(f"**Rows:** {rep.get('rows', 0)} (labelled: {rep.get('labelled_rows', 0)})")
                st.write(f"**Missing labels:** {rep.get('missing_labels', 0)}")
                st.write(f"**Duplicates removed:** {rep.get('duplicates_removed', 0)}")
                st.write(f"**Imbalance ratio:** {rep.get('imbalance_ratio')}")
                st.write(f"**Species built:** {ref_sum.get('num_species', 0)}")
                if ref_sum.get("rare_classes"):
                    st.warning(f"Rare (<2 samples): {', '.join(ref_sum['rare_classes'])}")
                if ref_sum.get("thresholds"):
                    t = ref_sum["thresholds"]
                    st.caption(
                        f"Thresholds — known: {t.get('known_threshold')}, "
                        f"margin: {t.get('margin_threshold')} "
                        f"(n={t.get('samples_used')})"
                    )
        else:
            existing_state = load_state()
            if existing_state is not None:
                proto_data, thresh = existing_state
                st.caption(
                    f"Loaded saved reference: {len(proto_data['prototypes'])} class(es), "
                    f"known ≥ {thresh.get('known_threshold')}."
                )
            else:
                st.caption("No reference dataset loaded yet.")

        st.divider()
        st.header("Upload Observation")
        audio_file = st.file_uploader(
            "Audio Recording",
            type=["wav", "mp3", "flac", "ogg", "m4a"],
            help="Upload a field audio clip to inspect its spectrogram and run analysis.",
        )
        image_file = st.file_uploader(
            "Camera-Trap Image",
            type=["jpg", "jpeg", "png", "webp"],
            help="Upload a camera-trap frame for mock visual species detection.",
        )
        csv_file = st.file_uploader(
            "Ecological Metadata CSV",
            type=["csv"],
            help="Optional CSV with columns like habitat, elevation_m, latitude, longitude.",
        )
        st.divider()
        st.markdown("**Status Legend**")
        for status_name in ("KNOWN", "AMBIGUOUS", "UNKNOWN", "NOISE"):
            st.markdown(_status_badge_html(status_name), unsafe_allow_html=True)

    # ---- Parse Metadata CSV (if uploaded) ----
    metadata_df: pd.DataFrame | None = None
    first_metadata: dict[str, Any] = {}
    if csv_file is not None:
        try:
            metadata_df = load_metadata_csv(csv_file.getvalue())
            first_metadata = {
                str(k): v for k, v in metadata_df.iloc[0].to_dict().items() if pd.notna(v)
            }
        except Exception as exc:
            st.sidebar.error(f"Could not read CSV file: {exc}")

    # ---- Analyze Uploaded Audio ----
    audio_result: AudioResult | None = None
    spec_data: dict[str, Any] | None = None
    audio_bytes: bytes | None = None
    if audio_file is not None:
        tmp_audio: Path | None = None
        try:
            audio_bytes = audio_file.getvalue()
            tmp_audio = save_bytes_to_temp_file(audio_bytes, audio_file.name)
            audio_result = analyze_audio(tmp_audio)
            spec_data = compute_mel_spectrogram(tmp_audio)
        except Exception as exc:
            st.error(
                f"Could not process audio file '{audio_file.name}'. "
                f"Please try a standard WAV/MP3/FLAC file. Details: {exc}"
            )
        finally:
            _safe_cleanup(tmp_audio)

    # ---- Analyze Uploaded Image ----
    image_result: ImageResult | None = None
    pil_image = None
    image_info: dict[str, Any] | None = None
    if image_file is not None:
        try:
            pil_image, image_info = load_image_from_bytes(image_file.getvalue())
            image_result = analyze_image(image_file.name)
        except Exception as exc:
            st.error(
                f"Could not open image file '{image_file.name}'. "
                f"Please verify it is a valid JPG/PNG/WEBP image. Details: {exc}"
            )

    # ---- Run Multimodal Fusion ----
    fused_result: FusedResult | None = None
    if audio_result is not None or image_result is not None:
        try:
            fused_result = fuse(audio_result, image_result, first_metadata or None)
        except Exception as exc:
            st.error(f"Fusion failed: {exc}")

    # Demo observations keep Clusters & Ecology tabs populated even with no uploads.
    demo_records = _build_demo_observations(n_items=18)
    if fused_result is not None:
        demo_records.insert(
            0,
            {
                "observation_id": fused_result.observation_id,
                "species": fused_result.top_species,
                "status": fused_result.status,
                "confidence": fused_result.confidence,
                "ecological_plausibility": fused_result.ecological_plausibility,
                "investigation_priority": fused_result.investigation_priority,
                "habitat": str(first_metadata.get("habitat", "Uploaded Site")),
                "elevation_m": first_metadata.get("elevation_m", 1800),
                "site": str(first_metadata.get("site", "UPLOAD")),
                "explanation": fused_result.explanation,
                "embedding": fused_result.embedding,
            },
        )

    # ---- 5 Dashboard Tabs ----
    tab_results, tab_audio, tab_camera, tab_clusters, tab_ecology = st.tabs(
        [
            "Species Results",
            "Audio & Spectrogram",
            "Camera Trap",
            "Unknown Clusters",
            "Ecology & Priorities",
        ]
    )

    with tab_results:
        _render_species_results_tab(audio_result, image_result, fused_result)

    with tab_audio:
        _render_audio_tab(audio_file, audio_bytes, audio_result, spec_data)

    with tab_camera:
        _render_camera_tab(image_file, pil_image, image_info, image_result)

    with tab_clusters:
        _render_clusters_tab(demo_records)

    with tab_ecology:
        _render_ecology_tab(demo_records, metadata_df)


def _render_species_results_tab(
    audio_result: AudioResult | None,
    image_result: ImageResult | None,
    fused_result: FusedResult | None,
) -> None:
    """Tab 1: Combined multimodal summary and per-modality breakdown."""
    st.subheader("Multimodal Species Recognition")

    if fused_result is None:
        st.warning(
            "Upload an **audio clip** and/or a **camera-trap image** in the sidebar "
            "to inspect live fused results. In the meantime, check **Unknown Clusters** "
            "and **Ecology & Priorities** to explore the demo dataset."
        )
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Final Status", fused_result.status)
    m2.metric("Ecological Plausibility", f"{fused_result.ecological_plausibility:.0%}")
    m3.metric("Investigation Priority", f"{fused_result.investigation_priority:.0%}")

    _render_result_card("Fused Multimodal Decision", fused_result)

    # Show top-k similarity bar chart (prefers live audio top-k when available).
    chart_source = (
        audio_result
        if (audio_result is not None and audio_result.top_k)
        else fused_result
    )
    if chart_source.top_k:
        bar_df = pd.DataFrame(chart_source.top_k)
        if {"species", "score"}.issubset(bar_df.columns):
            bar_df["score"] = bar_df["score"].astype(float)
            bar_df = bar_df.sort_values("score", ascending=True)
            chart_title = (
                "Top-k Reference Similarity (Audio)"
                if chart_source is audio_result
                else "Top-k Candidate Scores"
            )
            fig_bar = px.bar(
                bar_df,
                x="score",
                y="species",
                orientation="h",
                title=chart_title,
                labels={"score": "Similarity / Score", "species": "Class"},
                range_x=[min(0.0, float(bar_df["score"].min())), max(1.0, float(bar_df["score"].max()))],
                height=max(240, 48 * len(bar_df) + 90),
            )
            fig_bar.update_traces(marker_color=STATUS_COLORS.get(chart_source.status, "#2563EB"))
            st.plotly_chart(fig_bar, use_container_width=True)

    col_a, col_i = st.columns(2)
    with col_a:
        if audio_result is not None:
            _render_result_card("Audio Modality", audio_result)
        else:
            st.info("No audio file uploaded — fusion ran without audio.")
    with col_i:
        if image_result is not None:
            _render_result_card("Vision Modality", image_result)
        else:
            st.info("No camera-trap image uploaded — fusion ran without vision.")


def _render_audio_tab(
    audio_file: Any,
    audio_bytes: bytes | None,
    audio_result: AudioResult | None,
    spec_data: dict[str, Any] | None,
) -> None:
    """Tab 2: Audio playback, real Mel spectrogram (librosa + Plotly), and mock result."""
    st.subheader("Audio & Mel Spectrogram")

    if audio_file is None or audio_bytes is None:
        st.info("Upload a `.wav`, `.mp3`, `.flac`, `.ogg`, or `.m4a` file in the sidebar.")
        return

    st.audio(audio_bytes)

    if spec_data is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Sample Rate", f"{spec_data['sample_rate']} Hz")
        c2.metric("Duration Shown", f"{spec_data['duration_sec']} s")
        c3.metric("Mean RMS Energy", f"{spec_data['rms_mean']:.4f}")

        fig = go.Figure(
            data=go.Heatmap(
                z=spec_data["spec_db"],
                x=spec_data["times"],
                y=spec_data["freqs"],
                colorscale="Viridis",
                colorbar={"title": "dB"},
            )
        )
        fig.update_layout(
            title=f"Mel Spectrogram — {audio_file.name}",
            xaxis_title="Time (seconds)",
            yaxis_title="Frequency (Hz)",
            height=420,
            margin={"l": 50, "r": 20, "t": 50, "b": 40},
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Spectrogram could not be computed for this file.")

    if audio_result is not None:
        _render_result_card("Audio Analysis Output", audio_result)


def _render_camera_tab(
    image_file: Any,
    pil_image: Any,
    image_info: dict[str, Any] | None,
    image_result: ImageResult | None,
) -> None:
    """Tab 3: Camera-trap image viewer and mock vision classification."""
    st.subheader("Camera-Trap Inspection")

    if image_file is None or pil_image is None:
        st.info("Upload a `.jpg`, `.jpeg`, `.png`, or `.webp` camera-trap image in the sidebar.")
        return

    col_img, col_res = st.columns([3, 2])
    with col_img:
        st.image(pil_image, caption=image_file.name, use_container_width=True)
        if image_info:
            st.caption(
                f"Resolution: {image_info['width']} × {image_info['height']} px | "
                f"Format: {image_info['format']} | Mode: {image_info['mode']}"
            )
    with col_res:
        if image_result is not None:
            _render_result_card("Vision Analysis Output", image_result)


def _render_clusters_tab(records: list[dict[str, Any]]) -> None:
    """Tab 4: 2D scatter plot of unfamiliar/demo observations using Plotly."""
    st.subheader("Unknown Observation Clusters (2D Projection)")
    st.caption(
        "Mock PCA projection of observation embeddings grouped by `cluster_unknowns()`. "
        "TODO (Phase 2): Replace with **UMAP + HDBSCAN**."
    )

    show_only_open = st.checkbox(
        "Show only UNKNOWN & AMBIGUOUS observations",
        value=True,
    )
    filtered = [
        r for r in records if (not show_only_open or r["status"] in ("UNKNOWN", "AMBIGUOUS"))
    ]

    if len(filtered) < 2:
        st.warning(
            "Need at least 2 observations to draw a 2D cluster scatter plot. "
            "Uncheck the filter above to include all observations."
        )
        return

    embeddings = [r["embedding"] for r in filtered if r.get("embedding")]
    valid_records = [r for r in filtered if r.get("embedding")]
    if len(embeddings) < 2:
        st.warning("Not enough embeddings available for clustering.")
        return

    labels = cluster_unknowns(embeddings)
    pca = PCA(n_components=2, random_state=MOCK_SEED)
    coords = pca.fit_transform(np.asarray(embeddings, dtype=float))

    plot_df = pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "cluster": [f"Cluster {lbl}" if lbl >= 0 else "Outlier (-1)" for lbl in labels],
            "observation_id": [r["observation_id"] for r in valid_records],
            "species": [r["species"] for r in valid_records],
            "status": [r["status"] for r in valid_records],
            "confidence": [r["confidence"] for r in valid_records],
            "priority": [r["investigation_priority"] for r in valid_records],
            "habitat": [r["habitat"] for r in valid_records],
        }
    )

    fig = px.scatter(
        plot_df,
        x="x",
        y="y",
        color="cluster",
        symbol="status",
        hover_data=["observation_id", "species", "confidence", "priority", "habitat"],
        title="Candidate Clusters of Unfamiliar Observations (PCA 2D)",
        height=480,
    )
    fig.update_traces(marker={"size": 12, "line": {"width": 1, "color": "white"}})
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Clustered Records**")
    st.dataframe(
        plot_df[["observation_id", "cluster", "status", "species", "priority", "habitat"]]
        .sort_values("priority", ascending=False),
        use_container_width=True,
        hide_index=True,
    )


def _render_ecology_tab(
    records: list[dict[str, Any]],
    metadata_df: pd.DataFrame | None,
) -> None:
    """Tab 5: Observations sorted by investigation priority plus uploaded CSV."""
    st.subheader("Ecology & Investigation Priorities")

    df = pd.DataFrame(records).drop(columns=["embedding"], errors="ignore")
    df = df.sort_values("investigation_priority", ascending=False).reset_index(drop=True)

    # Quick summary KPIs.
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total", len(df))
    k2.metric("KNOWN", int((df["status"] == "KNOWN").sum()))
    k3.metric("AMBIGUOUS", int((df["status"] == "AMBIGUOUS").sum()))
    k4.metric("UNKNOWN", int((df["status"] == "UNKNOWN").sum()))
    k5.metric("NOISE", int((df["status"] == "NOISE").sum()))

    st.markdown("**Priority Queue (Highest First)**")
    st.dataframe(
        df[
            [
                "observation_id",
                "status",
                "species",
                "investigation_priority",
                "confidence",
                "ecological_plausibility",
                "habitat",
                "elevation_m",
                "explanation",
            ]
        ],
        use_container_width=True,
        hide_index=True,
        column_config={
            "investigation_priority": st.column_config.ProgressColumn(
                "Priority",
                min_value=0.0,
                max_value=1.0,
                format="%.2f",
            ),
            "confidence": st.column_config.ProgressColumn(
                "Confidence",
                min_value=0.0,
                max_value=1.0,
                format="%.2f",
            ),
            "ecological_plausibility": st.column_config.ProgressColumn(
                "Plausibility",
                min_value=0.0,
                max_value=1.0,
                format="%.2f",
            ),
        },
    )

    if metadata_df is not None:
        st.markdown("**Uploaded Metadata CSV Preview**")
        st.dataframe(metadata_df, use_container_width=True, hide_index=True)
    else:
        st.caption(
            "Tip: Upload a metadata CSV (see `data/sample/sample_metadata.csv`) to "
            "attach site, habitat, and elevation context to your uploaded observation."
        )
