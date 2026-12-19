# WildSense AI

**Multimodal Biodiversity Discovery Platform**  
*Ooty Hacks 2026 — Mission 02: "Beyond the Canopy"*

WildSense AI analyzes field audio recordings, camera-trap images, and ecological metadata to:
- Recognize known wildlife species across audio and vision modalities
- Separate environmental noise (wind, rain, streams) from biological signals
- Perform **open-set recognition** (`KNOWN`, `AMBIGUOUS`, `UNKNOWN`, `NOISE`) instead of forcing unfamiliar observations into a known species label
- Cluster unfamiliar observations for candidate discovery
- Surface explanations, confidence, ecological plausibility, and investigation priority in an interactive Streamlit dashboard

> **Note (Day-1 Scaffold):** All ML inference functions currently return deterministic mock results (fixed seed) so the full app works end-to-end immediately. Uploading an audio file renders a **real Mel spectrogram** using `librosa` + `plotly`.

---

## Project Structure

```text
app/
  main.py                 # Streamlit entry point
  dashboard.py            # Sidebar uploads + 5 interactive tabs
audio/
  audio_analysis.py       # analyze_audio(path) -> AudioResult  (TODO: BirdNET / PANNs)
vision/
  image_analysis.py       # analyze_image(path) -> ImageResult  (TODO: BioCLIP)
discovery/
  unknown_detection.py    # classify_open_set(), cluster_unknowns() (TODO: UMAP + HDBSCAN)
fusion/
  fusion.py               # fuse(audio, image, metadata) -> FusedResult (TODO: GBIF)
utils/
  config.py               # Constants, thresholds, status colors, .env loader
  schemas.py              # AudioResult, ImageResult, FusedResult dataclasses
  preprocessing.py        # Spectrogram, image, and CSV helpers
data/
  sample/
    sample_metadata.csv   # Sample ecological metadata CSV
tests/
  test_pipeline.py        # Smoke test for mock pipeline (including None modalities)
requirements.txt          # Day-1 lightweight dependencies
requirements-ml.txt       # Heavy ML dependencies for Phase 2
.env.example              # API key template
```

---

## Quick Start (Windows PowerShell)

1. **Create a virtual environment**
   ```powershell
   python -m venv .venv
   ```

2. **Activate the virtual environment**
   ```powershell
   .venv\Scripts\activate
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.)*

3. **Install Day-1 dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Create your `.env` file (optional for Day 1)**
   ```powershell
   copy .env.example .env
   ```
   Fill in `HF_TOKEN` and `GEMINI_API_KEY` later when connecting real models/APIs.

5. **Run the smoke test**
   ```powershell
   pytest
   ```

6. **Launch the Streamlit dashboard**
   ```powershell
   streamlit run app/main.py
   ```

---

## Phase 2: Plugging in Real Models

Install heavy ML libraries when ready:

```powershell
pip install -r requirements-ml.txt
```

Each mock function is marked with a `TODO (Phase 2)` docstring note:
- `audio/audio_analysis.py`: **BirdNET** / **PANNs**
- `vision/image_analysis.py`: **BioCLIP** (`open_clip_torch`)
- `discovery/unknown_detection.py`: **UMAP + HDBSCAN**
- `fusion/fusion.py`: **GBIF** occurrence/plausibility API
