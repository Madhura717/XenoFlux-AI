"""Central configuration and constants for WildSense AI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

from dotenv import load_dotenv

# Load API keys and optional overrides from .env (if present).
load_dotenv()

PROJECT_NAME: Final[str] = "WildSense AI"
PROJECT_SUBTITLE: Final[str] = (
    "Multimodal Biodiversity Discovery — Ooty Hacks 2026 (Mission 02: Beyond the Canopy)"
)

# Paths relative to the repository root.
ROOT_DIR: Final[Path] = Path(__file__).resolve().parent.parent
DATA_DIR: Final[Path] = ROOT_DIR / "data"
SAMPLE_DATA_DIR: Final[Path] = DATA_DIR / "sample"
MODELS_DIR: Final[Path] = ROOT_DIR / "models"
PROTOTYPES_PATH: Final[Path] = MODELS_DIR / "prototypes.npz"
THRESHOLDS_PATH: Final[Path] = MODELS_DIR / "thresholds.json"

# Audio processing settings (PANNs expects 32 kHz mono audio).
TARGET_SAMPLE_RATE: Final[int] = 32000
MIN_AUDIO_SEC: Final[float] = 1.0
MAX_AUDIO_SEC: Final[float] = 30.0
LOUDEST_WINDOW_SEC: Final[float] = 10.0

# PANNs AudioSet label groups for noise vs. biological sound filtering.
# Edit these lists freely without touching logic code.
NOISE_LABEL_GROUPS: Final[list[str]] = [
    "rain",
    "wind",
    "thunder",
    "thunderstorm",
    "engine",
    "vehicle",
    "car",
    "truck",
    "motorcycle",
    "aircraft",
    "airplane",
    "helicopter",
    "machinery",
    "traffic",
    "construction",
    "speech",
    "human voice",
    "conversation",
    "music",
    "singing",
    "static",
    "white noise",
    "pink noise",
    "noise",
    "hum",
    "buzz",
    "hiss",
    "water",
    "waterfall",
    "stream",
]

ANIMAL_LABEL_GROUPS: Final[list[str]] = [
    "animal",
    "bird",
    "bird vocalization",
    "chirp",
    "tweet",
    "squawk",
    "crow",
    "owl",
    "cuckoo",
    "woodpecker",
    "frog",
    "amphibian",
    "croak",
    "insect",
    "cricket",
    "cicada",
    "bee",
    "mosquito",
    "fly",
    "mammal",
    "monkey",
    "primate",
    "dog",
    "wolf",
    "cat",
    "roar",
    "howl",
    "grunt",
    "growl",
    "wild animals",
]

# Spectral noise-fallback thresholds (used when PANNs labels are unavailable).
SPECTRAL_FLATNESS_NOISE_THRESHOLD: Final[float] = 0.45
LOW_FREQ_ENERGY_NOISE_THRESHOLD: Final[float] = 0.72
LOW_FREQ_CUTOFF_HZ: Final[float] = 300.0
NOISE_SCORE_THRESHOLD: Final[float] = 0.55

# Environment variables (kept empty in .env.example).
HF_TOKEN: Final[str] = os.getenv("HF_TOKEN", "")
GEMINI_API_KEY: Final[str] = os.getenv("GEMINI_API_KEY", "")

# Deterministic seed so mock results are reproducible during demos and tests.
MOCK_SEED: Final[int] = 42
EMBEDDING_DIM: Final[int] = 32

# Open-set status thresholds (cosine similarity against known species prototypes).
KNOWN_THRESHOLD: Final[float] = 0.72
AMBIGUOUS_THRESHOLD: Final[float] = 0.45

# Valid observation statuses.
VALID_STATUSES: Final[tuple[str, ...]] = ("KNOWN", "AMBIGUOUS", "UNKNOWN", "NOISE")

# Badge colours used in the Streamlit dashboard.
STATUS_COLORS: Final[dict[str, str]] = {
    "KNOWN": "#16A34A",      # Green
    "AMBIGUOUS": "#D97706",  # Amber
    "UNKNOWN": "#DC2626",    # Red
    "NOISE": "#6B7280",      # Grey
}

# Example Western Ghats / Nilgiris species for the mock scaffold.
KNOWN_SPECIES: Final[list[str]] = [
    "Nilgiri Tahr",
    "Malabar Whistling Thrush",
    "Nilgiri Flycatcher",
    "Nilgiri Langur",
    "Indian Giant Squirrel",
    "Great Hornbill",
    "Nilgiri Laughingthrush",
    "Sambar Deer",
]

ENVIRONMENTAL_NOISE_LABELS: Final[list[str]] = [
    "Wind Rustle",
    "Heavy Rain",
    "Forest Stream",
    "Static / Mic Bump",
]
