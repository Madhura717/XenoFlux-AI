"""Typed data structures shared across WildSense AI modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ObservationStatus = Literal["KNOWN", "AMBIGUOUS", "UNKNOWN", "NOISE"]


@dataclass
class AudioResult:
    """Output produced by analyzing a single audio recording."""

    observation_id: str
    status: ObservationStatus
    top_species: str
    confidence: float
    top_k: list[dict[str, Any]] = field(default_factory=list)
    embedding: list[float] = field(default_factory=list)
    explanation: str = ""


@dataclass
class ImageResult:
    """Output produced by analyzing a single camera-trap image."""

    observation_id: str
    status: ObservationStatus
    top_species: str
    confidence: float
    top_k: list[dict[str, Any]] = field(default_factory=list)
    embedding: list[float] = field(default_factory=list)
    explanation: str = ""


@dataclass
class FusedResult:
    """Combined multimodal decision across audio, vision, and ecology metadata."""

    observation_id: str
    status: ObservationStatus
    top_species: str
    confidence: float
    top_k: list[dict[str, Any]] = field(default_factory=list)
    embedding: list[float] = field(default_factory=list)
    explanation: str = ""
    ecological_plausibility: float = 0.0
    investigation_priority: float = 0.0
