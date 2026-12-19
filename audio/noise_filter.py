"""Environmental noise vs. biological sound filter for WildSense AI.

Uses PANNs AudioSet label probabilities when available, and falls back to
spectral flatness + low-frequency energy analysis when ``label_probs`` is empty.
"""

from __future__ import annotations

import numpy as np

from utils.config import (
    ANIMAL_LABEL_GROUPS,
    LOW_FREQ_CUTOFF_HZ,
    NOISE_LABEL_GROUPS,
    NOISE_SCORE_THRESHOLD,
    SPECTRAL_FLATNESS_NOISE_THRESHOLD,
    TARGET_SAMPLE_RATE,
)


def _sum_group_probability(label_probs: dict[str, float], keywords: list[str]) -> float:
    """Sum probabilities for all AudioSet labels matching any keyword."""
    total = 0.0
    for label, prob in label_probs.items():
        lowered = label.lower()
        if any(keyword in lowered for keyword in keywords):
            total += max(0.0, float(prob))
    return float(total)


def _spectral_fallback_score(
    audio: np.ndarray,
    sample_rate: int,
) -> tuple[bool, str, float]:
    """Estimate noise likelihood using spectral flatness and low-freq energy."""
    if audio.size == 0:
        return True, "Silent or empty audio clip.", 1.0

    signal = np.asarray(audio, dtype=np.float32)
    rms = float(np.sqrt(np.mean(np.square(signal))))
    if rms < 1e-5:
        return True, "Near-silent audio clip (very low RMS energy).", 0.98

    # Compute magnitude power spectrum cleanly with numpy (fast & no warnings).
    n_fft = min(2048, max(256, 1 << int(np.floor(np.log2(max(signal.size, 256))))))
    hop = max(128, n_fft // 4)
    if signal.size < n_fft:
        signal = np.pad(signal, (0, n_fft - signal.size))

    # Average frame-wise spectral flatness and low-frequency energy ratio.
    flatness_vals: list[float] = []
    low_ratios: list[float] = []
    window = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / max(sample_rate, 1))
    low_mask = freqs <= LOW_FREQ_CUTOFF_HZ

    eps = 1e-12
    for start in range(0, max(1, signal.size - n_fft + 1), hop):
        frame = signal[start : start + n_fft]
        if frame.size < n_fft:
            continue
        power = np.square(np.abs(np.fft.rfft(frame * window))) + eps
        total_energy = float(np.sum(power))
        low_energy = float(np.sum(power[low_mask]))
        low_ratios.append(low_energy / total_energy)

        # Spectral flatness = geometric mean / arithmetic mean (1.0 for white noise).
        geo_mean = float(np.exp(np.mean(np.log(power))))
        arith_mean = float(np.mean(power))
        flatness_vals.append(geo_mean / arith_mean)

    flatness = float(np.mean(flatness_vals)) if flatness_vals else 0.0
    low_freq_ratio = float(np.mean(low_ratios)) if low_ratios else 0.0

    # Broadband noise (white noise / static / rain) has high spectral flatness.
    flat_score = float(np.clip(flatness / SPECTRAL_FLATNESS_NOISE_THRESHOLD, 0.0, 1.0))

    # Low-frequency rumble (wind / traffic / engine) combines low-band dominance
    # with non-tonal flatness so pure low-frequency calls are not falsely dropped.
    raw_low = float(np.clip((low_freq_ratio - 0.55) / 0.40, 0.0, 1.0))
    tonality_gate = 0.40 + 0.60 * float(np.clip(flatness / 0.15, 0.0, 1.0))
    rumble_score = raw_low * tonality_gate

    noise_score = float(
        np.clip(max(flat_score, rumble_score, 0.7 * flat_score + 0.3 * rumble_score), 0.0, 1.0)
    )
    noise_score = round(noise_score, 3)
    flagged = noise_score >= NOISE_SCORE_THRESHOLD

    if flagged:
        if flat_score >= rumble_score:
            reason = (
                f"Broadband noise detected via spectral fallback "
                f"(flatness={flatness:.2f}, low-freq={low_freq_ratio:.0%}, "
                f"noise_score={noise_score:.2f})."
            )
        else:
            reason = (
                f"Low-frequency environmental rumble detected via spectral fallback "
                f"(low-freq={low_freq_ratio:.0%}, flatness={flatness:.2f}, "
                f"noise_score={noise_score:.2f})."
            )
    else:
        reason = (
            f"Likely biological/tonal signal via spectral fallback "
            f"(flatness={flatness:.2f}, low-freq={low_freq_ratio:.0%}, "
            f"noise_score={noise_score:.2f})."
        )

    return flagged, reason, noise_score


def is_noise(
    label_probs: dict[str, float],
    audio: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[bool, str, float]:
    """Decide whether an audio clip is environmental noise or biological sound.

    Parameters
    ----------
    label_probs:
        Dictionary of ``{AudioSet_label: probability}`` from PANNs. If empty,
        a spectral fallback is used automatically.
    audio:
        1D mono waveform array (used by the spectral fallback).
    sample_rate:
        Sample rate of ``audio`` in Hz (defaults to 32 kHz).

    Returns
    -------
    tuple[bool, str, float]
        ``(is_noise_flag, reason, noise_score)`` where ``noise_score`` is in ``[0, 1]``.
    """
    if not label_probs:
        try:
            return _spectral_fallback_score(audio, sample_rate)
        except Exception as exc:
            return False, f"Noise filter fallback error ({exc}); kept clip for review.", 0.0

    try:
        noise_prob = _sum_group_probability(label_probs, NOISE_LABEL_GROUPS)
        animal_prob = _sum_group_probability(label_probs, ANIMAL_LABEL_GROUPS)

        total = noise_prob + animal_prob
        if total < 1e-6:
            # PANNs didn't fire strongly on either group; double-check spectrally.
            return _spectral_fallback_score(audio, sample_rate)

        noise_score = round(float(np.clip(noise_prob / total, 0.0, 1.0)), 3)
        flagged = noise_score >= NOISE_SCORE_THRESHOLD and noise_prob >= 0.15

        if flagged:
            top_noise = sorted(
                (
                    (lbl, p)
                    for lbl, p in label_probs.items()
                    if any(k in lbl.lower() for k in NOISE_LABEL_GROUPS)
                ),
                key=lambda item: item[1],
                reverse=True,
            )[:2]
            labels_str = ", ".join(f"{name} ({prob:.0%})" for name, prob in top_noise)
            reason = (
                f"Environmental noise dominated PANNs labels "
                f"(noise={noise_prob:.2f} vs animal={animal_prob:.2f}; top: {labels_str})."
            )
        else:
            top_bio = sorted(
                (
                    (lbl, p)
                    for lbl, p in label_probs.items()
                    if any(k in lbl.lower() for k in ANIMAL_LABEL_GROUPS)
                ),
                key=lambda item: item[1],
                reverse=True,
            )[:2]
            labels_str = (
                ", ".join(f"{name} ({prob:.0%})" for name, prob in top_bio)
                if top_bio
                else "none above threshold"
            )
            reason = (
                f"Biological sound likely based on PANNs labels "
                f"(animal={animal_prob:.2f} vs noise={noise_prob:.2f}; top: {labels_str})."
            )

        return flagged, reason, noise_score
    except Exception as exc:
        return False, f"Noise filter failed ({exc}); kept clip for review.", 0.0
