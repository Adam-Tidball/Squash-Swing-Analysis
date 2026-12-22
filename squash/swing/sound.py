"""Sharp sounds in a clip, to check a swing against (a hit is rarely silent).

A racket-ball impact is a sudden rise across the 1-7.5 kHz band. That alone
can't pick out swings: walls, bounces and shoes make the same kind of sound.
What it can do is rule a movement out, when nothing sharp was heard near it.
Steady background hiss already scores about as high as the limit, so in a noisy
recording the rule does nothing rather than reject real swings.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from . import config as cfg

RATE = 16_000          # Hz; covers the band below
FRAME = 256            # samples: 16 ms
HOP = 80               # samples: 5 ms
BAND = (1000.0, 7500.0)
BLOCK = 20_000         # frames transformed at once, to bound memory


def onset_strength(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(times in seconds, rise)``: mean rise in log10 power over 10 ms, in the band."""
    if samples.size < FRAME + 2 * HOP:
        return np.array([]), np.array([])
    frames = np.lib.stride_tricks.sliding_window_view(samples, FRAME)[::HOP]
    freq = np.fft.rfftfreq(FRAME, 1 / RATE)
    keep = (freq >= BAND[0]) & (freq <= BAND[1])
    window = np.hanning(FRAME)
    power = np.concatenate([
        np.log10(np.abs(np.fft.rfft(frames[i:i + BLOCK] * window))[:, keep] ** 2 + 1e-7)
        .astype(np.float32) for i in range(0, len(frames), BLOCK)])
    rise = np.maximum(power[2:] - power[:-2], 0).mean(axis=1)
    times = ((np.arange(rise.size) + 1) * HOP + FRAME / 2) / RATE
    return times, rise


def load(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Onset strength of a clip, or None when its sound can't be used.

    Unusable means no audio, unreadable audio, or nothing in it as sharp as a
    hit (muted, or drowned out): silence near a swing would then mean nothing.
    """
    proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1",
                           "-ar", str(RATE), "-f", "f32le", "-"], capture_output=True)
    if proc.returncode != 0:
        return None
    times, rise = onset_strength(np.frombuffer(proc.stdout, dtype=np.float32))
    if not rise.size or rise.max() < cfg.SOUND_USABLE_RISE:
        return None
    return times, rise


def loudest_near(sound: tuple[np.ndarray, np.ndarray], t: float, within: float) -> float | None:
    """Strongest rise within ``within`` seconds of ``t``; None if the audio doesn't cover it."""
    times, rise = sound
    near = np.abs(times - t) <= within
    return float(rise[near].max()) if near.any() else None
