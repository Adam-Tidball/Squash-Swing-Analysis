"""Keypoint signals on the real-time axis (FR-7). Pure functions on arrays.

Everything is in the RFP's unit, torso lengths (median hip-mid to
shoulder-mid distance), after x and y are in the same pixels. Speeds are
per real second, computed on an even time grid so frames missing from a
response cannot fake a peak. Low-scored keypoints are dropped (``gate``),
short gaps are interpolated, and long gaps stay unseen rather than being
drawn over (``MAX_FILL_S``).
"""

from __future__ import annotations

import numpy as np

from . import config as cfg
from .upstream.skeleton import INDEX as J


class SignalError(ValueError):
    """The keypoints cannot support this measurement; the message says why."""


def torso_length(xy: np.ndarray) -> float:
    shoulders = (xy[:, J["left_shoulder"]] + xy[:, J["right_shoulder"]]) / 2
    hips = (xy[:, J["left_hip"]] + xy[:, J["right_hip"]]) / 2
    d = np.linalg.norm(shoulders - hips, axis=1)
    d = d[np.isfinite(d)]
    if not d.size:
        raise SignalError("no frame has both shoulders and both hips; cannot set a unit")
    return float(np.median(d))


def gate(xy: np.ndarray, scores: np.ndarray | None, min_score: float | None) -> np.ndarray:
    """Drop keypoints scored under ``min_score`` (a copy; NaN = unseen).

    A joint the model has lost still has coordinates, usually snapped onto
    another body part, and its jumps read as the fastest motion in the clip.
    """
    if scores is None or min_score is None:
        return xy
    out = xy.copy()
    out[scores < min_score] = np.nan
    return out


def midpoint(xy: np.ndarray, a: str, b: str) -> np.ndarray:
    """The [N, 2] midpoint of two joints (NaN if either is unseen)."""
    return (xy[:, J[a]] + xy[:, J[b]]) / 2


def gap_mask(seen: np.ndarray, t: np.ndarray, max_fill_s: float | None) -> np.ndarray:
    """True where a frame is unseen inside a gap longer than ``max_fill_s``."""
    out = np.zeros(t.size, dtype=bool)
    if max_fill_s is None or seen.all():
        return out
    i, n = 0, t.size
    while i < n:
        if seen[i]:
            i += 1
            continue
        j = i
        while j < n and not seen[j]:
            j += 1
        left = t[i - 1] if i > 0 else t[i]
        right = t[j] if j < n else t[j - 1]
        if right - left > max_fill_s:
            out[i:j] = True
        i = j
    return out


def _fill(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    if ok.all() or not ok.any():
        return x
    out = x.copy()
    out[~ok] = np.interp(t[~ok], t[ok], x[ok])
    return out


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    """Median-k then mean-k (k odd), edge-padded: upstream gait.py's filter."""
    if k < 3 or len(x) < k:
        return x
    h = k // 2
    p = np.pad(x, h, mode="edge")
    med = np.array([np.median(p[i:i + k]) for i in range(len(x))])
    p = np.pad(med, h, mode="edge")
    return np.convolve(p, np.ones(k) / k, mode="valid")


def smoothing_samples(step: float, span_s: float = cfg.SMOOTH_S) -> int:
    """Odd sample count covering ``span_s`` at interval ``step`` (1 = no smoothing)."""
    k = int(round(span_s / step))
    if k <= 1:
        return 1
    return k if k % 2 else k - 1


def point_speed(pts: np.ndarray, t: np.ndarray, unit: float, *,
                max_fill_s: float | None = None) -> np.ndarray:
    """Speed of an [N, 2] point track in torso lengths per real second.

    Resampled onto an even grid at the typical frame interval before
    smoothing, so the filters span real time even where frames are missing.
    The smoothing span is ``SMOOTH_S`` of real time, so a sparse track is not
    over-smoothed. NaN where the point is unseen, and (with ``max_fill_s``)
    across gaps too long to interpolate.
    """
    seen = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
    out = np.full(t.size, np.nan)
    if seen.sum() < 2 or t.size < 3:
        return out
    x, y = _fill(pts[:, 0] / unit, t), _fill(pts[:, 1] / unit, t)
    step = float(np.median(np.diff(t)))
    grid = np.arange(t[0], t[-1] + step / 2, step)
    k = smoothing_samples(step)
    gx, gy = _smooth(np.interp(grid, t, x), k), _smooth(np.interp(grid, t, y), k)
    speed = np.interp(t, grid, np.hypot(np.gradient(gx, step), np.gradient(gy, step)))
    speed[~seen | gap_mask(seen, t, max_fill_s)] = np.nan
    return speed


def net_speed(pts: np.ndarray, t: np.ndarray, unit: float, *, span_s: float) -> np.ndarray:
    """Net displacement over a centred ``span_s`` window, in torso lengths per second.

    Unlike ``point_speed``, a joint that jumps away and back scores almost
    nothing, while an arm sweeping one way scores fully. That is what makes it
    usable for finding swings on real footage, where a blurred or hidden wrist
    jumps for a frame or two. It is not a contact clock: the window is far
    wider than a hit. Unseen frames are interpolated.
    """
    seen = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
    if seen.sum() < 2 or t.size < 3:
        return np.full(t.size, np.nan)
    lo, hi = t - span_s / 2, t + span_s / 2
    k = smoothing_samples(float(np.median(np.diff(t))), cfg.NET_MEDIAN_S)
    ends = []
    for axis in (0, 1):
        x = _fill(pts[:, axis] / unit, t)
        if k >= 3 and x.size >= k:                  # median only: drops one-frame jumps
            p = np.pad(x, k // 2, mode="edge")
            x = np.median(np.lib.stride_tricks.sliding_window_view(p, k), axis=1)
        ends.append(np.interp(hi, t, x) - np.interp(lo, t, x))
    return np.hypot(*ends) / span_s


def wrist_speed(xy: np.ndarray, t: np.ndarray, hand: str, unit: float, *,
                max_fill_s: float | None = None) -> np.ndarray:
    """Hitting-wrist speed in torso lengths per real second (NaN where unseen)."""
    return point_speed(xy[:, J[f"{hand}_wrist"]], t, unit, max_fill_s=max_fill_s)


def contact(xy: np.ndarray, scores: np.ndarray | None, t: np.ndarray, *, hand: str,
            min_score: float | None = None, within: tuple[float, float] | None = None,
            max_fill_s: float | None = None) -> tuple[int, np.ndarray, float]:
    """The contact proxy: peak hitting-wrist speed, only where the wrist was seen.

    Frames whose wrist scores under ``CONTACT_MIN_SCORE`` can't be the peak,
    unless no frame in the search span does better.

    ``within`` limits the search to a real-time span. Returns ``(row of the
    peak, speed per row with NaN where unseen, unit)``. This is the single
    definition the pipeline and the M0 tools share.
    """
    unit = torso_length(xy)
    gated = gate(xy, scores, min_score)
    speed = wrist_speed(gated, t, hand, unit, max_fill_s=max_fill_s)
    # Speed from trusted frames only. Dropping them before the derivative matters:
    # masking afterwards would keep the jump into the first trusted frame.
    trusted = wrist_speed(gate(gated, scores, cfg.CONTACT_MIN_SCORE), t, hand, unit,
                          max_fill_s=max_fill_s)
    outside = np.zeros(t.size, dtype=bool)
    if within is not None:
        outside = (t < within[0]) | (t > within[1])
    search = np.where(outside, np.nan, trusted)
    if np.isfinite(search).any():
        speed = np.where(np.isfinite(trusted), trusted, speed)
    else:
        search = np.where(outside, np.nan, speed)
    if np.isfinite(search).sum() < 1:
        seen = int(np.isfinite(gated[:, J[f"{hand}_wrist"], 0]).sum())
        raise SignalError(
            f"the {hand} wrist is seen in {seen} frame(s)"
            + (f" at min score {min_score}" if min_score is not None else "")
            + (" in the search span" if within is not None else "")
            + "; check --hand, or lower --min-score")
    return int(np.nanargmax(search)), speed, unit


def peak_time(speed: np.ndarray, t: np.ndarray, row: int, fit_s: float) -> float:
    """Sub-frame time of the speed peak at ``row``: a parabola's vertex.

    Fitted to the seen samples within ``fit_s`` of the fastest frame, and
    clamped to that span. Falls back to the frame's own time when the fit is
    not a peak (opens upward) or has too few samples.
    """
    if fit_s <= 0:
        return float(t[row])
    m = (np.abs(t - t[row]) <= fit_s) & np.isfinite(speed)
    if m.sum() < 5:
        return float(t[row])
    a, b, _ = np.polyfit(t[m] - t[row], speed[m], 2)
    if a >= 0:
        return float(t[row])
    return float(t[row] + np.clip(-b / (2 * a), -fit_s, fit_s))


def seen_share(xy: np.ndarray, joint: str, t: np.ndarray, lo: float, hi: float) -> float:
    """Share of frames in [lo, hi] where ``joint`` is seen."""
    span = (t >= lo) & (t <= hi)
    if not span.any():
        return 0.0
    return float(np.isfinite(xy[span, J[joint], 0]).mean())


def longest_gap(seen: np.ndarray, t: np.ndarray) -> float:
    """Longest stretch of real time without the joint, in seconds.

    Measured between consecutive frames where it *was* seen, less one typical
    frame interval, so frames missing from the response count as well as
    frames returned without the joint.
    """
    if t.size < 2:
        return 0.0
    typical = float(np.median(np.diff(t)))
    ts = t[seen]
    if not ts.size:
        return float(t[-1] - t[0] + typical)
    edges = [ts[0] - t[0], t[-1] - ts[-1]]
    inner = list(np.diff(ts) - typical) if ts.size > 1 else []
    return float(max(0.0, *edges, *inner))
