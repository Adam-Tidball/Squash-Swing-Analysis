"""Candidate swings from the coarse pass (FR-4), and non-swing rules (FR-10).

A candidate is a peak in the hitting wrist's net speed relative to the hips
(``signal.net_speed``) that is high for the session (``CANDIDATE_REL_PEAK`` of
the median peak that isn't a non-swing) and above an absolute floor, with peaks
closer than ``MIN_SWING_GAP_S`` merged into one.
Each candidate is then checked against rules for things that move the wrist
fast without being a drive. A rejected candidate is kept with its reasons,
never silently dropped, so detection can be reviewed against labels.

Every threshold here lives in ``config``. They were set on hand-marked online
clips (``findings/2026-12-22-online-footage.md``), not yet on the player's own.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import config as cfg
from .signal import contact, gate, midpoint, net_speed, seen_share, smoothing_samples, torso_length
from .sound import loudest_near
from .track import PlayerTrack
from .upstream.skeleton import INDEX as J

ACCEPTED, UNCERTAIN, REJECTED = "accepted", "uncertain", "rejected"


@dataclass
class Candidate:
    time: float                         # real seconds, coarse peak
    peak_speed: float                   # torso lengths/s, coarse
    status: str = ACCEPTED
    reasons: list[str] = field(default_factory=list)
    features: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["time"] = round(self.time, 4)
        d["peak_speed"] = round(self.peak_speed, 3)
        return d


def local_peaks(speed: np.ndarray, t: np.ndarray, *, min_gap_s: float) -> list[int]:
    """Rows of speed peaks, strongest first, no two within ``min_gap_s``."""
    finite = np.isfinite(speed)
    rows = [i for i in range(t.size) if finite[i]
            and (i == 0 or not finite[i - 1] or speed[i] >= speed[i - 1])
            and (i == t.size - 1 or not finite[i + 1] or speed[i] > speed[i + 1])]
    kept: list[int] = []
    for i in sorted(rows, key=lambda r: -speed[r]):
        if all(abs(t[i] - t[k]) >= min_gap_s for k in kept):
            kept.append(i)
    return kept


def fastest(speed: np.ndarray, t: np.ndarray, near: float) -> float:
    """Time of the highest speed within half a ``CANDIDATE_SPAN_S`` of ``near``."""
    rows = np.flatnonzero(np.abs(t - near) <= cfg.CANDIDATE_SPAN_S / 2 + 1e-9)
    return float(t[rows[np.argmax(speed[rows])]])


def find_candidates(pt: PlayerTrack, *, hand: str, min_score: float | None = None
                    ) -> tuple[list[Candidate], dict]:
    """Candidates in time order, plus how the threshold was set (for run records)."""
    xy = gate(pt.xy, pt.scores, min_score)
    unit = torso_length(xy)
    hips = midpoint(xy, "left_hip", "right_hip")
    speed = net_speed(xy[:, J[f"{hand}_wrist"]] - hips, pt.times, unit,
                      span_s=cfg.CANDIDATE_SPAN_S)
    peaks = [i for i in local_peaks(speed, pt.times, min_gap_s=cfg.MIN_SWING_GAP_S)
             if speed[i] >= cfg.CANDIDATE_MIN_SPEED]
    # The wide span finds a swing but its peak is flat, so the time comes from the
    # fastest short movement inside that span.
    quick = net_speed(xy[:, J[f"{hand}_wrist"]] - hips, pt.times, unit,
                      span_s=cfg.QUICK_SPAN_S)
    found = [Candidate(time=fastest(quick, pt.times, float(pt.times[i])),
                       peak_speed=float(speed[i])) for i in sorted(peaks)]
    for cand in found:
        classify(cand, pt, xy, unit, hand=hand)
    # The reference comes from what still looks like a swing, so one fast ball
    # pickup cannot raise the bar above the real swings. It is the median: in
    # a drill clip a typical fast movement is a drive, and the single fastest
    # one is often a tracking error.
    heights = np.array([c.peak_speed for c in found if c.status != REJECTED])
    reference = float(np.median(heights)) if heights.size else 0.0
    threshold = max(cfg.CANDIDATE_MIN_SPEED, cfg.CANDIDATE_REL_PEAK * reference)
    info = {"unit_px": round(unit, 3), "peaks_found": len(peaks),
            "reference_peak": round(reference, 3), "threshold": round(threshold, 3),
            "rel_peak": cfg.CANDIDATE_REL_PEAK, "min_speed": cfg.CANDIDATE_MIN_SPEED}
    found = [c for c in found if c.peak_speed >= threshold]
    reject_arm_returns(found, pt.times, quick)
    return found, info


def reject_arm_returns(found: list[Candidate], t: np.ndarray, quick: np.ndarray) -> None:
    """Reject the arm coming back to ready after a swing, in place.

    The return sweeps about as far as the swing, so over ``CANDIDATE_SPAN_S``
    it can look like one. Over the much shorter ``QUICK_SPAN_S`` (``quick``)
    it is clearly slower than the swing it follows.
    """
    def top(cand: Candidate) -> float:
        near = quick[np.abs(t - cand.time) <= cfg.CANDIDATE_SPAN_S / 2]
        return float(np.nanmax(near)) if np.isfinite(near).any() else float("nan")

    swing: Candidate | None = None
    for cand in found:
        if cand.status == REJECTED:
            continue
        if swing is not None and cand.time - swing.time <= cfg.RETURN_WITHIN_S:
            ratio = top(cand) / top(swing)
            if ratio < cfg.RETURN_REL_SPEED:
                cand.status = REJECTED
                cand.reasons.append(f"arm return: {ratio:.2f}x the speed of the swing "
                                    f"{cand.time - swing.time:.1f} s earlier "
                                    f"(limit {cfg.RETURN_REL_SPEED:g}x)")
                continue
        swing = cand


def reject_silent(found: list[Candidate], sound: tuple[np.ndarray, np.ndarray]) -> None:
    """Reject candidates with nothing sharp to be heard near them, in place."""
    for cand in found:
        if cand.status == REJECTED:
            continue
        rise = loudest_near(sound, cand.time, cfg.SOUND_WITHIN_S)
        cand.features["sound_rise"] = None if rise is None else round(rise, 3)
        if rise is not None and rise < cfg.SOUND_MIN_RISE:
            cand.status = REJECTED
            cand.reasons.append(f"silent: no hit heard within {cfg.SOUND_WITHIN_S:g} s "
                                f"({rise:.2f}, limit {cfg.SOUND_MIN_RISE:g})")


def ankle_height(xy: np.ndarray, scores: np.ndarray | None) -> np.ndarray:
    """Mean image y of the ankles per frame; NaN where neither is really seen.

    With the legs out of frame a model still guesses ankles, and a guess
    inside the picture made ordinary drives look like ball pickups.
    """
    cols = [J["left_ankle"], J["right_ankle"]]
    y = xy[:, cols, 1].copy()
    if scores is not None:
        y[~(scores[:, cols] >= cfg.ANKLE_MIN_SCORE)] = np.nan
    n = np.isfinite(y).sum(axis=1)
    return np.where(n > 0, np.nansum(y, axis=1) / np.maximum(n, 1), np.nan)


def classify(cand: Candidate, pt: PlayerTrack, xy: np.ndarray, unit: float, *,
             hand: str) -> None:
    """Apply the non-swing rules to one candidate, in place."""
    t = pt.times
    lo, hi = cand.time - cfg.FEATURE_SPAN_S, cand.time + cfg.FEATURE_SPAN_S
    span = (t >= lo) & (t <= hi)
    wrist = xy[:, J[f"{hand}_wrist"]]

    hips = midpoint(xy, "left_hip", "right_hip")
    hip_speed = net_speed(hips, t, unit, span_s=cfg.CANDIDATE_SPAN_S)
    hip_at_peak = float(np.nanmax(hip_speed[span])) if np.isfinite(hip_speed[span]).any() \
        else float("nan")
    ankles_y = ankle_height(xy, pt.scores)
    heights = (ankles_y[span] - wrist[span, 1]) / unit      # image y grows downward
    # Lowest height that lasts, not the lowest frame: one bad keypoint can land
    # on the floor during a real swing.
    heights = heights[np.isfinite(heights)]
    k = smoothing_samples(float(np.median(np.diff(t))), cfg.NET_MEDIAN_S)
    if heights.size >= k:
        heights = np.median(np.lib.stride_tricks.sliding_window_view(heights, k), axis=1)
    above_floor = float(heights.min()) if heights.size else float("nan")
    path = wrist[span]
    path = path[np.isfinite(path[:, 0])]
    travel = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)) / unit) \
        if len(path) > 1 else 0.0
    seen = seen_share(xy, f"{hand}_wrist", t, lo, hi)

    cand.features = {
        "hip_speed": None if np.isnan(hip_at_peak) else round(hip_at_peak, 3),
        "wrist_above_ankles": None if np.isnan(above_floor) else round(above_floor, 3),
        "wrist_travel": round(travel, 3),
        "wrist_seen_share": round(seen, 3),
    }
    if np.isfinite(hip_at_peak) and hip_at_peak >= cfg.WALK_HIP_RATIO * cand.peak_speed:
        cand.reasons.append(f"walking: hips at {hip_at_peak:.1f} vs wrist "
                            f"{cand.peak_speed:.1f} torso/s (limit {cfg.WALK_HIP_RATIO:g}x)")
    if np.isfinite(above_floor) and above_floor < cfg.PICKUP_FLOOR_MARGIN:
        cand.reasons.append(f"pickup: wrist came within {above_floor:.2f} torso lengths of "
                            f"ankle height (limit {cfg.PICKUP_FLOOR_MARGIN:g})")
    if travel < cfg.MIN_WRIST_TRAVEL:
        cand.reasons.append(f"too small: wrist travelled {travel:.2f} torso lengths "
                            f"(limit {cfg.MIN_WRIST_TRAVEL:g})")
    rel = (wrist - hips)[span, 0]
    rel = rel[np.isfinite(rel)]
    sideways = float(np.ptp(rel) / unit) if rel.size else float("nan")
    cand.features["sideways"] = None if np.isnan(sideways) else round(sideways, 3)
    if sideways < cfg.MIN_SIDEWAYS:
        cand.reasons.append(f"up and down: wrist moved {sideways:.2f} torso lengths sideways "
                            f"(limit {cfg.MIN_SIDEWAYS:g})")
    if cand.reasons:
        cand.status = REJECTED
    elif seen < cfg.MIN_SEEN_SHARE:
        cand.status = UNCERTAIN
        cand.reasons.append(f"wrist seen in {seen:.0%} of the frames around the peak "
                            f"(flag below {cfg.MIN_SEEN_SHARE:.0%}); the peak may be a "
                            "tracking jump")


def refine_contact(pt: PlayerTrack, *, hand: str, near: float,
                   min_score: float | None = None) -> tuple[int, np.ndarray, float]:
    """Contact row in a full-rate window: the shared rule, searched near the coarse peak."""
    return contact(pt.xy, pt.scores, pt.times, hand=hand, min_score=min_score,
                   within=(near - cfg.CONTACT_SEARCH_S, near + cfg.CONTACT_SEARCH_S),
                   max_fill_s=cfg.MAX_FILL_S)
