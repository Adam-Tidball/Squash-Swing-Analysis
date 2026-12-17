"""Candidate swings from the coarse pass (FR-4), and non-swing rules (FR-10).

A candidate is a peak in hitting-wrist speed that is high relative to the
session (``CANDIDATE_REL_PEAK`` of the 90th-percentile peak) and above an
absolute floor, with peaks closer than ``MIN_SWING_GAP_S`` merged into one.
Each candidate is then checked against rules for things that move the wrist
fast without being a drive. A rejected candidate is kept with its reasons,
never silently dropped, so detection can be reviewed against labels.

Every threshold here lives in ``config`` as a starting point. AC-1 and AC-2
on labelled clips are what calibrate them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import config as cfg
from .signal import contact, gate, midpoint, point_speed, seen_share, torso_length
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


def find_candidates(pt: PlayerTrack, *, hand: str, min_score: float | None = None
                    ) -> tuple[list[Candidate], dict]:
    """Candidates in time order, plus how the threshold was set (for run records)."""
    xy = gate(pt.xy, pt.scores, min_score)
    unit = torso_length(xy)
    speed = point_speed(xy[:, J[f"{hand}_wrist"]], pt.times, unit, max_fill_s=cfg.MAX_FILL_S)
    peaks = local_peaks(speed, pt.times, min_gap_s=cfg.MIN_SWING_GAP_S)
    heights = np.array([speed[i] for i in peaks])
    reference = float(np.percentile(heights, 90)) if heights.size else 0.0
    threshold = max(cfg.CANDIDATE_MIN_SPEED, cfg.CANDIDATE_REL_PEAK * reference)
    info = {"unit_px": round(unit, 3), "peaks_found": len(peaks),
            "reference_peak": round(reference, 3), "threshold": round(threshold, 3),
            "rel_peak": cfg.CANDIDATE_REL_PEAK, "min_speed": cfg.CANDIDATE_MIN_SPEED}
    found = [Candidate(time=float(pt.times[i]), peak_speed=float(speed[i]))
             for i in sorted(peaks) if speed[i] >= threshold]
    for cand in found:
        classify(cand, pt, xy, unit, hand=hand)
    return found, info


def classify(cand: Candidate, pt: PlayerTrack, xy: np.ndarray, unit: float, *,
             hand: str) -> None:
    """Apply the non-swing rules to one candidate, in place."""
    t = pt.times
    lo, hi = cand.time - cfg.FEATURE_SPAN_S, cand.time + cfg.FEATURE_SPAN_S
    span = (t >= lo) & (t <= hi)
    wrist = xy[:, J[f"{hand}_wrist"]]

    hips = midpoint(xy, "left_hip", "right_hip")
    hip_speed = point_speed(hips, t, unit, max_fill_s=cfg.MAX_FILL_S)
    hip_at_peak = float(np.nanmax(hip_speed[span])) if np.isfinite(hip_speed[span]).any() \
        else float("nan")
    ankles_y = np.nanmean(xy[:, [J["left_ankle"], J["right_ankle"]], 1], axis=1)
    heights = (ankles_y[span] - wrist[span, 1]) / unit      # image y grows downward
    above_floor = float(np.nanmin(heights)) if np.isfinite(heights).any() else float("nan")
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
