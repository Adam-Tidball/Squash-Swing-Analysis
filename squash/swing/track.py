"""One player, followed through the clip (FR-6).

The pose model returns every person it sees. Practice clips can have a
coach, a player on the next court through the glass, or a reflection. The
lock follows the person whose box best overlaps the player's last box. When
nobody overlaps well enough, the player counts as unseen for that frame
instead of jumping to someone else's body. After ``LOCK_LOST_S`` unseen, the
lock is re-acquired on the largest person, and the re-lock is recorded so a
swap can be reviewed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config as cfg
from .backends.base import PoseTrack
from .geometry import area, iou

# Field names a per-keypoint score might come back under. The first one found
# on any person record is used and reported.
SCORE_FIELDS = ("kpts_scores", "kpts_score", "kpts_conf", "keypoint_scores", "scores")


@dataclass
class PlayerTrack:
    """The locked player's keypoints on the real-time axis."""

    times: np.ndarray                 # real seconds per frame
    xy: np.ndarray                    # [N, 17, 2] rendition pixels; NaN = unseen
    scores: np.ndarray | None         # [N, 17], when the model returns scores
    boxes: np.ndarray                 # [N, 4] normalized x, y, w, h; NaN = unseen
    width: int
    height: int
    score_field: str | None = None
    relocks: list[float] = field(default_factory=list)   # times the lock re-acquired
    crowded: int = 0                  # frames with more than one person
    uncorrected: PlayerTrack | None = None    # the tool's own, when points were moved by hand

    @property
    def n(self) -> int:
        return int(self.times.size)

    def box_at(self, t: float) -> list[float] | None:
        """The player's box at the seen frame nearest ``t``."""
        seen = np.isfinite(self.boxes[:, 0])
        if not seen.any():
            return None
        idx = np.flatnonzero(seen)
        return self.boxes[idx[np.argmin(np.abs(self.times[idx] - t))]].tolist()


def lock_player(persons: list[list[dict]], times: np.ndarray, *,
                seed_box: list[float] | None = None, min_iou: float = cfg.LOCK_MIN_IOU,
                lost_s: float = cfg.LOCK_LOST_S
                ) -> tuple[list[dict | None], list[float], int]:
    """Pick the player in each frame. Returns ``(chosen, relock_times, crowded)``.

    ``seed_box`` starts the lock on a known box (a fine-pass window seeded
    from the coarse pass) instead of on the largest person.
    """
    chosen: list[dict | None] = []
    relocks: list[float] = []
    crowded = 0
    previous = seed_box
    last_seen = None
    for frame, t in zip(persons, times, strict=True):
        boxed = [p for p in frame if p.get("bbox_xywh")]
        crowded += len(boxed) > 1
        if not boxed:
            chosen.append(None)
            continue
        pick = None
        if previous is not None:
            best = max(boxed, key=lambda p: iou(p["bbox_xywh"], previous))
            if iou(best["bbox_xywh"], previous) >= min_iou:
                pick = best
            elif last_seen is None or t - last_seen > lost_s:
                pick = max(boxed, key=lambda p: area(p["bbox_xywh"]))
                relocks.append(float(t))
        else:
            pick = max(boxed, key=lambda p: area(p["bbox_xywh"]))
        chosen.append(pick)
        if pick is not None:
            previous, last_seen = pick["bbox_xywh"], float(t)
    return chosen, relocks, crowded


def keypoint_arrays(persons: list[dict | None], *, width: int, height: int
                    ) -> tuple[np.ndarray, np.ndarray | None, str | None]:
    """``(xy[N,17,2] in pixels with NaN for unseen, scores[N,17] or None, field)``.

    x and y are scaled to pixels so lengths and angles are not distorted by
    the frame's aspect ratio (upstream gait.py's rule). ``(0, 0)`` is the
    model's "not visible" sentinel.
    """
    n = len(persons)
    xy = np.full((n, 17, 2), np.nan)
    field_name = next((f for p in persons if p for f in SCORE_FIELDS if f in p), None)
    scores = np.full((n, 17), np.nan) if field_name else None
    for i, p in enumerate(persons):
        if not p:
            continue
        for j, pt in enumerate((p.get("kpts_xy") or [])[:17]):
            if tuple(pt) != (0, 0):
                xy[i, j] = (pt[0] * width, pt[1] * height)
        if field_name and p.get(field_name) is not None:
            vals = np.asarray(p[field_name], dtype=float).reshape(-1)[:17]
            scores[i, :len(vals)] = vals
    return xy, scores, field_name


def player_track(track: PoseTrack, *, seed_box: list[float] | None = None) -> PlayerTrack:
    chosen, relocks, crowded = lock_player(track.persons, track.times, seed_box=seed_box)
    xy, scores, field_name = keypoint_arrays(chosen, width=track.width, height=track.height)
    boxes = np.array([p["bbox_xywh"] if p else [np.nan] * 4 for p in chosen],
                     dtype=float).reshape(-1, 4)
    return PlayerTrack(times=track.times, xy=xy, scores=scores, boxes=boxes,
                       width=track.width, height=track.height, score_field=field_name,
                       relocks=relocks, crowded=crowded)
