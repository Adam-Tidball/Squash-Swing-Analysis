"""Labels corrected by hand in the report's player, and what they change.

The player saves dragged skeleton points and racket boxes beside the marked hits,
in one file for ``swing analyze --contacts``:

    {"points":  [{"time": 1.75, "joint": "right_elbow", "x": 0.51, "y": 0.43}],
     "rackets": [{"time": 1.6, "box": [0.7, 0.05, 0.78, 0.29]}]}

Places are shares of the picture. A box of ``null`` says there is no racket there.

A correction holds for its own frame. Positions and angles measured at that frame
use it. Speeds don't: one moved point among untouched ones would read as a jump, so
speed, and the events found from it, stay with the tool's own track.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import config as cfg
from .events import SwingEvents
from .metrics import at
from .racket import LOW, UP, RacketWatch
from .track import PlayerTrack
from .upstream.skeleton import INDEX as J


@dataclass
class Corrections:
    points: list[dict] = field(default_factory=list)
    rackets: list[dict] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.points or self.rackets)

    def as_dict(self) -> dict:
        return {"points": self.points, "rackets": self.rackets}


def _number(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
        raise ValueError(f"{v!r} is not a number")
    return float(v)


def load(path: Path | None) -> Corrections:
    """The corrections in a file from the player; none for a file of hits alone."""
    if path is None:
        return Corrections()
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    points, rackets = [], []
    for p in blob.get("points") or []:
        if p.get("joint") not in J:
            raise ValueError(f"{path}: {p.get('joint')!r} is not a skeleton point")
        points.append({"time": _number(p["time"]), "joint": p["joint"],
                       "x": _number(p["x"]), "y": _number(p["y"])})
    for r in blob.get("rackets") or []:
        box = r["box"]
        if box is not None:
            if len(box) != 4:
                raise ValueError(f"{path}: a racket box needs 4 numbers")
            box = [_number(v) for v in box]
        rackets.append({"time": _number(r["time"]), "box": box})
    return Corrections(points, rackets)


def _half_frame(times: np.ndarray) -> float:
    return 0.5 * float(np.median(np.diff(times))) if times.size > 1 else 1e-3


def correct_track(pt: PlayerTrack, points: list[dict]) -> PlayerTrack:
    """The track with corrected points in place, fully trusted. Speeds keep the original."""
    own = pt.uncorrected or pt
    if not own.n:
        return pt
    xy, scores = own.xy.copy(), None if own.scores is None else own.scores.copy()
    near, used = _half_frame(own.times), False
    for p in points:
        row = int(np.argmin(np.abs(own.times - p["time"])))
        if abs(own.times[row] - p["time"]) > near:
            continue
        used = True
        xy[row, J[p["joint"]]] = (p["x"] * own.width, p["y"] * own.height)
        if scores is not None:
            scores[row, J[p["joint"]]] = 1.0
    return replace(own, xy=xy, scores=scores, uncorrected=own) if used else pt


def correct_racket(watch: RacketWatch, pt: PlayerTrack, ev: SwingEvents, rackets: list[dict], *,
                   hand: str) -> RacketWatch:
    """The racket's boxes with the corrected ones in place, and the answer they give.

    A box drawn by hand in the frames that decide is taken as the truth: unlike the
    detector's, it can say "low" without the hand being low too.
    """
    if not pt.n:
        return watch
    near = _half_frame(pt.times)
    mine = [r for r in rackets if pt.times[0] - near <= r["time"] <= pt.times[-1] + near]
    if not mine:
        return watch
    size = np.array([pt.width, pt.height] * 2, dtype=float)
    kept = [b for b in watch.boxes if all(abs(b["time"] - r["time"]) > near for r in mine)]
    drawn = [{"time": r["time"], "box": np.array(r["box"]) * size, "score": 1.0}
             for r in mine if r["box"] is not None]
    out = replace(watch, boxes=sorted(kept + drawn, key=lambda b: b["time"]))
    top = ev.backswing_top
    if top is None:
        return out
    first, last = top - max(cfg.RACKET_LOOKS_S) - near, top + near
    if not any(first <= r["time"] <= last for r in mine):
        return out

    def above(b: dict) -> bool | None:
        shoulder, _ = at(pt, f"{hand}_shoulder", b["time"])
        return None if shoulder is None else bool((b["box"][1] + b["box"][3]) / 2 < shoulder[1])

    looks = [b for b in kept if any(abs(b["time"] - (top - back)) <= near + 1e-6
                                    for back in cfg.RACKET_LOOKS_S)]
    by_hand = [above(b) for b in drawn if first <= b["time"] <= last]
    if any(by_hand) or any(above(b) for b in looks):
        return replace(out, status=UP, reason=None)
    if False in by_hand:
        return replace(out, status=LOW, reason=None)
    return replace(out, status="cannot_tell",
                   reason="the racket was not found at the top of the backswing")
