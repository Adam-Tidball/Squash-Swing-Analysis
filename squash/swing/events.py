"""Swing events from the fine pass (FR-8): start, backswing top, contact, end.

Contact is peak hitting-wrist speed (the RFP's contact proxy), refined to a
sub-frame time by a parabola fit, unless the ball could be followed into the
hit (``swing.follow``) or a manual override file names a contact within
``OVERRIDE_TOLERANCE_S``. End is where wrist speed falls
below a share of the swing's peak after contact. Start is where the
backswing's movement begins (see ``swing_start``), and the backswing top is
the highest wrist between start and contact. Each event is in real seconds,
with the rule that produced it, so a swing can be checked frame by frame
against the video.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import config as cfg
from .detect import refine_contact
from .signal import gate, peak_time, seen_share
from .track import PlayerTrack
from .upstream.skeleton import INDEX as J


@dataclass
class SwingEvents:
    start: float | None
    backswing_top: float | None
    contact: float
    end: float | None
    peak_speed: float                   # torso lengths/s at contact (full rate)
    contact_argmax: float | None = None     # fastest frame, before the peak fit
    contact_source: str = "wrist_peak"  # wrist_peak | ball_path | manual
    detected_contact: float | None = None   # the estimate that ball_path or manual replaced
    flags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = asdict(self)
        for k in ("start", "backswing_top", "contact", "contact_argmax", "end",
                  "detected_contact"):
            if d[k] is not None:
                d[k] = round(d[k], 5)
        d["peak_speed"] = round(self.peak_speed, 3)
        if self.start is not None and self.end is not None:
            d["duration_ms"] = round((self.end - self.start) * 1000, 1)
        return d


def _cross(speed: np.ndarray, rows: range, level: float) -> int | None:
    """First row along ``rows`` where speed is below ``level`` (or unseen)."""
    for i in rows:
        if not np.isfinite(speed[i]) or speed[i] < level:
            return i
    return None


def swing_start(speed: np.ndarray, c: int, level: float) -> int | None:
    """Start of the backswing, walking back from contact ``c``.

    Going back from contact, speed first falls at the top of the backswing,
    where the arm turns round; before that the backswing itself moves fast
    again; before *that* the player was still. The start is where that
    earlier stillness ends. With no distinct backswing movement, the
    turnaround itself is the start.
    """
    top = _cross(speed, range(c, -1, -1), level)
    if top is None:
        return None
    moving = next((i for i in range(top, -1, -1)
                   if np.isfinite(speed[i]) and speed[i] >= level), None)
    if moving is None:
        return top
    return _cross(speed, range(moving, -1, -1), level)


def label_events(pt: PlayerTrack, *, hand: str, near: float,
                 min_score: float | None = None, hit: float | None = None) -> SwingEvents:
    """Events for the swing whose coarse peak was at ``near`` (real seconds).

    With ``hit``, a contact marked by hand, the other events are found around it.
    """
    c, speed, _ = refine_contact(pt, hand=hand, near=near, min_score=min_score)
    t = pt.times
    if hit is not None:
        c = int(np.argmin(np.abs(t - hit)))
        around = speed[np.abs(t - hit) <= cfg.HIT_PEAK_S]
        peak = float(np.nanmax(around)) if np.isfinite(around).any() else float(speed[c])
    else:
        peak = float(speed[c])
    flags: list[str] = []
    s = swing_start(speed, c, cfg.START_REL_SPEED * peak)
    e = _cross(speed, range(c, t.size), cfg.END_REL_SPEED * peak)
    if s is None:
        flags.append("start not found in the window (swing began before it)")
    if e is None:
        flags.append("end not found in the window (swing ran past it)")
    start = float(t[s]) if s is not None else None
    end = float(t[e]) if e is not None else None

    gated = gate(pt.xy, pt.scores, min_score)
    wy = gated[:, J[f"{hand}_wrist"], 1]          # image y: up is smaller
    lo = s if s is not None else 0
    seg = wy[lo:c + 1]
    top = float(t[lo + int(np.nanargmin(seg))]) if np.isfinite(seg).any() else None

    seen = seen_share(gated, f"{hand}_wrist", t,
                      start if start is not None else t[0], end if end is not None else t[-1])
    if seen < cfg.MIN_SEEN_SHARE:
        flags.append(f"low confidence: wrist seen in {seen:.0%} of the swing")
    return SwingEvents(start=start, backswing_top=top,
                       contact=peak_time(speed, t, c, cfg.PEAK_FIT_S) if hit is None else hit,
                       contact_argmax=float(t[c]), end=end, peak_speed=peak, flags=flags)


# ── manual contact overrides ─────────────────────────────────────────────────
def load_overrides(path: Path) -> list[float | tuple[float, float]]:
    """Contact times (real seconds) from a JSON file.

    Either ``{"contacts": [12.345, ...]}`` or ``{"contacts": [{"time": 12.345}]}``;
    frame numbers work with a top-level ``"fps"``: ``[{"frame": 2963}]``.
    A ``labels.json`` from the labelling page works too: each marked hit comes
    back as ``(hit, the contact it replaces)``, so it finds its swing however
    far off the detected contact was.
    """
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    if "contacts" not in blob and "swings" in blob:
        hits = [(float(s["hit"]), float(s["contact"])) for s in blob["swings"] if s.get("hit") is not None]
        if not hits and not (blob.get("points") or blob.get("rackets")):
            raise ValueError(f"{path}: no swing has its hit marked")
        return sorted(hits)
    fps = blob.get("fps")
    out = []
    for item in blob.get("contacts", []):
        if isinstance(item, (int, float)):
            out.append(float(item))
        elif "time" in item:
            out.append(float(item["time"]))
        elif "frame" in item and fps:
            out.append(float(item["frame"]) / float(fps))
        else:
            raise ValueError(f"{path}: contact entry {item!r} needs a time, or a frame and fps")
    return sorted(out)


def apply_overrides(events: list[SwingEvents | None], overrides: list,
                    tolerance: float = cfg.OVERRIDE_TOLERANCE_S) -> list[float]:
    """Replace detected contacts with manual ones, in place. Returns unused overrides."""
    unused = []
    for item in overrides:
        o, near = item if isinstance(item, tuple) else (item, item)

        def gap(ev, near=near, o=o):
            # Labels made on a run that already used marked hits name the hit itself.
            found = ev.detected_contact if ev.contact_source == "manual" else ev.contact
            return min(abs(found - near), abs(found - o))

        best = min((ev for ev in events if ev is not None), key=gap, default=None)
        if best is None or gap(best) > tolerance:
            unused.append(o)
            continue
        if best.contact_source != "manual":
            best.detected_contact = best.contact
        best.contact, best.contact_source = o, "manual"
    return unused
