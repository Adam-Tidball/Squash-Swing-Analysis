"""Follow the ball and the racket through each swing, and use what they show.

``swing.ball`` and ``swing.racket`` each look at one swing. This runs them over
all of them, keeps their answers beside the cached poses (analyzing again with
marked hits should not cost minutes), and times the hit by the ball when it was
followed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import ball, racket
from . import config as cfg
from .ball import BallPath
from .events import SwingEvents, label_events
from .ingest import Rendition
from .racket import RacketWatch
from .track import PlayerTrack

# Bump when the code in ball.py or racket.py changes what they answer.
FOLLOW_VERSION = 1


def _key(kind: str, rendition: Rendition, pt: PlayerTrack, **asked) -> str:
    """Everything an answer depends on: the frames, the poses, the settings, the question."""
    h = hashlib.sha256()
    settings = {k: str(v) for k, v in vars(cfg).items() if k.startswith(f"{kind.upper()}_")}
    h.update(json.dumps([FOLLOW_VERSION, kind, rendition.path.name, settings, asked],
                        sort_keys=True, default=str).encode())
    for a in (pt.times, pt.xy, pt.boxes, pt.scores):
        if a is not None:
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:20]


def _cached(path: Path, reuse: bool, load: Callable, make: Callable):
    if reuse and path.is_file():
        return load(json.loads(path.read_text()))
    got = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vars(got), default=lambda a: np.asarray(a).tolist()))
    return got


def _load_ball(blob: dict) -> BallPath:
    blob["times"], blob["xy"] = np.array(blob["times"]), np.array(blob["xy"]).reshape(-1, 2)
    return BallPath(**blob)


def _load_racket(blob: dict) -> RacketWatch:
    for b in blob["boxes"]:
        b["box"] = np.array(b["box"])
    return RacketWatch(**blob)


def _swings(windows: list, events: dict, tracks: dict) -> list[tuple]:
    return [(i, w.rendition, tracks[i], events[i]) for w in windows for i in w.members
            if isinstance(events.get(i), SwingEvents) and i in tracks]


def follow_balls(windows: list, events: dict, tracks: dict[int, PlayerTrack], *, hand: str,
                 cache_dir: Path = cfg.CACHE_DIR, reuse: bool = True) -> dict[int, BallPath]:
    """The ball's path into each labelled swing's hit, by candidate index."""
    def one(job):
        i, rendition, pt, ev = job
        key = _key("ball", rendition, pt, peak=ev.contact, hand=hand)
        return i, _cached(Path(cache_dir) / "follow" / f"ball.{key}.json", reuse, _load_ball,
                          lambda: ball.follow(rendition, pt, peak=ev.contact, hand=hand))

    # Two at once: each holds its swing's frames in memory.
    with ThreadPoolExecutor(max_workers=2) as pool:
        return dict(pool.map(one, _swings(windows, events, tracks)))


def time_by_ball(events: dict, tracks: dict[int, PlayerTrack], balls: dict[int, BallPath], *,
                 hand: str, min_score: float | None) -> None:
    """Move each contact to the end of the ball's path, in place, where there is one.

    The wrist's estimate stays in ``detected_contact``.
    """
    for i, path in balls.items():
        if path.status != ball.SEEN:
            continue
        ev = events[i]
        wrist = ev.contact
        if (abs(path.contact - wrist) > cfg.HIT_PEAK_S
                or (ev.backswing_top is not None and path.contact <= ev.backswing_top)):
            ev = label_events(tracks[i], hand=hand, near=wrist, min_score=min_score,
                              hit=path.contact)
        if ev.end is not None and ev.end <= path.contact:
            ev = replace(ev, end=None, flags=[*ev.flags, "end not found: the wrist seemed to "
                                              "stop before the hit"])
        events[i] = replace(ev, contact=path.contact, contact_source="ball_path",
                            detected_contact=wrist)


def watch_rackets(windows: list, events: dict, tracks: dict[int, PlayerTrack], *, hand: str,
                  finder, cache_dir: Path = cfg.CACHE_DIR, reuse: bool = True
                  ) -> dict[int, RacketWatch]:
    """The racket through each labelled swing's backswing, by candidate index."""
    out = {}
    for i, rendition, pt, ev in _swings(windows, events, tracks):
        key = _key("racket", rendition, pt, top=ev.backswing_top, contact=ev.contact, hand=hand)
        out[i] = _cached(Path(cache_dir) / "follow" / f"racket.{key}.json", reuse, _load_racket,
                         lambda r=rendition, p=pt, e=ev: racket.watch(r, p, e, hand=hand,
                                                                      finder=finder))
    return out
