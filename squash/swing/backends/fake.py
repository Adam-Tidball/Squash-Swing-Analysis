"""Synthetic poses: a side-on player who swings at fixed real-time instants.

For tests and offline runs only. Nothing it returns is evidence about squash.
The arm traces a circle *in pixels*: coordinates are normalized per axis, so
the arc is narrowed by the frame's aspect ratio. A circle in normalized units
is an ellipse on screen, and its speed peak moves off the middle of the swing.
"""

from __future__ import annotations

import numpy as np

from ..ingest import Rendition
from ..upstream.skeleton import KPT_NAMES

BODY = {
    "nose": (0.50, 0.20), "left_eye": (0.51, 0.19), "right_eye": (0.49, 0.19),
    "left_ear": (0.52, 0.20), "right_ear": (0.48, 0.20),
    "left_shoulder": (0.53, 0.30), "right_shoulder": (0.47, 0.30),
    "left_hip": (0.52, 0.52), "right_hip": (0.48, 0.52),
    "left_knee": (0.56, 0.68), "right_knee": (0.44, 0.68),
    "left_ankle": (0.58, 0.85), "right_ankle": (0.42, 0.85),
}


def pose_at(t: float, *, hand: str, swings: tuple[float, ...], aspect: float,
            walks: tuple[tuple[float, float, float], ...] = (),
            pickups: tuple[float, ...] = (),
            rng: np.random.Generator | None = None, noise: float = 0.0) -> list[list[float]]:
    """COCO-17 normalized keypoints at time ``t`` (same clock as ``swings``).

    ``walks`` are ``(start, end, speed)`` spans where the whole body moves
    sideways at ``speed`` (frame widths per second); keep them inside the frame.
    ``pickups`` are times when the hitting hand scoops down to the floor and back.
    """
    k = dict(BODY)
    # The swing in progress: the latest one whose backswing has begun. (The
    # nearest swing would hand over half-way through a recovery, and the arm
    # would jump.)
    started = [s for s in swings if s - 0.6 <= t]
    d = t - max(started) if started else -1e9
    if d < -0.6:
        phase = -1.0                                # ready: racket up and back
    elif d <= 0.6:
        phase = float(np.tanh(d * 12))              # -1 backswing .. +1 follow-through
    elif d <= 1.6:
        x = d - 0.6                                 # 1 s smooth recovery, far slower than a hit
        phase = 1.0 - 2.0 * (3 * x * x - 2 * x ** 3)
    else:
        phase = -1.0                                # ready (swings < 2.2 s apart cut recovery)
    sx, sy = k[f"{hand}_shoulder"]
    ang = np.pi * (0.8 + 0.7 * (phase + 1))         # high behind, down at contact, high in front
    k[f"{hand}_elbow"] = (sx + 0.08 * np.cos(ang) / aspect, sy - 0.08 * np.sin(ang))
    k[f"{hand}_wrist"] = (sx + 0.16 * np.cos(ang) / aspect, sy - 0.16 * np.sin(ang))
    for p in pickups:                               # scoop: wrist to the floor and back
        dip = float(np.exp(-((t - p) / 0.15) ** 2))
        if dip > 1e-3:
            wx, wy = k[f"{hand}_wrist"]
            floor = k[f"{hand}_ankle"][1] - 0.02
            k[f"{hand}_wrist"] = (wx, wy + dip * (floor - wy))
            ex, ey = k[f"{hand}_elbow"]
            k[f"{hand}_elbow"] = (ex, ey + dip * (floor - 0.1 - ey))
    other = "left" if hand == "right" else "right"
    ox, oy = k[f"{other}_shoulder"]
    k[f"{other}_elbow"], k[f"{other}_wrist"] = (ox + 0.03, oy + 0.10), (ox + 0.06, oy + 0.18)
    shift = 0.0
    for start, end, speed in walks:
        if start <= t:
            shift += speed * (min(t, end) - start)
    jitter = (lambda: rng.normal(0, noise)) if (rng is not None and noise) else (lambda: 0.0)
    return [[round(float(x + shift + jitter()), 4), round(float(y + jitter()), 4)]
            for x, y in (k[name] for name in KPT_NAMES)]


def box_around(kpts: list[list[float]], pad: float = 0.05) -> list[float]:
    """A normalized box around the keypoints, padded like a detector's."""
    xs, ys = [p[0] for p in kpts], [p[1] for p in kpts]
    x0, y0 = max(0.0, min(xs) - pad), max(0.0, min(ys) - pad)
    x1, y1 = min(1.0, max(xs) + pad), min(1.0, max(ys) + pad)
    return [round(x0, 4), round(y0, 4), round(x1 - x0, 4), round(y1 - y0, 4)]


class FakePose:
    """Swings at ``swings``: real seconds into the *source* clip.

    Uses each rendition frame's real time, so a swing lands where it was
    asked for whatever the chunking, sampling rate or retiming.
    """

    name = "fake"

    def __init__(self, *, hand: str = "right", swings: tuple[float, ...] = (1.0,),
                 walks: tuple[tuple[float, float, float], ...] = (),
                 pickups: tuple[float, ...] = (), billable: bool = False,
                 second_person: bool = False, noise: float = 0.0015, seed: int = 0):
        self.hand, self.swings, self.billable = hand, tuple(swings), billable
        self.walks, self.pickups = tuple(walks), tuple(pickups)
        self.second_person, self.noise, self.seed = second_person, noise, seed
        self.calls = 0

    def describe(self) -> dict:
        return {"backend": self.name, "hand": self.hand, "swings": list(self.swings),
                "walks": [list(w) for w in self.walks], "pickups": list(self.pickups),
                "second_person": self.second_person, "noise": self.noise, "seed": self.seed}

    def check_ready(self) -> None:
        pass

    def estimate(self, rendition: Rendition) -> tuple[dict, dict | None]:
        self.calls += 1
        aspect = rendition.width / rendition.height
        rng = np.random.default_rng(self.seed)
        items = []
        for i, t in enumerate(rendition.real_times):
            kpts = pose_at(float(t), hand=self.hand, swings=self.swings, aspect=aspect,
                           walks=self.walks, pickups=self.pickups, rng=rng, noise=self.noise)
            items.append({"frame_id": i, "track_id": 0, "bbox_xywh": box_around(kpts),
                          "kpts_xy": kpts, "kpts_scores": [0.95] * 17})
            if self.second_person:
                still = pose_at(float(t), hand=self.hand, swings=(), aspect=aspect)
                shifted = [[min(0.99, x + 0.35), y] for x, y in still]
                items.append({"frame_id": i, "track_id": 1,
                              "bbox_xywh": [0.75, 0.20, 0.15, 0.60],
                              "kpts_xy": shifted, "kpts_scores": [0.9] * 17})
        frames = [{"frame_id": i} for i in range(rendition.n_frames)]
        payload = {"content": {"object": "vid.pose.kpts", "kpts_labels": KPT_NAMES,
                               "frames": frames, "items": items}}
        return payload, {"fake": True}
