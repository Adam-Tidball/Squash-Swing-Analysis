"""Follow the ball into the racket, to time the hit.

The ball travels on a smooth path until the strings meet it, so the last frame
of that path is the hit, whatever the wrist is doing. Found on online slow-motion
clips (findings/2026-12-23-ball-and-racket.md): the wrist is fastest well before
the hit, and the end of the ball's path lands closer to it.

Each frame is compared with one a little earlier and one a little later, after
lining the backgrounds up. Small round things that differ from both are possible
balls, and there are many wrong ones: shoes, fingers, reflections. What picks out
the ball is that it keeps to a smooth path for a while and ends near the hand.
When no path passes every rule, or two disagree, the answer is "can't tell" and
the caller keeps the wrist's estimate.

Needs OpenCV, which comes with MediaPipe. Without it every answer is "can't tell".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config as cfg
from .ingest import Rendition
from .metrics import at
from .render import frames
from .signal import SignalError, torso_length
from .track import PlayerTrack

SEEN, CANT_TELL = "seen", "cannot_tell"


@dataclass
class BallPath:
    """The ball's path into the hit. ``xy`` is in rendition pixels, one row per time."""

    status: str
    reason: str | None = None
    contact: float | None = None        # real seconds
    times: np.ndarray = field(default_factory=lambda: np.empty(0))
    xy: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))

    def as_dict(self) -> dict:
        d: dict = {"status": self.status}
        if self.reason:
            d["reason"] = self.reason
        if self.status == SEEN:
            d |= {"contact": round(self.contact, 5), "first_seen": round(float(self.times[0]), 5),
                  "last_seen": round(float(self.times[-1]), 5), "frames": int(self.times.size)}
        return d


def cant_tell(reason: str) -> BallPath:
    return BallPath(CANT_TELL, reason)


# ── possible balls in each frame ─────────────────────────────────────────────
def _spots(images: list[np.ndarray], bodies: np.ndarray, height: float, gap: int
           ) -> list[np.ndarray]:
    """Small round moving things in each frame, strongest first, as ``[k, 2]`` pixels.

    ``bodies`` is the player's box per frame (x0, y0, x1, y1): left out when the
    backgrounds are lined up, since the player moves too.
    """
    import cv2

    lab = [cv2.cvtColor(im, cv2.COLOR_RGB2LAB) for im in images]
    orb = cv2.ORB_create(900)
    pad = 0.3 * height
    points = []
    for im, (x0, y0, x1, y1) in zip(lab, bodies, strict=True):
        mask = np.full(im.shape[:2], 255, np.uint8)
        mask[int(max(0, y0 - pad)):int(max(0, y1 + pad / 3)),
             int(max(0, x0 - pad)):int(max(0, x1 + pad))] = 0
        points.append(orb.detectAndCompute(im[:, :, 0], mask))
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, True)

    def lined_up(src: int, dst: int) -> np.ndarray:
        (pa, da), (pb, db) = points[src], points[dst]
        if da is None or db is None:
            return lab[src]
        found = matcher.match(da, db)
        if len(found) <= 10:
            return lab[src]
        move, _ = cv2.estimateAffinePartial2D(
            np.float32([pa[m.queryIdx].pt for m in found]),
            np.float32([pb[m.trainIdx].pt for m in found]), ransacReprojThreshold=1.5)
        # A camera moves a little between these frames; anything more is a bad match.
        if (move is None or abs(np.hypot(move[0, 0], move[1, 0]) - 1) > 0.06
                or np.hypot(move[0, 2], move[1, 2]) > 0.4 * height):
            return lab[src]
        return cv2.warpAffine(lab[src], move, lab[src].shape[1::-1],
                              borderMode=cv2.BORDER_REPLICATE)

    out = []
    square = np.ones((3, 3), np.uint8)
    largest = cfg.BALL_MAX_SIZE * height
    for t, image in enumerate(lab):
        now = image.astype(np.int16)
        diffs = []
        for other in (t - gap, t + gap):
            if not 0 <= other < len(lab):
                continue
            then = lined_up(other, t)
            # How far each pixel is outside its neighbourhood's range in the other
            # frame, so being one pixel out of line does not count as a change.
            lo = cv2.erode(then, square).astype(np.int16)
            hi = cv2.dilate(then, square).astype(np.int16)
            diffs.append(np.maximum(np.maximum(lo - now, now - hi), 0).max(axis=2))
        if not diffs:
            out.append(np.empty((0, 2)))
            continue
        change = cv2.GaussianBlur(np.minimum.reduce(diffs).astype(np.float32), (0, 0), 1.0)
        n, _, stats, centres = cv2.connectedComponentsWithStats(
            (change > cfg.BALL_MIN_CHANGE).astype(np.uint8), connectivity=8)
        spots = []
        for (x, y, w, h, area), centre in zip(stats[1:n], centres[1:n], strict=True):
            if (area < 4 or max(w, h) > largest or area < 0.45 * w * h
                    or max(w, h) > 2.6 * min(w, h)):
                continue
            spots.append((float(change[y:y + h, x:x + w].max()), *centre))
        spots.sort(reverse=True)
        out.append(np.array([s[1:] for s in spots[:cfg.BALL_SPOTS]]).reshape(-1, 2))
    return out


# ── smooth paths through them ────────────────────────────────────────────────
def _paths(spots: list[np.ndarray], height: float, fps: float) -> list[dict[int, int]]:
    """Smooth paths, longest first: ``{frame: which spot}``.

    Each starts from a pair of spots a short time apart that a straight line joins
    through most frames between, then grows both ways along a gentle curve.
    """
    n = len(spots)
    tol = max(1.5, cfg.BALL_PATH_TOL * height)
    slow, fast = (v * height / fps for v in cfg.BALL_SPEED)
    recent = max(6, round(cfg.BALL_CURVE_S * fps))
    shortest = max(6, round(cfg.BALL_MIN_SEEN_S * fps / 2))
    used: set[tuple[int, int]] = set()
    found = []

    def nearest(t: int, where: np.ndarray) -> tuple[int, float]:
        if not len(spots[t]):
            return -1, np.inf
        d = np.hypot(*(spots[t] - where).T)
        return int(d.argmin()), float(d.min())

    def grow(path: dict[int, int], step: int) -> None:
        missed, t = 0, (max(path) if step > 0 else min(path)) + step
        while 0 <= t < n and missed < 3:
            near = sorted(path, key=lambda u: abs(u - t))[:recent]
            xy = np.array([spots[u][path[u]] for u in near])
            degree = 2 if len(near) >= min(10, recent) else 1
            guess = np.polyfit(np.array(near) - t, xy, degree)[-1]
            j, d = nearest(t, guess)
            if d < tol * (1 + 0.4 * missed):
                path[t] = j
                missed = 0
            else:
                missed += 1
            t += step

    for a in range(n):
        for span_s in cfg.BALL_SEED_S:
            span = max(5, round(span_s * fps))
            b = a + span
            if b >= n or not len(spots[a]) or not len(spots[b]):
                continue
            for i, p in enumerate(spots[a]):
                if (a, i) in used:
                    continue
                steps = (spots[b] - p) / span
                size = np.hypot(*steps.T)
                for v in steps[(size > slow) & (size < fast)]:
                    path = {}
                    for t in range(a, b + 1):
                        j, d = nearest(t, p + v * (t - a))
                        if d < 1.5 * tol:
                            path[t] = j
                    if len(path) < 0.8 * (span + 1):
                        continue
                    grow(path, 1)
                    grow(path, -1)
                    if len(path) >= shortest:
                        found.append(path)
                        used |= set(path.items())
    found.sort(key=len, reverse=True)
    kept: list[dict[int, int]] = []
    for path in found:
        if all(len(path.items() & k.items()) < 0.3 * len(path) for k in kept):
            kept.append(path)
    return kept


def _choose(options: list[dict]) -> dict | None:
    """The ball among paths that passed the rules, or None when they disagree.

    A ball and its shadow both make a smooth path. When a second path is nearly as
    long and ends at another time, the one ending clearly nearer the hand wins.
    """
    sure = [o for o in options if np.isfinite(o["reach"])]
    if not sure:
        return None
    best = max(sure, key=lambda o: o["frames"])
    for o in options:
        rival = (o is not best and o["frames"] >= cfg.BALL_RIVAL_SHARE * best["frames"]
                 and abs(o["contact"] - best["contact"]) > cfg.BALL_AGREE_S)
        if not rival:
            continue
        if o["reach"] < best["reach"] - cfg.BALL_NEARER:
            best = o
        elif not o["reach"] > best["reach"] + cfg.BALL_NEARER:      # also when unknown
            return None
    return best


def _with_the_scene(t: np.ndarray, xy: np.ndarray, paths: list) -> bool:
    """Whether several other things move just as this one does, as when a camera turns.

    One other is allowed: the ball's shadow.
    """
    alike = 0
    for other_t, other_xy in paths:
        lo, hi = max(t[0], other_t[0]), min(t[-1], other_t[-1])
        if other_t is t or hi - lo < 0.4 * (t[-1] - t[0]):
            continue
        mine, theirs = (np.array([np.interp(hi, u, p[:, k]) - np.interp(lo, u, p[:, k])
                                  for k in (0, 1)]) for u, p in ((t, xy), (other_t, other_xy)))
        alike += np.hypot(*(mine - theirs)) < cfg.BALL_SCENE_MATCH * np.hypot(*mine)
    return alike >= 2


# ── one swing ────────────────────────────────────────────────────────────────
def _body(pt: PlayerTrack, lo: float, hi: float) -> np.ndarray | None:
    """The player's box per posed frame in the span (x0, y0, x1, y1 pixels), gaps filled."""
    rows = np.flatnonzero((pt.times >= lo) & (pt.times <= hi))
    boxes = pt.boxes[rows] * [pt.width, pt.height, pt.width, pt.height]
    seen = np.isfinite(boxes[:, 0])
    if seen.sum() < 2:
        return None
    boxes = np.column_stack([np.interp(pt.times[rows], pt.times[rows][seen], boxes[seen, k])
                             for k in range(4)])
    boxes[:, 2:] += boxes[:, :2]
    return np.column_stack([pt.times[rows], boxes])


def follow(rendition: Rendition, pt: PlayerTrack, *, peak: float, hand: str) -> BallPath:
    """Follow the ball into the hit whose wrist speed peaks at ``peak`` (real seconds)."""
    try:
        import cv2
    except ImportError:
        return cant_tell("OpenCV is not installed")
    all_times = np.asarray(rendition.real_times)
    if all_times.size < 2:
        return cant_tell("no frames")
    fps = 1 / float(np.median(np.diff(all_times)))
    if fps < cfg.BALL_MIN_FPS:
        return cant_tell(f"needs slow motion ({cfg.BALL_MIN_FPS:.0f} fps or more, "
                         f"this is {fps:.0f})")
    lo, hi = peak - cfg.BALL_BEFORE_S, peak + cfg.BALL_AFTER_S
    body = _body(pt, lo, hi)
    if body is None:
        return cant_tell("the player is not seen around the hit")
    rows = np.flatnonzero((all_times >= lo) & (all_times <= hi))
    times = all_times[rows]
    boxes = np.column_stack([np.interp(times, body[:, 0], body[:, k]) for k in range(1, 5)])
    tall = float(np.median(boxes[:, 3] - boxes[:, 1]))
    if tall <= 0:
        return cant_tell("the player is not seen around the hit")
    cx = float(np.median(boxes[:, 0] + boxes[:, 2])) / 2
    cy = float(np.median(boxes[:, 1] + boxes[:, 3])) / 2
    x0, x1 = int(max(0, cx - 1.5 * tall)), int(min(rendition.width, cx + 1.5 * tall))
    y0, y1 = int(max(0, cy - 0.9 * tall)), int(min(rendition.height, cy + 0.8 * tall))
    scale = min(1.0, cfg.BALL_PLAYER_HEIGHT / tall)
    wanted, images = set(rows.tolist()), []
    for j, frame in enumerate(frames(rendition.path)):
        if j > rows[-1]:
            break
        if j in wanted:
            images.append(cv2.resize(frame[y0:y1, x0:x1], None, fx=scale, fy=scale,
                                     interpolation=cv2.INTER_AREA))
    if len(images) != rows.size:
        return cant_tell("the video is shorter than its frame times")

    height = tall * scale
    corner = np.array([x0, y0])
    spots = _spots(images, (boxes - np.tile(corner, 2)) * scale, height,
                   max(2, round(cfg.BALL_GAP_S * fps)))
    try:
        torso_length(pt.xy)
    except SignalError:
        return cant_tell("the player is not seen around the hit")
    options, why = [], "no smooth path into the hit was found"
    paths = []
    for path in _paths(spots, height, fps):
        t = np.array(sorted(path))
        paths.append((t, np.array([spots[u][path[u]] for u in t]) / scale + corner))
    for t, xy in paths:
        reject = _reject(t, xy, times, tall, fps, pt, hand, peak)
        if not isinstance(reject, str) and _with_the_scene(t, xy, paths):
            reject = "the camera was moving"
        if isinstance(reject, str):
            why = reject if not options and why.startswith("no smooth") else why
            continue
        options.append({"frames": t.size, "reach": reject, "times": times[t], "xy": xy,
                        "contact": float(times[t[-1]]) + 0.5 / fps})
    best = _choose(options)
    if best is None:
        if options and not any(np.isfinite(o["reach"]) for o in options):
            why = "the hitting hand is not seen at the hit"
        elif options:
            why = "two paths end at different times"
        return cant_tell(why)
    return BallPath(SEEN, contact=best["contact"], times=best["times"], xy=best["xy"])


def _reject(t: np.ndarray, xy: np.ndarray, times: np.ndarray, tall: float, fps: float,
            pt: PlayerTrack, hand: str, peak: float) -> str | float:
    """Why a path is not the ball coming in, or how far from the hand it ends (torsos).

    NaN when the hand is hidden then, so the path can be neither trusted nor ruled out.
    """
    if t.size < max(6, cfg.BALL_MIN_SEEN_S * fps):
        return "the ball was seen too briefly"
    if t[-1] >= times.size - 3:
        return "the ball's path does not end at a hit"
    speed = np.hypot(*(xy[-1] - xy[0])) / (times[t[-1]] - times[t[0]]) / tall
    if speed < cfg.BALL_SPEED[0]:
        return "nothing moving like a ball was found"
    miss = np.column_stack([np.polyval(np.polyfit(t - t[0], xy[:, k], 2), t - t[0]) - xy[:, k]
                            for k in (0, 1)])
    if np.sqrt((miss ** 2).sum(axis=1).mean()) > cfg.BALL_SMOOTH * tall:
        return "nothing moving like a ball was found"
    contact = times[t[-1]] + 0.5 / fps
    if not cfg.BALL_FROM_PEAK_S[0] <= contact - peak <= cfg.BALL_FROM_PEAK_S[1]:
        return "the ball's path ends too far from the swing"
    unit = torso_length(pt.xy)
    first, last = (at(pt, f"{hand}_wrist", times[t[k]]) for k in (0, -1))
    if last[0] is None or last[1] < cfg.BALL_HAND_SCORE:
        return np.nan
    reach = float(np.hypot(*(xy[-1] - last[0]))) / unit
    if reach > cfg.BALL_REACH:
        return "the ball's path ends too far from the hand"
    if first[0] is not None:
        nearer = float(np.hypot(*(xy[0] - first[0]))) / unit - reach
        if (nearer < cfg.BALL_COMES_IN
                or nearer / (times[t[-1]] - times[t[0]]) < cfg.BALL_CLOSING):
            return "nothing coming towards the hand was found"
    return reach
