"""Find the racket in the backswing, to see whether it was prepared high.

The wrist alone can't tell: a cocked wrist holds the racket up from a low hand. A
general object detector finds the racket in most backswing frames, and loses it
in the fast frames before the hit, so nothing here is measured at the hit.

The answer is one of three, and it is an observation to check by eye, not a
rubric verdict:

* ``up``: the racket was above the hitting shoulder in at least one look.
* ``low``: it was found, never above the shoulder, and the hand was low as well.
* ``cannot_tell``: anything else, including not finding it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import config as cfg
from .download import fetch
from .events import SwingEvents
from .ingest import Rendition
from .metrics import at
from .render import frames
from .signal import SignalError, torso_length
from .track import PlayerTrack

UP, LOW, CANT_TELL = "up", "low", "cannot_tell"


@dataclass
class RacketWatch:
    status: str
    reason: str | None = None
    boxes: list[dict] = field(default_factory=list)     # {"time", "box", "score"}, box x0 y0 x1 y1
    looked: list[float] = field(default_factory=list)   # every time it was looked for

    def as_dict(self) -> dict:
        d: dict = {"status": self.status}
        if self.reason:
            d["reason"] = self.reason
        return d | {"looks": len(self.looked), "found": len(self.boxes)}


class RacketFinder:
    """The detector: rackets in one square crop, as pixel boxes with scores."""

    def __init__(self, model=cfg.RACKET_MODEL):
        self.model = model
        self.session = None

    def check_ready(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError('onnxruntime is not installed: run pip install -e "squash[local]" '
                               "again from the repo folder") from exc
        if not self.model.is_file():
            fetch(cfg.RACKET_MODEL_URL, cfg.RACKET_MODEL_SHA256, self.model,
                  what="racket model", size="79 MB")
        self.session = ort.InferenceSession(str(self.model), providers=["CPUExecutionProvider"])

    def __call__(self, crop: Image.Image) -> list[tuple[np.ndarray, float]]:
        if self.session is None:
            self.check_ready()
        x = np.asarray(crop.resize((640, 640)), np.float32).transpose(2, 0, 1)[None] / 255
        out = self.session.run(None, {self.session.get_inputs()[0].name: x})
        logits = next(o for o in out if o.shape[-1] == 80)[0]
        centred = next(o for o in out if o.shape[-1] == 4)[0] * crop.width
        scores = 1 / (1 + np.exp(-logits[:, cfg.RACKET_CLASS]))
        half = centred[:, 2:] / 2
        boxes = np.hstack([centred[:, :2] - half, centred[:, :2] + half])
        return [(boxes[i], float(scores[i])) for i in np.argsort(-scores)
                if scores[i] >= cfg.RACKET_MIN_SCORE]


def _held(found: list, wrist: np.ndarray, unit: float) -> tuple[np.ndarray, float] | None:
    """The surest racket within reach of the hitting wrist: others hold rackets too."""
    for box, score in found:
        gap = np.maximum(np.maximum(box[:2] - wrist, wrist - box[2:]), 0)
        if np.hypot(*gap) <= cfg.RACKET_FROM_WRIST * unit:
            return box, score
    return None


def _crop(frame: np.ndarray, box: np.ndarray) -> tuple[Image.Image, np.ndarray]:
    """A square round the player with room for the racket, and its corner in pixels."""
    x, y, w, h = box
    r = 0.85 * max(w, h)
    x0, y0 = int(x + w / 2 - r), int(y + h / 2 - r)
    side = max(1, int(2 * r))
    return Image.fromarray(frame).crop((x0, y0, x0 + side, y0 + side)), np.array([x0, y0])


def watch(rendition: Rendition, pt: PlayerTrack, ev: SwingEvents, *, hand: str,
          finder) -> RacketWatch:
    """Look for the racket through one backswing."""
    top = ev.backswing_top
    if top is None:
        return RacketWatch(CANT_TELL, "the top of the backswing was not found")
    try:
        unit = torso_length(pt.xy)
    except SignalError:
        return RacketWatch(CANT_TELL, "the player is not seen well enough")
    drawn = np.arange(top - cfg.RACKET_DRAW_BEFORE_S, ev.contact, cfg.RACKET_DRAW_EVERY_S)
    all_times = np.asarray(rendition.real_times)

    def row(t: float) -> int:
        return int(np.argmin(np.abs(all_times - t)))

    deciding = {row(top - back) for back in cfg.RACKET_LOOKS_S if top - back >= all_times[0]}
    wanted = deciding | {row(t) for t in drawn if t >= all_times[0]}
    size = np.array([pt.width, pt.height] * 2)
    out = RacketWatch(CANT_TELL)
    above, judged = [], 0
    for j, frame in enumerate(frames(rendition.path)):
        if j > max(wanted):
            break
        if j not in wanted:
            continue
        t = float(all_times[j])
        box, (wrist, _) = pt.box_at(t), at(pt, f"{hand}_wrist", t)
        if box is None or wrist is None:
            continue
        crop, corner = _crop(frame, np.array(box) * size)
        out.looked.append(t)
        held = _held(finder(crop), wrist - corner, unit)
        if held is None:
            continue
        found = held[0] + np.tile(corner, 2)
        out.boxes.append({"time": t, "box": found, "score": held[1]})
        shoulder, _ = at(pt, f"{hand}_shoulder", t)
        if j in deciding and shoulder is not None:
            judged += 1
            above.append((found[1] + found[3]) / 2 < shoulder[1])
    if any(above):
        out.status = UP
        return out
    if not judged:
        out.reason = "the racket was not found at the top of the backswing"
        return out
    (wrist, _), (shoulder, _) = (at(pt, f"{hand}_{j}", top) for j in ("wrist", "shoulder"))
    if wrist is None or shoulder is None:
        out.reason = "the hitting arm is not seen at the top of the backswing"
    elif (wrist[1] - shoulder[1]) / unit > cfg.RACKET_WRIST_LOW:
        out.status = LOW
    else:
        out.reason = "the racket looked low, but the hand was up"
    return out
