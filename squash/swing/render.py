"""Annotated video, per-swing clips and the contact sheet (M3 outputs).

Frames are decoded and encoded through ffmpeg pipes and drawn with Pillow,
so the package needs no OpenCV (see DECISIONS). Everything is drawn from the
poses and events already computed; nothing here measures anything.

* ``<clip>_annotated.mp4``: the coarse pass at real speed, with the locked
  player's skeleton, the hitting-wrist trail, swing markers and a text panel.
* ``swings/NN.mp4``: each swing's full-rate window, slowed to
  ``CLIP_PLAYBACK_FPS``, with the contact frame marked.
* ``contact_sheet.png``: every swing's contact frame, cropped to the player.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config as cfg
from .events import SwingEvents
from .ingest import Rendition
from .timing import video_stream
from .track import PlayerTrack
from .upstream.skeleton import INDEX as J

EDGES = [("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
         ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
         ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
         ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
         ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
         ("right_hip", "right_knee"), ("right_knee", "right_ankle")]
BODY_COLOR = (90, 220, 140)
ARM_COLOR = (255, 150, 40)          # the hitting arm
TRAIL_COLOR = (255, 210, 60)
CONTACT_COLOR = (255, 70, 70)
BALL_COLOR = (60, 220, 255)
RACKET_COLOR = (230, 90, 255)
TEXT_COLOR = (255, 255, 255)
PANEL_COLOR = (0, 0, 0)


def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                       # Pillow without FreeType sizing
        return ImageFont.load_default()


# ── ffmpeg pipes ─────────────────────────────────────────────────────────────
def frames(path: Path) -> Iterator[np.ndarray]:
    """Decode every frame of ``path`` as RGB arrays, in decode order."""
    stream = video_stream(path)
    w, h = int(stream["width"]), int(stream["height"])
    proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", str(path),
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    size = w * h * 3
    finished = False
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                finished = True
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        if not finished:                    # the caller stopped early: no broken-pipe noise
            proc.kill()
        proc.stdout.close()
        err = proc.stderr.read().decode(errors="replace")
        proc.stderr.close()
        if proc.wait() != 0 and finished:
            raise RuntimeError(f"ffmpeg decode of {Path(path).name} failed: {err[-1000:]}")


class Writer:
    """An H.264 encoder fed RGB frames. Odd sizes are padded to even."""

    def __init__(self, path: Path, width: int, height: int, fps: float,
                 keyframe_every: int | None = None):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.size = (width, height)
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-",
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "fast",
             "-crf", "20", *(["-g", str(keyframe_every)] if keyframe_every else []), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, img: Image.Image) -> None:
        if img.size != self.size:
            raise ValueError(f"frame is {img.size}, the video is {self.size}")
        self.proc.stdin.write(np.asarray(img.convert("RGB"), dtype=np.uint8).tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg encode failed: {err[-1500:]}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ── drawing ──────────────────────────────────────────────────────────────────
def draw_player(draw: ImageDraw.ImageDraw, xy: np.ndarray, *, hand: str, scale: float = 1.0,
                offset: tuple[float, float] = (0, 0), width: int = 3) -> None:
    """The locked player's skeleton; the hitting arm in its own colour."""
    def p(name):
        v = xy[J[name]]
        if not np.isfinite(v).all():
            return None
        return ((v[0] - offset[0]) * scale, (v[1] - offset[1]) * scale)
    for a, b in EDGES:
        pa, pb = p(a), p(b)
        if pa and pb:
            arm = a.startswith(hand) and ("elbow" in a or "elbow" in b or "wrist" in b)
            draw.line([pa, pb], fill=ARM_COLOR if arm else BODY_COLOR, width=width)
    for name in J:
        q = p(name)
        if q and not name.endswith(("eye", "ear")) and name != "nose":
            r = width + 1
            draw.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=TEXT_COLOR)


def draw_trail(draw: ImageDraw.ImageDraw, pts: np.ndarray, width: int = 4) -> None:
    pts = [tuple(p) for p in pts if np.isfinite(p).all()]
    if len(pts) > 1:
        draw.line(pts, fill=TRAIL_COLOR, width=width)


PANEL_ROWS = 2


def panel(img: Image.Image, lines: list[str], *, size: int, rows: int = PANEL_ROWS
          ) -> Image.Image:
    """The frame with a text band underneath (the "live metrics panel").

    The band is always ``rows`` lines tall: every frame of a video must be the
    same size, whatever it says.
    """
    f = font(size)
    lines = lines[:rows]
    band = int(size * 1.4 * rows + size)
    out = Image.new("RGB", (img.width, img.height + band), PANEL_COLOR)
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    for k, line in enumerate(lines):
        d.text((size, img.height + size // 2 + k * int(size * 1.4)), line,
               fill=TEXT_COLOR, font=f)
    return out


def _fmt(metrics: dict | None, name: str, fmt: str) -> str:
    m = (metrics or {}).get(name) or {}
    v = m.get("value")
    if v is None or isinstance(v, (dict, list)):
        return "—"
    return fmt.format(v) + ("*" if m.get("low_confidence") else "")


def metric_line(metrics: dict | None) -> str:
    return (f"elbow {_fmt(metrics, 'elbow_angle_at_contact', '{:.0f}°')}   "
            f"front knee {_fmt(metrics, 'front_knee_angle_at_contact', '{:.0f}°')}   "
            f"trunk {_fmt(metrics, 'trunk_lean_at_contact', '{:.0f}°')}   "
            f"wrist {_fmt(metrics, 'peak_wrist_speed', '{:.1f}')} torso/s")


def is_guess(events: dict) -> bool:
    """Whether the hit was only estimated from the wrist, which runs early."""
    return events.get("contact_source", "wrist_peak") == "wrist_peak"


def hit_word(events: dict) -> str:
    return "hit (guess)" if is_guess(events) else "hit"


def row_for(pt: PlayerTrack, t: float) -> int | None:
    """The pose row for a frame at real time ``t``, or None if it wasn't posed.

    Frames are matched to poses by time, never by position: a pose response
    can skip frames, and positional matching would shift every later skeleton.
    """
    if not pt.n:
        return None
    i = int(np.argmin(np.abs(pt.times - t)))
    return i if abs(pt.times[i] - t) < 1e-6 else None


# ── outputs ──────────────────────────────────────────────────────────────────
def annotated_video(renditions: list[Rendition], pt: PlayerTrack, swings: list[dict],
                    out: Path, *, hand: str, fps: float) -> int:
    """The coarse pass at real speed with skeleton, trail and swing markers.

    ``pt`` holds the coarse player track, frame for frame with the renditions
    in order; ``swings`` are swings.json entries. Returns frames written.
    """
    accepted = [s for s in swings if s["candidate"]["status"] != "rejected" and s.get("events")]
    size = max(14, pt.height // 40)
    writer = None
    k = 0
    for r in renditions:
        for j, frame in enumerate(frames(r.path)):
            if j >= r.n_frames:
                break
            t = float(r.real_times[j])
            img = Image.fromarray(frame)
            d = ImageDraw.Draw(img)
            trail = (pt.times >= t - cfg.TRAIL_S) & (pt.times <= t)
            draw_trail(d, pt.xy[trail, J[f"{hand}_wrist"]])
            row = row_for(pt, t)
            if row is not None:
                draw_player(d, pt.xy[row], hand=hand, width=max(2, pt.height // 300))
            done = [s for s in accepted if s["events"]["contact"] <= t]
            near = [s for s in accepted if abs(s["events"]["contact"] - t) <= 0.3]
            lines = [f"t {t:6.2f} s   swings so far {len(done)}"]
            if near:
                s = near[0]
                lines.append(f"swing #{s['id']} {hit_word(s['events'])} {s['events']['contact']:.3f} s   "
                             + metric_line(s.get("metrics")))
                d.rectangle([2, 2, img.width - 3, img.height - 3], outline=CONTACT_COLOR,
                            width=max(3, pt.height // 200))
            elif done:
                lines.append(f"last swing #{done[-1]['id']}: "
                             + metric_line(done[-1].get("metrics")))
            framed = panel(img, lines, size=size)
            if writer is None:
                writer = Writer(out, framed.width, framed.height, fps)
            writer.write(framed)
            k += 1
    if writer is not None:
        writer.close()
    return k


def draw_ball(draw: ImageDraw.ImageDraw, ball, t: float, height: int) -> None:
    """The ball's path up to ``t``, one dot per frame it was seen in."""
    if t > ball.times[-1] + cfg.BALL_SHOWN_AFTER_S:
        return
    r = max(2, height // 300)
    for (x, y), when in zip(ball.xy, ball.times, strict=True):
        if when <= t:
            draw.ellipse([x - r, y - r, x + r, y + r], fill=BALL_COLOR)
    now = int(np.argmin(np.abs(ball.times - t)))
    if ball.times[0] <= t <= ball.times[-1]:
        x, y = ball.xy[now]
        draw.ellipse([x - 4 * r, y - 4 * r, x + 4 * r, y + 4 * r], outline=BALL_COLOR,
                     width=max(2, r))


def draw_racket(draw: ImageDraw.ImageDraw, racket, t: float, height: int) -> None:
    """The box round the racket, if it was found when last looked for near ``t``."""
    near = [b for b in racket.boxes if abs(b["time"] - t) <= cfg.RACKET_DRAW_EVERY_S / 2]
    if near:
        b = min(near, key=lambda b: abs(b["time"] - t))
        draw.rectangle([float(v) for v in b["box"]], outline=RACKET_COLOR,
                       width=max(2, height // 300))


RACKET_WORDS = {"up": "up", "low": "low, worth a look"}


def follow_line(ball, racket) -> str:
    """What was followed in this swing, in words."""
    said = []
    if ball is not None:
        said.append("ball followed to the hit" if ball.times.size else
                    f"ball: can't tell ({ball.reason})")
    if racket is not None:
        said.append(f"racket {RACKET_WORDS[racket.status]}" if racket.status in RACKET_WORDS
                    else "racket: can't tell")
    return "   ".join(said)


def swing_clip(rendition: Rendition, pt: PlayerTrack, ev: SwingEvents | dict, out: Path, *,
               swing_id: int, hand: str, metrics: dict | None, ball=None, racket=None) -> int:
    """One swing's full-rate frames, slowed, with the contact frame marked.

    ``ball`` (a BallPath) and ``racket`` (a RacketWatch) are drawn where they were seen.

    Also writes ``NN_label.mp4``, the same frames with nothing drawn on them, for
    marking the hit by eye, and ``NN_label.json`` with each frame's real time.
    """
    e = ev if isinstance(ev, dict) else ev.as_dict()
    lo = (e["start"] if e.get("start") is not None else e["contact"] - 0.5) - 0.2
    hi = (e["end"] if e.get("end") is not None else e["contact"] + 0.4) + 0.2
    c_row = int(np.argmin(np.abs(pt.times - e["contact"])))
    size = max(14, pt.height // 40)
    rt = rendition.real_times
    real_fps = 1 / float(np.median(np.diff(rt))) if rendition.n_frames > 1 else 0
    writer = plain = None
    times: list[float] = []
    n = 0
    for j, frame in enumerate(frames(rendition.path)):
        if j >= rendition.n_frames:
            break
        t = float(rt[j])
        if t < lo or t > hi:
            continue
        img = Image.fromarray(frame)
        if plain is None:
            # Frequent keyframes, so a browser can step through it frame by frame.
            plain = Writer(out.with_name(f"{out.stem}_label.mp4"), img.width, img.height,
                           cfg.CLIP_PLAYBACK_FPS, keyframe_every=6)
        plain.write(img)
        times.append(round(t, 5))
        d = ImageDraw.Draw(img)
        trail = (pt.times >= t - cfg.TRAIL_S) & (pt.times <= t)
        draw_trail(d, pt.xy[trail, J[f"{hand}_wrist"]])
        k = row_for(pt, t)
        if k is not None:
            draw_player(d, pt.xy[k], hand=hand, width=max(2, pt.height // 300))
        if racket is not None:
            draw_racket(d, racket, t, pt.height)
        if ball is not None and ball.times.size:
            draw_ball(d, ball, t, pt.height)
        phase = (hit_word(e).upper() if k is not None and k == c_row else
                 "before the hit" if t < e["contact"] else "follow-through")
        if k is not None and k == c_row:
            w = pt.xy[k, J[f"{hand}_wrist"]]
            if np.isfinite(w).all():
                r = max(12, pt.height // 25)
                d.ellipse([w[0] - r, w[1] - r, w[0] + r, w[1] + r], outline=CONTACT_COLOR,
                          width=max(3, pt.height // 200))
        lines = [f"swing #{swing_id}   t {t:.3f} s   {phase}   "
                 f"slowed {real_fps / cfg.CLIP_PLAYBACK_FPS:.0f}x",
                 metric_line(metrics), follow_line(ball, racket)]
        framed = panel(img, lines, size=size, rows=3)
        if writer is None:
            writer = Writer(out, framed.width, framed.height, cfg.CLIP_PLAYBACK_FPS)
        writer.write(framed)
        n += 1
    if writer is not None:
        writer.close()
        plain.close()
        out.with_name(f"{out.stem}_label.json").write_text(
            json.dumps({"fps": cfg.CLIP_PLAYBACK_FPS, "times": times}))
    return n


def frame_at(rendition: Rendition, pt: PlayerTrack, t: float) -> tuple[np.ndarray, int] | None:
    """The posed frame nearest real time ``t``: ``(pixels, pose row)``."""
    if not pt.n:
        return None
    row = int(np.argmin(np.abs(pt.times - t)))
    want = int(np.argmin(np.abs(rendition.real_times - pt.times[row])))
    for j, frame in enumerate(frames(rendition.path)):
        if j == want:
            return frame.copy(), row
    return None


def crop_player(frame: np.ndarray, pt: PlayerTrack, row: int, *, pad: float = 0.6
                ) -> tuple[Image.Image, tuple[float, float]]:
    """The frame cropped round the player (padded: the racket reaches past the
    body), and the crop's top-left corner in frame pixels."""
    box = pt.boxes[row] if np.isfinite(pt.boxes[row]).all() else np.array([0, 0, 1, 1.0])
    x, y, bw, bh = box
    x0, y0 = max(0.0, x - pad * bw), max(0.0, y - pad * bh * 0.5)
    x1, y1 = min(1.0, x + bw * (1 + pad)), min(1.0, y + bh * (1 + pad * 0.5))
    px = (int(x0 * pt.width), int(y0 * pt.height), int(x1 * pt.width), int(y1 * pt.height))
    return Image.fromarray(frame).crop(px), (px[0], px[1])


def evidence_image(frame: np.ndarray, pt: PlayerTrack, row: int, *, hand: str,
                   label: str) -> Image.Image:
    """A key frame for the report: cropped to the player, skeleton drawn, labelled."""
    img, off = crop_player(frame, pt, row)
    scale = cfg.THUMB_HEIGHT / img.height
    img = img.resize((max(1, int(img.width * scale)), cfg.THUMB_HEIGHT))
    d = ImageDraw.Draw(img)
    draw_player(d, pt.xy[row], hand=hand, scale=scale, offset=off, width=2)
    d.rectangle([0, 0, img.width, 22], fill=PANEL_COLOR)
    d.text((6, 4), label, fill=TEXT_COLOR, font=font(14))
    return img


def contact_sheet(items: list[dict], out: Path, *, hand: str) -> int:
    """Every swing's contact frame, cropped to the player, in a grid.

    ``items``: ``{"id", "rendition", "track", "contact"}``, and ``"guess"`` when only the
    wrist timed it. Returns tiles drawn.
    """
    tiles = []
    for it in items:
        got = frame_at(it["rendition"], it["track"], it["contact"])
        if got is None:
            continue
        frame, row = got
        tiles.append(evidence_image(frame, it["track"], row, hand=hand,
                                    label=f"#{it['id']}  {it['contact']:.3f} s"
                                    + ("  guess" if it.get("guess") else "")))
    if not tiles:
        return 0
    cols = min(4, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    cell_w = max(t.width for t in tiles)
    sheet = Image.new("RGB", (cols * cell_w, rows * cfg.THUMB_HEIGHT), (24, 24, 24))
    for k, tile in enumerate(tiles):
        sheet.paste(tile, ((k % cols) * cell_w, (k // cols) * cfg.THUMB_HEIGHT))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return len(tiles)
