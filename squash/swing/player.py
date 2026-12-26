"""The report's player: the whole clip, frame by frame, with everything drawn on it.

``player.mp4`` is every frame of the analyzed span with nothing drawn on it,
encoded so a browser can jump to any frame. The skeleton, racket, ball and swing
labels are data (``build``), drawn over the video by the page (``SCRIPT``), so
they can be switched off, or dragged to where they belong (``swing.corrections``),
without encoding anything again.

The page works from a file, offline: the data is inside it, because a browser
won't let a page opened from disk read a file beside it.
"""

from __future__ import annotations

import html
import json
import shlex
import subprocess
from pathlib import Path

import numpy as np

from . import config as cfg
from .corrections import Corrections
from .ingest import IngestError, Source
from .timing import video_stream
from .track import PlayerTrack
from .upstream.skeleton import INDEX as J

# What is drawn, in the order the page gets it.
JOINTS = [f"{side}_{part}" for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
          for side in ("left", "right")]

# Measured again in the page as soon as a hit or a point is corrected, in this order.
ANGLES = ("elbow_angle_at_contact", "front_knee_angle_at_contact", "trunk_lean_at_contact")


# ── the video ────────────────────────────────────────────────────────────────
def make_video(source: Source, out: Path, *, start: float = 0.0,
               duration: float | None = None) -> np.ndarray:
    """Every source frame in the span (real seconds), at ``CLIP_PLAYBACK_FPS``.

    Returns each frame's real time. The file's own clock only counts frames.
    """
    first = source.snap(start / source.scale)
    end = np.inf if duration is None else (start + duration) / source.scale
    media = source.media_times
    media = media[(media >= first - 1e-5) & (media < end - 1e-5)]
    if not media.size:
        raise IngestError(f"{source.path.name}: no frames to play")
    fps = cfg.CLIP_PLAYBACK_FPS
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{first:.6f}", "-i", str(source.path),
         "-map", "0:v:0", "-frames:v", str(media.size),
         "-vf", f"scale=-2:'2*trunc(min({cfg.INFERENCE_HEIGHT},ih)/2)',settb=1/{fps},setpts=N",
         "-r", str(fps), "-c:v", "libx264", "-preset", "veryfast", "-crf", str(cfg.PLAYER_CRF),
         "-g", str(cfg.PLAYER_KEYFRAME_EVERY), "-bf", "0", "-pix_fmt", "yuv420p", "-an",
         "-movflags", "+faststart", str(out)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg could not write the player's video: {proc.stderr[-1500:]}")
    made = int(video_stream(out).get("nb_frames") or 0)
    if made != media.size:
        # Labels would sit on the wrong frames, which is worse than no player.
        raise RuntimeError(f"the player's video has {made} frames, expected {media.size}")
    return media * source.scale


# ── the labels ───────────────────────────────────────────────────────────────
def skeletons(times: np.ndarray, coarse: PlayerTrack, fine: list[PlayerTrack]
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The player's joints on every video frame.

    Returns ``(xy[N, joints, 2] as shares of the picture, sure[N, joints], posed[N])``.
    A frame takes its own pose, from a full-rate window before the coarse pass.
    Frames between two poses are filled in along a straight line.
    """
    names = [J[n] for n in JOINTS]
    n = times.size
    xy = np.full((n, len(names), 2), np.nan)
    sure = np.zeros((n, len(names)), dtype=bool)
    posed = np.zeros(n, dtype=bool)
    near = 0.5 * float(np.median(np.diff(times))) if n > 1 else 1e-3
    for pt in [*fine, coarse]:
        if not pt.n:
            continue
        rows = _nearest(pt.times, times)
        ok = (np.abs(pt.times[rows] - times) < near) & ~posed
        xy[ok] = pt.xy[rows[ok]][:, names] / [pt.width, pt.height]
        sure[ok] = True if pt.scores is None else \
            pt.scores[rows[ok]][:, names] >= cfg.CONTACT_MIN_SCORE
        posed |= ok
    known = np.flatnonzero(posed)
    for a, b in zip(known[:-1], known[1:], strict=True):
        if b - a < 2 or times[b] - times[a] > cfg.PLAYER_FILL_S:
            continue
        share = ((times[a + 1:b] - times[a]) / (times[b] - times[a]))[:, None, None]
        xy[a + 1:b] = xy[a] + share * (xy[b] - xy[a])
        sure[a + 1:b] = sure[a] & sure[b]
    return xy, sure, posed


def _nearest(sorted_times: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Row of the nearest of ``sorted_times`` for each time in ``at``."""
    hi = np.clip(np.searchsorted(sorted_times, at), 1, max(1, sorted_times.size - 1))
    if sorted_times.size == 1:
        return np.zeros(at.size, dtype=int)
    return np.where(at - sorted_times[hi - 1] <= sorted_times[hi] - at, hi - 1, hi)


def build(times: np.ndarray, *, video: str, width: int, height: int, coarse: PlayerTrack,
          tracks: dict[int, PlayerTrack], doc: dict, balls: dict, rackets: dict, hand: str,
          brief, fixes: Corrections | None = None) -> dict:
    """Everything the page draws. ``brief(metrics)`` words a swing's measurements.

    ``rackets`` are as the tool found them. ``fixes`` go to the page separately, so it
    can lay them over, let them be undone, and save them again with new ones.
    """
    xy, sure, posed = skeletons(times, coarse, [pt.uncorrected or pt for pt in tracks.values()])
    swings = []
    for s in doc["swings"]:
        ev, i = s.get("events"), s["id"] - 1
        if not ev or s["candidate"]["status"] == "rejected":
            continue
        pt = tracks.get(i, coarse)
        size = np.array([pt.width, pt.height], dtype=float)
        ball, racket = balls.get(i), rackets.get(i)
        swings.append({
            "id": s["id"], "status": s["candidate"]["status"], "contact": ev["contact"],
            "start": ev.get("start"), "top": ev.get("backswing_top"), "end": ev.get("end"),
            "by": ev.get("contact_source", "wrist_peak"), "measures": brief(s.get("metrics") or {}),
            "guess": ev.get("detected_contact") if ev.get("detected_contact") is not None
                     else ev["contact"],
            "angles": [_shown((s.get("metrics") or {}).get(name)) for name in ANGLES],
            "ball": [] if ball is None else
                    [[round(float(t), 4), *_round(p / size)]
                     for t, p in zip(ball.times, ball.xy, strict=True)],
            "racket": [] if racket is None else
                      [[round(float(b["time"]), 4), *_round(np.asarray(b["box"]) / np.tile(size, 2))]
                       for b in racket.boxes]})
    fixes = fixes or Corrections()

    def row(t: float) -> int:
        return int(np.argmin(np.abs(times - t)))

    return {"fixes": {"points": [[row(p["time"]), p["joint"], p["x"], p["y"]]
                                 for p in fixes.points if p["joint"] in JOINTS],
                      "rackets": [[row(b["time"]), b["box"]] for b in fixes.rackets]},
            "video": video, "width": width, "height": height, "fps": cfg.CLIP_PLAYBACK_FPS,
            "real_fps": round(1 / float(np.median(np.diff(times))), 3) if times.size > 1 else 0,
            "times": [round(float(t), 5) for t in times], "joints": JOINTS, "hand": hand,
            "posed": posed.astype(int).tolist(),
            "xy": [_round(row.ravel()) if np.isfinite(row).any() else None for row in xy],
            "sure": [int("".join("1" if v else "0" for v in row[::-1]), 2) for row in sure],
            "racket_shown_s": cfg.RACKET_DRAW_EVERY_S / 2, "ball_after_s": cfg.BALL_SHOWN_AFTER_S,
            "trail_s": cfg.TRAIL_S, "swings": swings}


def _shown(metric: dict | None) -> list | None:
    """``[value, whether it is trusted]`` for the page's table of hits."""
    if not metric or metric.get("value") is None:
        return None
    return [round(float(metric["value"]), 1), not metric.get("low_confidence")]


def _round(values) -> list[float | None]:
    return [round(float(v), 4) if np.isfinite(v) else None for v in values]


def again_command(run: dict) -> str:
    """This run's own command, ready for ``--contacts`` with the hits marked in the player."""
    asked = [str(a) for a in (run.get("request") or {}).get("argv") or []]
    if asked[:1] != ["analyze"]:
        return ""
    kept, skip = [], False
    for a in asked:
        if skip or a == "--open":
            skip = False
        elif a == "--contacts":
            skip = True
        elif not a.startswith("--contacts="):
            kept.append(a)
    return shlex.join(["swing", *kept, "--open"])


# ── the page ─────────────────────────────────────────────────────────────────
CSS = """
.player { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px;
          --good:#15803d; --good-fg:#166534; --good-bg:#e3f5e8; }
@media (prefers-color-scheme: dark) { .player { --good-fg:#86efac; --good-bg:#16301f; } }
.player .stage { position:relative; margin:0 auto; background:#000; border-radius:6px;
                 overflow:hidden; }
.player video { display:block; width:100%; height:100%; border-radius:0; }
.player canvas { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }
.player.fixing canvas { pointer-events:auto; touch-action:none; }
.player.fixing .stage { outline:3px solid var(--accent); }
.player .line button { touch-action:none; display:flex; align-items:center; justify-content:center;
                       line-height:1; }
.player button:disabled { opacity:.55; cursor:default; }
.player button.done, .player button.done:disabled { background:var(--good); border-color:var(--good);
                                                    color:#fff; opacity:1; }
.player .said { margin-top:10px; padding:8px 12px; border-radius:6px; background:var(--good-bg);
                color:var(--good-fg); font-weight:600; }
.player .hits { margin-top:14px; } .player .hits tr[data-go] { cursor:pointer; }
.player .hits tr.yours td:nth-child(3) { color:var(--good-fg); font-weight:600; }
.player .was { color:var(--muted); text-decoration:line-through; margin-right:6px; }
#contact-frames { display:flex; flex-wrap:wrap; gap:10px; }
#contact-frames[hidden], .sheet-made[hidden] { display:none; }
#contact-frames a { color:inherit; text-decoration:none; border:1px solid var(--line);
                    border-radius:6px; overflow:hidden; background:var(--card); }
#contact-frames a.yours { border-color:#15803d; }
#contact-frames span { display:block; padding:4px 8px; white-space:pre-wrap; font-size:14px; }
#contact-frames canvas { display:block; height:320px; max-width:100%; object-fit:contain; }
video.copying { position:absolute; width:2px; height:2px; opacity:0; pointer-events:none; }
.player .next { margin-top:12px; padding:12px; border:2px solid var(--good); border-radius:8px; }
.player .next strong { display:block; }
.player .row { display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin-top:10px; }
.player .row label { display:inline-flex; gap:5px; align-items:center; margin-right:10px; }
.player .line { position:relative; height:22px; margin-top:10px; }
.player .line button { position:absolute; top:0; height:22px; min-width:22px; padding:0;
                       font-size:12px; border-radius:4px; }
.player input[type=range] { width:100%; margin:4px 0 0; }
.player button { font:inherit; padding:6px 12px; border:1px solid var(--line); border-radius:6px;
                 background:var(--bg); color:var(--fg); cursor:pointer; }
.player button.main { background:var(--accent); border-color:var(--accent); color:var(--on-accent); }
.player select { font:inherit; padding:5px; }
.player .now { min-height:3em; margin-top:8px; font-variant-numeric:tabular-nums; }
.player .row .meta { margin:0; }
.player code { display:block; white-space:pre-wrap; overflow-wrap:anywhere; padding:8px; margin-top:4px;
               background:var(--bg); border:1px solid var(--line); border-radius:6px; }
"""

SCRIPT = r"""
document.addEventListener('DOMContentLoaded', () => {   // the contact frames come later in the page
  const D = JSON.parse(document.getElementById('player-data').textContent);
  const root = document.getElementById('player'), $ = s => root.querySelector(s);
  const video = $('video'), canvas = $('canvas'), g = canvas.getContext('2d');
  const slider = $('input[type=range]'), last = D.times.length - 1;
  const at = Object.fromEntries(D.joints.map((n, i) => [n, i]));
  const other = D.hand === 'right' ? 'left' : 'right';
  const EDGES = [['left_shoulder', 'right_shoulder'], ['left_hip', 'right_hip']];
  for (const s of [other, D.hand]) EDGES.push([s + '_shoulder', s + '_hip'],
    [s + '_hip', s + '_knee'], [s + '_knee', s + '_ankle'],
    [s + '_shoulder', s + '_elbow'], [s + '_elbow', s + '_wrist']);
  const BODY = '#5adc8c', ARM = '#ff9628', TRAIL = '#ffd23c', HIT = '#ff4646',
        BALL = '#3cdcff', RACKET = '#e65aff';
  const clamp = i => Math.max(0, Math.min(last, i));
  const nearest = t => {
    let a = 0, b = last;
    while (b - a > 1) { const m = (a + b) >> 1; if (D.times[m] <= t) a = m; else b = m; }
    return t - D.times[a] <= D.times[b] - t ? a : b;
  };

  // Everything corrected by hand, kept in this browser so that closing the page loses nothing.
  // points: {frame: {joint: [x, y]}}, rackets: {frame: box, or null for "no racket here"}.
  const key = 'swing-fixes:' + D.run;
  const E = {marks: {}, points: {}, rackets: {}};
  for (const [f, n, x, y] of D.fixes.points) (E.points[f] ??= {})[n] = [x, y];
  for (const [f, box] of D.fixes.rackets) E.rackets[f] = box;
  const reported = JSON.stringify(E);               // what this report was measured with
  try { Object.assign(E, JSON.parse(localStorage.getItem(key)) || {}); } catch (e) { /* start clean */ }
  const marks = E.marks;
  let past = [];                                    // for Undo: the state before each change
  const hitOf = s => marks[s.id] !== undefined ? marks[s.id] : s.contact;
  const byHand = s => marks[s.id] !== undefined || s.by === 'manual';
  const swingAt = t => {
    let best = null, gap = Infinity;
    for (const s of D.swings) {
      const d = Math.abs(hitOf(s) - t); if (d < gap) { best = s; gap = d; } }
    return best;
  };
  const inside = (s, t) => s && t >= (s.start ?? s.contact - 0.5) - 0.2
                             && t <= Math.max(s.end ?? s.contact + 0.4, hitOf(s)) + 0.2;

  // Which frame is showing. Seeks aim at the middle of a frame, so floor() is safe.
  let frame = 0, wanted = null;
  const shown = media => clamp(Math.floor(media * D.fps + 1e-3));
  function go(i) {
    video.pause(); i = clamp(i); wanted = i;
    if (!video.seeking) video.currentTime = (i + 0.5) / D.fps;
    slider.value = i;
  }
  video.addEventListener('seeked', () => {
    const i = shown(video.currentTime);
    if (wanted !== null && wanted !== i) { video.currentTime = (wanted + 0.5) / D.fps; return; }
    wanted = null; draw(i);
  });
  const step = by => go((wanted ?? frame) + by);
  if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) {
    const tick = (now, m) => {
      if (!video.paused) draw(clamp(Math.round(m.mediaTime * D.fps)));
      video.requestVideoFrameCallback(tick); };
    video.requestVideoFrameCallback(tick);
  } else {
    const tick = () => { if (!video.paused) draw(shown(video.currentTime));
                         requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }

  // The player's joints on frame i. where(name) gives a joint's place on the canvas, or null.
  function skeleton(g, i, where, u, dot) {
    const moved = n => !!(E.points[i] && E.points[i][n]);
    const sure = n => moved(n) || Math.floor(D.sure[i] / 2 ** at[n]) % 2 === 1;
    g.lineCap = 'round'; g.lineJoin = 'round';
    for (const [a, b] of EDGES) {
      const p = where(a), q = where(b); if (!p || !q) continue;
      const arm = a.startsWith(D.hand) && /elbow|wrist/.test(b);
      g.globalAlpha = sure(a) && sure(b) ? 1 : 0.4;
      g.strokeStyle = arm ? ARM : BODY; g.lineWidth = 3 * u;
      g.beginPath(); g.moveTo(...p); g.lineTo(...q); g.stroke(); }
    for (const n of D.joints) {
      const p = where(n); if (!p) continue;
      g.globalAlpha = sure(n) ? 1 : 0.4; g.fillStyle = '#fff';
      g.beginPath(); g.arc(p[0], p[1], dot * u, 0, 7); g.fill();
      if (moved(n)) { g.strokeStyle = '#2b7fff'; g.lineWidth = 3 * u; g.stroke(); } }
    g.globalAlpha = 1;
  }

  const on = name => $('[data-layer=' + name + ']').checked;
  function draw(i) {
    frame = i;
    const t = D.times[i], W = canvas.width, H = canvas.height, u = H / 540;
    const s = swingAt(t), near = inside(s, t);
    const guess = near && !byHand(s) && s.by !== 'ball_path';
    const isHit = near && i === nearest(hitOf(s));
    g.clearRect(0, 0, W, H); g.lineCap = 'round'; g.lineJoin = 'round';
    const joint = (f, n) => {
      const own = E.points[f] && E.points[f][n]; if (own) return [own[0] * W, own[1] * H];
      const p = D.xy[f], k = 2 * at[n];
      return p && p[k] !== null ? [p[k] * W, p[k + 1] * H] : null; };
    const tag = (text, x, y, color) => {
      g.font = '600 ' + 14 * u + 'px system-ui, sans-serif';
      const w = g.measureText(text).width + 10 * u, h = 20 * u;
      x = Math.max(0, Math.min(W - w, x)); y = Math.max(0, Math.min(H - h, y));
      g.fillStyle = 'rgba(0,0,0,.72)'; g.fillRect(x, y, w, h);
      g.fillStyle = color; g.textBaseline = 'middle'; g.fillText(text, x + 5 * u, y + h / 2); };
    if (on('trail')) {
      g.strokeStyle = TRAIL; g.lineWidth = 3 * u; g.beginPath(); let pen = false;
      for (let f = i; f >= 0 && D.times[f] >= t - D.trail_s; f--) {
        const p = joint(f, D.hand + '_wrist');
        if (p) { if (pen) g.lineTo(...p); else g.moveTo(...p); pen = true; } }
      g.stroke();
    }
    if (near && on('ball') && s.ball.length && t <= s.ball[s.ball.length - 1][0] + D.ball_after_s) {
      let now = null; g.fillStyle = BALL;
      for (const b of s.ball) if (b[0] <= t + 1e-4) {
        g.beginPath(); g.arc(b[1] * W, b[2] * H, 2 * u, 0, 7); g.fill(); now = b; }
      if (now && t <= s.ball[s.ball.length - 1][0] + 1e-4) {
        g.strokeStyle = BALL; g.lineWidth = 2 * u; g.beginPath();
        g.arc(now[1] * W, now[2] * H, 9 * u, 0, 7); g.stroke();
        tag('ball', now[1] * W + 12 * u, now[2] * H - 10 * u, BALL); }
    }
    const box = on('racket') ? racketAt(i) : null;
    if (box) {
      const [x0, y0, x1, y1] = [box[0] * W, box[1] * H, box[2] * W, box[3] * H];
      g.strokeStyle = RACKET; g.lineWidth = 2 * u; g.strokeRect(x0, y0, x1 - x0, y1 - y0);
      if (fixing) for (const [x, y] of [[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) {
        g.fillStyle = RACKET; g.fillRect(x - 5 * u, y - 5 * u, 10 * u, 10 * u); }
      tag(E.rackets[i] ? 'racket (yours)' : 'racket', x0, y0 - 24 * u, RACKET);
    }
    if (on('skeleton') && (D.xy[i] || E.points[i])) {
      skeleton(g, i, n => joint(i, n), u, fixing ? 6 : 4);
      const named = fixing && (held || over);
      if (named && named.joint) { const p = joint(i, named.joint);
        if (p) tag(named.joint.replace('_', ' '), p[0] + 12 * u, p[1] - 24 * u, '#fff'); }
    }
    if (isHit) {
      const p = joint(i, D.hand + '_wrist');
      if (p) { g.strokeStyle = HIT; g.lineWidth = 3 * u; g.setLineDash(guess ? [6 * u, 6 * u] : []);
               g.beginPath(); g.arc(p[0], p[1], 22 * u, 0, 7); g.stroke(); g.setLineDash([]); }
    }
    const phase = !near ? '' : isHit ? (guess ? 'HIT? (the tool\'s guess)' : byHand(s) ? 'HIT (marked by you)' : 'HIT') :
      t > hitOf(s) ? 'follow-through' : s.start !== null && t < s.start ? 'before the swing' :
      s.top !== null && i === nearest(s.top) ? 'top of the backswing' :
      s.top !== null && t <= s.top ? 'backswing' : 'forward swing';
    tag(t.toFixed(3) + ' s' + (near ? '   swing ' + s.id + '   ' + phase : ''),
        8 * u, 8 * u, isHit ? HIT : '#fff');
    if (wanted === null) slider.value = i;
    $('.where').textContent = 'Frame ' + (i + 1) + ' of ' + (last + 1) + ', ' + t.toFixed(3) + ' s'
      + (D.xy[i] && !D.posed[i] && !E.points[i] ? '. Skeleton filled in between tracked frames' : '');
    $('.about').textContent = !near ? '' : changed(s) ?
      'Swing ' + s.id + ' at your hit: ' + NAMES.map((n, k) => n + ' ' + words(measured(s)[k])).join(', ') :
      'Swing ' + s.id + ' at ' + (byHand(s) ? 'your hit' : 'the tool\'s hit') + ': ' + s.measures;
    const here = isHit && byHand(s);
    $('.mark').disabled = !near || here; $('.mark').classList.toggle('done', here);
    $('.mark').textContent = !near ? 'This is the hit' : here ? '✓ Hit marked for swing ' + s.id :
      byHand(s) ? 'Move swing ' + s.id + '\'s hit here' : 'This is the hit in swing ' + s.id;
    $('.clear').hidden = !(near && marks[s.id] !== undefined);
    $('.box-add').hidden = !!racketAt(i); $('.box-drop').hidden = !racketAt(i);
    $('.to-top').disabled = !near || s.top === null;
    $('.reset').disabled = !(E.points[i] || i in E.rackets); $('.undo').disabled = !past.length;
    status();
  }

  // ── measured in the page, from the corrected hit and points ──
  const NAMES = ['elbow', 'front knee', 'trunk'];
  const words = m => m ? Math.round(m[0]) + '°' + (m[1] ? '' : '*') : '—';
  const pointsAt = (from, f) => JSON.stringify(from.points[f] || {});
  const before = JSON.parse(reported);
  const changed = s => { const f = nearest(hitOf(s));
    return marks[s.id] !== undefined || pointsAt(E, f) !== pointsAt(before, f); };
  function measured(s) {
    if (!changed(s)) return s.angles;
    const f = nearest(hitOf(s));
    const p = n => { const q = place(f, n); return q && [q[0] * D.width, q[1] * D.height]; };
    const seen = n => !!(E.points[f] && E.points[f][n]) || Math.floor(D.sure[f] / 2 ** at[n]) % 2 === 1;
    const bend = names => { const [a, b, c] = names.map(p); if (!a || !b || !c) return null;
      const u = [a[0] - b[0], a[1] - b[1]], v = [c[0] - b[0], c[1] - b[1]];
      const cos = (u[0] * v[0] + u[1] * v[1]) / (Math.hypot(...u) * Math.hypot(...v));
      return [Math.acos(Math.max(-1, Math.min(1, cos))) * 180 / Math.PI, names.every(seen)]; };
    const knees = ['left', 'right'].map(d => bend([d + '_hip', d + '_knee', d + '_ankle'])).filter(Boolean);
    const body = ['left_hip', 'right_hip', 'left_shoulder', 'right_shoulder'], q = body.map(p);
    return [bend(['_shoulder', '_elbow', '_wrist'].map(n => D.hand + n)),
      knees.length ? knees.reduce((a, b) => b[0] < a[0] ? b : a) : null,
      q.every(Boolean) ? [Math.atan2(Math.abs(q[2][0] + q[3][0] - q[0][0] - q[1][0]),
        q[0][1] + q[1][1] - q[2][1] - q[3][1]) * 180 / Math.PI, body.every(seen)] : null];
  }
  const frames = n => n === 0 ? 'same frame' :
    Math.abs(n) + (Math.abs(n) === 1 ? ' frame ' : ' frames ') + (n > 0 ? 'later' : 'earlier');
  const shift = s => nearest(hitOf(s)) - nearest(s.guess);

  function say(text) { $('.said').textContent = '✓ ' + text; $('.said').hidden = false; }
  function table() {
    $('.hits tbody').replaceChildren(...D.swings.map(s => {
      const tr = document.createElement('tr'), now = measured(s);
      tr.dataset.go = s.id; if (byHand(s)) tr.className = 'yours';
      const cell = (...kids) => { const td = document.createElement('td'); td.append(...kids); tr.append(td); };
      const link = document.createElement('a'); link.href = '#swing-' + s.id; link.textContent = '#' + s.id;
      cell(link); cell(s.guess.toFixed(3) + ' s');
      cell(byHand(s) ? '✓ ' + hitOf(s).toFixed(3) + ' s' : s.by === 'ball_path' ? 'timed by the ball' : 'not marked yet');
      cell(byHand(s) ? frames(shift(s)) : '');
      now.forEach((m, k) => { const was = words(s.angles[k]), is = words(m);
        if (was === is) return cell(is);
        const old = document.createElement('span'); old.className = 'was'; old.textContent = was;
        cell(old, is); });
      tr.addEventListener('click', e => { if (!e.target.closest('a')) go(nearest(hitOf(s))); });
      return tr; }));
  }

  // ── the report's contact frames, drawn from the video at each hit as it stands now ──
  // The picture made by the run stays until these are ready, and for good if they fail.
  const sheet = document.getElementById('contact-frames');
  const TALL = 320, SHARP = 2;                      // tile height in the page, and its pixel scale
  const still = document.createElement('video');    // a second one, so the player isn't moved
  const tiles = new Map(), todo = new Set();
  let busy = null, live = false;
  const looks = s => { const f = nearest(hitOf(s)); return f + pointsAt(E, f); };
  function crop(f) {
    const all = D.joints.map(n => place(f, n)).filter(Boolean).map(p => [p[0] * D.width, p[1] * D.height]);
    if (!all.length) return [0, 0, D.width, D.height];
    const xs = all.map(p => p[0]), ys = all.map(p => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    // Room for the head, the feet, and the racket on either side.
    const reach = 0.55 * Math.max(y1 - y0, x1 - x0, 1), top = Math.max(0, y0 - 0.7 * reach);
    const left = Math.max(0, x0 - reach);
    return [left, top, Math.min(D.width, x1 + reach) - left, Math.min(D.height, y1 + 0.3 * reach) - top];
  }
  function tile(s) {
    const f = nearest(hitOf(s)), t = tiles.get(s.id), [x, y, w, h] = crop(f), k = TALL * SHARP / h;
    const c = t.canvas, ctx = c.getContext('2d');
    c.width = Math.round(w * k); c.height = TALL * SHARP;
    const fx = still.videoWidth / D.width, fy = still.videoHeight / D.height;
    ctx.drawImage(still, x * fx, y * fy, w * fx, h * fy, 0, 0, c.width, c.height);
    skeleton(ctx, f, n => { const p = place(f, n);
      return p && [(p[0] * D.width - x) * k, (p[1] * D.height - y) * k]; }, SHARP * 0.8, 4);
    t.text.textContent = '#' + s.id + '  ' + hitOf(s).toFixed(3) + ' s' + (byHand(s) ? '  marked by you'
      : s.by === 'wrist_peak' ? '  guess' : '');
    t.box.classList.toggle('yours', byHand(s)); t.shows = looks(s);
  }
  function next() {
    if (busy !== null || !sheet) return;
    const id = todo.values().next().value;
    if (id === undefined) {
      if (!live && tiles.size) { live = true; sheet.hidden = false;
        document.querySelectorAll('.sheet-made').forEach(e => { e.hidden = true; }); status(); }
      return; }
    busy = id; todo.delete(id);
    const s = D.swings.find(s => s.id === id), to = (nearest(hitOf(s)) + 0.5) / D.fps;
    // A browser can report a seek done just before the new picture is there to copy.
    const done = () => setTimeout(() => { busy = null;
      if (Math.abs(still.currentTime - (nearest(hitOf(s)) + 0.5) / D.fps) > 0.5 / D.fps) todo.add(id);
      else tile(s);
      next(); }, 120);
    if (Math.abs(still.currentTime - to) < 1e-4) done();
    else { still.addEventListener('seeked', done, {once: true}); still.currentTime = to; }
  }
  function contactFrames() {
    if (!sheet || still.error) return;
    for (const s of D.swings) if (tiles.get(s.id).shows !== looks(s)) todo.add(s.id);
    if (still.readyState >= 2) next();
  }
  if (sheet) {
    for (const s of D.swings) {
      const box = document.createElement('a'), c = document.createElement('canvas'),
            text = document.createElement('span');
      box.href = '#swing-' + s.id; box.append(text, c); sheet.append(box);
      tiles.set(s.id, {box, text, canvas: c, shows: null}); }
    Object.assign(still, {muted: true, playsInline: true, preload: 'auto', src: video.getAttribute('src')});
    still.className = 'copying'; still.setAttribute('aria-hidden', 'true'); still.tabIndex = -1;
    still.addEventListener('loadeddata', contactFrames, {once: true});
    sheet.after(still);                             // Safari only decodes a video that is in the page
  }

  function status() {
    const hits = D.swings.filter(byHand).length, boxes = Object.keys(E.rackets).length;
    const pts = Object.values(E.points).reduce((n, f) => n + Object.keys(f).length, 0);
    $('.count').textContent = hits + ' of ' + D.swings.length + ' hits marked'
      + (pts ? ', ' + pts + (pts === 1 ? ' point' : ' points') + ' corrected' : '')
      + (boxes ? ', ' + boxes + (boxes === 1 ? ' racket box' : ' racket boxes') + ' corrected' : '');
    $('.save').disabled = !(hits || pts || boxes);
    const guesses = D.swings.filter(s => !byHand(s) && s.by === 'wrist_peak').length;
    $('.guesses').hidden = !guesses;
    $('.guesses b').textContent = guesses === 1 ? '1 hit is still the tool\'s guess.'
                                                : guesses + ' hits are still the tool\'s guess.';
    const waiting = JSON.stringify(E) !== reported;
    $('.next').hidden = !waiting; $('.settled').hidden = waiting || !(hits || pts || boxes);
    document.querySelectorAll('.stale').forEach(e => {
      e.hidden = !waiting || (live && e.classList.contains('sheet-stale')); });
    document.querySelectorAll('.guess-note').forEach(e => { e.hidden = !guesses; });
  }
  function keep() {
    try { localStorage.setItem(key, JSON.stringify(E)); } catch (e) { /* private window */ }
    $('.after').hidden = true;            // the file already saved is now out of date
    line(); draw(frame); table(); contactFrames();
  }
  const remember = () => { past.push(JSON.stringify(E)); if (past.length > 100) past.shift(); };
  const restore = was => { const old = JSON.parse(was);
    for (const k of ['marks', 'points', 'rackets']) {
      for (const f of Object.keys(E[k])) delete E[k][f];
      Object.assign(E[k], old[k]); } };

  // ── correcting: drag a point or a racket box on the frame showing ──
  let fixing = false, held = null, over = null;
  function racketAt(i) {
    if (i in E.rackets) return E.rackets[i];
    const t = D.times[i], s = swingAt(t); if (!inside(s, t)) return null;
    let b = null;
    for (const r of s.racket) if (Math.abs(r[0] - t) <= D.racket_shown_s + 1e-4
      && (!b || Math.abs(r[0] - t) < Math.abs(b[0] - t))) b = r;
    return b && b.slice(1);
  }
  const place = (i, n) => {
    const own = E.points[i] && E.points[i][n]; if (own) return own;
    const p = D.xy[i], k = 2 * at[n];
    return p && p[k] !== null ? [p[k], p[k + 1]] : null; };
  const spot = e => { const r = canvas.getBoundingClientRect();
    return {x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height,
            w: r.width, h: r.height}; };
  const share = v => Math.round(Math.max(0, Math.min(1, v)) * 1e4) / 1e4;
  // What the pointer would pick up: the nearest point, then a box corner, then the box.
  function under(m, reach) {
    let best = null, gap = reach;
    const near = (p, what) => { const d = Math.hypot((p[0] - m.x) * m.w, (p[1] - m.y) * m.h);
      if (d < gap) { gap = d; best = what; } };
    if (on('skeleton')) for (const n of D.joints) { const p = place(frame, n); if (p) near(p, {joint: n}); }
    if (best) return best;
    const b = on('racket') && racketAt(frame); if (!b) return null;
    for (const cx of [0, 2]) for (const cy of [1, 3]) near([b[cx], b[cy]], {corner: [cx, cy]});
    if (best) return best;
    return m.x > b[0] && m.x < b[2] && m.y > b[1] && m.y < b[3] ? {box: true} : null;
  }
  canvas.addEventListener('pointerdown', e => {
    if (!fixing) return;
    if (!video.paused) { video.pause(); return; }
    if (video.seeking || wanted !== null) return;       // the picture is not this frame's yet
    const m = spot(e), what = under(m, e.pointerType === 'touch' ? 28 : 14); if (!what) return;
    e.preventDefault(); canvas.setPointerCapture(e.pointerId);
    held = {...what, x: m.x, y: m.y, from: what.joint ? place(frame, what.joint).slice()
                                                      : racketAt(frame).slice(), changed: false};
    draw(frame);
  });
  canvas.addEventListener('pointermove', e => {
    if (!fixing) return;
    const m = spot(e);
    if (!held) { const was = over && over.joint; over = under(m, 14);
      canvas.style.cursor = over ? 'grab' : 'default';
      if ((over && over.joint) !== was) draw(frame);
      return; }
    const dx = m.x - held.x, dy = m.y - held.y;
    if (!held.changed) { if (Math.hypot(dx * m.w, dy * m.h) < 2) return;
      remember(); held.changed = true; }
    if (held.joint) (E.points[frame] ??= {})[held.joint] =
      [share(held.from[0] + dx), share(held.from[1] + dy)];
    else {
      const b = held.from.slice();
      if (held.corner) { const [cx, cy] = held.corner; b[cx] = share(b[cx] + dx); b[cy] = share(b[cy] + dy); }
      else { const mx = Math.max(-b[0], Math.min(1 - b[2], dx)), my = Math.max(-b[1], Math.min(1 - b[3], dy));
        b[0] = share(b[0] + mx); b[2] = share(b[2] + mx); b[1] = share(b[1] + my); b[3] = share(b[3] + my); }
      E.rackets[frame] = b;
    }
    draw(frame);
  });
  const drop = () => { if (!held) return; const h = held; held = null;
    if (!h.changed) {                                  // a click: a faint point is right as it is
      const sure = h.joint && ((E.points[frame] && E.points[frame][h.joint])
                               || Math.floor(D.sure[frame] / 2 ** at[h.joint]) % 2 === 1);
      if (!h.joint || sure) return draw(frame);
      remember(); (E.points[frame] ??= {})[h.joint] = h.from; keep();
      return say('Point confirmed on this frame. Saved in this browser.'); }
    const b = E.rackets[frame];                        // a corner dragged past its opposite
    if (!h.joint && b) E.rackets[frame] = [Math.min(b[0], b[2]), Math.min(b[1], b[3]),
                                           Math.max(b[0], b[2]), Math.max(b[1], b[3])];
    keep(); say(h.joint ? h.joint[0].toUpperCase() + h.joint.slice(1).replace('_', ' ')
      + ' moved on this frame. Saved in this browser.' : 'Racket box changed on this frame. Saved in this browser.'); };
  canvas.addEventListener('pointerup', drop); 
  canvas.addEventListener('pointercancel', () => {
    const undo = held && held.changed; held = null; if (undo) { restore(past.pop()); keep(); } });
  $('.fix').addEventListener('change', e => {
    fixing = e.target.checked; root.classList.toggle('fixing', fixing); over = null;
    $('.fixes').hidden = !fixing; if (fixing) video.pause(); draw(frame); });
  $('.box-add').addEventListener('click', () => {
    const p = place(frame, D.hand + '_wrist') || [0.5, 0.5], h = 0.16, w = h * D.height / D.width;
    remember(); $('[data-layer=racket]').checked = true;
    const x = Math.min(1 - w, p[0]), y = Math.max(0, p[1] - h);
    E.rackets[frame] = [share(x), share(y), share(x + w), share(y + h)]; keep(); });
  $('.box-drop').addEventListener('click', () => { remember(); E.rackets[frame] = null; keep();
    say('Racket box removed on this frame.'); });
  $('.to-top').addEventListener('click', () => go(nearest(swingAt(D.times[frame]).top)));
  $('.reset').addEventListener('click', () => {
    remember(); delete E.points[frame]; delete E.rackets[frame]; keep();
    say('This frame is back to what the tool found.'); });
  $('.undo').addEventListener('click', () => { if (past.length) { restore(past.pop()); keep(); say('Last change undone.'); } });

  const said = s => say('Swing ' + s.id + '\'s hit is now ' + hitOf(s).toFixed(3) + ' s ('
    + (shift(s) ? frames(shift(s)) + ' than the tool\'s guess' : 'the same frame as the tool\'s guess')
    + '). Saved in this browser.');
  const strip = $('.line');
  function line() {
    strip.replaceChildren(...D.swings.map(s => {
      const b = document.createElement('button');
      b.type = 'button'; b.textContent = s.id;
      b.title = 'Swing ' + s.id + ': go to the hit' + (byHand(s) ? ' (marked)' : ' (the tool\'s guess)');
      b.setAttribute('aria-label', b.title);
      if (byHand(s)) b.className = 'main';
      b.style.left = 'calc(' + 100 * nearest(hitOf(s)) / Math.max(1, last) + '% - 11px)';
      // A click goes to the hit; dragging the number along the line moves it.
      let from = null, to = null;
      b.addEventListener('pointerdown', e => { from = e.clientX; to = null;
        b.setPointerCapture(e.pointerId); });
      b.addEventListener('pointermove', e => {
        if (from === null || (to === null && Math.abs(e.clientX - from) < 4)) return;
        const r = strip.getBoundingClientRect();
        to = clamp(Math.round((e.clientX - r.left) / r.width * last));
        b.style.left = 'calc(' + 100 * to / Math.max(1, last) + '% - 11px)'; go(to); });
      b.addEventListener('pointerup', () => { from = null;
        if (to !== null) { remember(); marks[s.id] = D.times[to]; keep(); said(s); } });
      b.addEventListener('pointercancel', () => { from = to = null; line(); });
      b.addEventListener('click', () => go(nearest(hitOf(s)))); return b; }));
  }
  $('.mark').addEventListener('click', () => {
    video.pause(); remember(); const s = swingAt(D.times[frame]); marks[s.id] = D.times[frame]; keep();
    said(s); });
  $('.clear').addEventListener('click', () => {
    remember(); const s = swingAt(D.times[frame]); delete marks[s.id]; keep();
    say('Swing ' + s.id + '\'s mark is removed.'); });
  $('.save').addEventListener('click', () => {
    const out = {labeller: 'player', name: '', rubric: D.rubric, run: D.run,
      swings: D.swings.filter(byHand).map(s =>
        ({contact: s.contact, hit: hitOf(s), good_rep: false, verdicts: {}})),
      points: Object.entries(E.points).flatMap(([f, own]) => Object.entries(own).map(([joint, p]) =>
        ({time: D.times[f], joint, x: p[0], y: p[1]}))),
      rackets: Object.entries(E.rackets).map(([f, box]) => ({time: D.times[f], box}))};
    // A new name each time: a browser renames a second labels.json to "labels (1).json".
    const name = 'corrections-' + new Date().toTimeString().slice(0, 8).replaceAll(':', '') + '.json';
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 2)], {type: 'application/json'}));
    a.download = name; a.click();
    $('.after').hidden = !D.again;
    $('.after code').textContent = D.again + ' --contacts ~/Downloads/' + name; });

  // Speed is against real time; the file itself plays D.fps of the clip's frames a second.
  const speed = () => { video.playbackRate = Math.min(16, Math.max(0.0625,
    parseFloat($('.speed').value) * D.real_fps / D.fps)); };
  const toggle = () => { if (!video.paused) return video.pause();
    wanted = null; if (frame >= last) video.currentTime = 0; speed(); video.play(); };
  $('.play').addEventListener('click', toggle);
  video.addEventListener('click', toggle);
  video.addEventListener('play', () => { $('.play').textContent = 'Pause'; });
  video.addEventListener('pause', () => { $('.play').textContent = 'Play';
    if (wanted === null && !video.ended) go(frame); });
  $('.speed').addEventListener('change', speed);
  slider.max = last;
  slider.addEventListener('input', () => go(parseInt(slider.value)));
  root.querySelectorAll('[data-by]').forEach(b =>
    b.addEventListener('click', () => step(parseInt(b.dataset.by))));
  root.querySelectorAll('[data-layer]').forEach(b => b.addEventListener('change', () => draw(frame)));
  const hop = way => {
    const t = D.times[wanted ?? frame], hits = D.swings.map(hitOf).sort((a, b) => a - b);
    const to = way > 0 ? hits.find(h => nearest(h) > nearest(t))
                       : hits.reverse().find(h => nearest(h) < nearest(t));
    if (to !== undefined) go(nearest(to)); };
  root.querySelectorAll('[data-hop]').forEach(b =>
    b.addEventListener('click', () => hop(parseInt(b.dataset.hop))));
  document.addEventListener('keydown', e => {
    if (e.metaKey || e.ctrlKey || e.altKey || /^(SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
    const box = root.getBoundingClientRect();
    if (box.bottom < 0 || box.top > innerHeight) return;       // reading further down the page
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight')
      step((e.key === 'ArrowLeft' ? -1 : 1) * (e.shiftKey ? 10 : 1));
    else if (e.key === ' ' && !/^(BUTTON|INPUT|A|SUMMARY)$/.test(e.target.tagName)) toggle();
    else return;
    e.preventDefault(); });

  // Links elsewhere in the report (#swing-3) open that swing here.
  const linked = () => {
    const m = /^#swing-(\d+)$/.exec(location.hash), s = m && D.swings.find(s => s.id === +m[1]);
    if (s) { root.scrollIntoView(); go(nearest(hitOf(s))); } return !!s; };
  window.addEventListener('hashchange', linked);
  document.addEventListener('click', e => {                     // the same link twice
    const a = e.target.closest('a[href^="#swing-"]');
    if (a && a.getAttribute('href') === location.hash) linked(); });
  const size = () => {
    const box = $('.stage').getBoundingClientRect(), r = window.devicePixelRatio || 1;
    canvas.width = Math.round(box.width * r); canvas.height = Math.round(box.height * r); draw(frame); };
  new ResizeObserver(size).observe($('.stage'));
  line(); table();
  const begin = () => { if (!linked()) go(0); };
  if (video.readyState >= 1) begin(); else video.addEventListener('loadedmetadata', begin, {once: true});
  video.addEventListener('error', () => { $('.where').textContent =
    'The video could not be opened. Keep player.mp4 in the same folder as this report.'; });
});
"""


STALE = ('<div class="stale warn" hidden>Made before the corrections you just marked in the player. '
         '<a href="#player">Update the report</a>.</div>')


def contact_frames(sheet: str, guessed: bool) -> str:
    """The contact frames section: the run's own picture, until the page draws live ones."""
    note = ('<p class="meta guess-note">Frames marked <strong>guess</strong> are where the wrist '
            "was fastest, usually a few frames before the ball is hit. At the real hit the racket "
            "has caught up with the hand.</p>") if guessed else ""
    return (STALE.replace('class="stale', 'class="stale sheet-stale') + note
            + f'<img class="sheet-made" src="{html.escape(sheet)}" alt="Contact frame of every swing">'
            '<div id="contact-frames" hidden></div>')


def section(data: dict, *, run: dict, rubric: str) -> str:
    """The player as a piece of the report page."""
    blob = {**data, "run": str(run.get("run_id") or ""), "rubric": rubric,
            "again": again_command(run)}
    text = json.dumps(blob, separators=(",", ":")).replace("<", "\\u003c")
    w, h = data["width"], data["height"]
    layers = "".join(
        f'<label><input type="checkbox" data-layer="{key}" checked>{name}</label>'
        for key, name in (("skeleton", "Skeleton"), ("racket", "Racket"), ("ball", "Ball"),
                          ("trail", "Wrist trail")))
    speeds = "".join(f'<option value="{v}"{" selected" if v == 0.25 else ""}>{name}</option>'
                     for v, name in ((1, "Real speed"), (0.5, "1/2 speed"), (0.25, "1/4 speed"),
                                     (0.125, "1/8 speed"), (0.0625, "1/16 speed")))
    return (
        '<h2>Watch your swings</h2><div class="player" id="player">'
        f'<div class="stage" style="aspect-ratio:{w}/{h};max-width:calc(75vh * {w / h:.4f})">'
        f'<video src="{html.escape(data["video"])}" muted playsinline preload="auto"></video>'
        "<canvas></canvas></div>"
        '<div class="line"></div><input type="range" min="0" value="0" step="1" aria-label="Frame">'
        '<div class="row"><button type="button" class="play main">Play</button>'
        f'<select class="speed" aria-label="Speed">{speeds}</select>'
        '<button type="button" data-by="-10">−10</button>'
        '<button type="button" data-by="-1">−1 frame</button>'
        '<button type="button" data-by="1">+1 frame</button>'
        '<button type="button" data-by="10">+10</button>'
        '<button type="button" data-hop="-1">Previous hit</button>'
        '<button type="button" data-hop="1">Next hit</button></div>'
        f'<div class="row">{layers}</div>'
        '<div class="now"><div class="where"></div><div class="about meta"></div></div>'
        '<div class="warn guesses" hidden><b></b> Guesses are usually early: the tool takes the '
        "moment the wrist is fastest, and the racket arrives after that. Step to the frame where "
        "the ball meets the strings and mark it.</div>"
        '<div class="row"><button type="button" class="mark main">This is the hit</button>'
        '<button type="button" class="clear" hidden>Undo this mark</button>'
        '<span class="count meta"></span></div>'
        '<div class="said" role="status" hidden></div>'
        '<div class="row"><label><input type="checkbox" class="fix">Correct the labels</label>'
        '<span class="fixes" hidden><button type="button" class="undo">Undo</button> '
        '<button type="button" class="reset">Reset this frame</button> '
        '<button type="button" class="box-add">Add racket box</button> '
        '<button type="button" class="box-drop">Remove racket box</button> '
        '<button type="button" class="to-top">Go to top of backswing</button>'
        '<p class="meta">Drag a skeleton point, or the racket box or its corners. Click a faint point if it is '
        "already right, so it counts. A change holds "
        "for this frame only. Most measurements are read at the hit, so mark the hit first and "
        "correct that frame. For the racket note, correct the top of the backswing.</p></span></div>"
        '<div class="hits scroll"><table><thead><tr><th>Swing</th><th>Tool\'s guess</th>'
        "<th>Your hit</th><th>Moved</th><th>Elbow</th><th>Front knee</th><th>Trunk</th></tr></thead>"
        '<tbody></tbody></table><p class="meta">Angles are read at the hit, and change here as soon '
        "as you correct it. * means the tool could not see those joints well.</p></div>"
        '<div class="next" hidden><strong>Your corrections are in this player and the contact '
        "frames, but not in the rest of the report yet.</strong>To update the medians, charts and verdicts, download "
        "them and run the command that appears."
        '<div class="row"><button type="button" class="save main">Download corrections</button></div>'
        '<div class="after" hidden><p class="meta">Saved. Run this from the same folder as before '
        "(change the path if your browser saves elsewhere). It opens a new report:</p>"
        "<code></code></div></div>"
        '<div class="settled said" hidden>✓ This report was measured with your corrections.</div>'
        '<p class="meta">Keys: left and right arrows step one frame, with Shift ten; space plays '
        "and pauses. The numbered buttons above the slider are your swings: click one to go to its hit, or drag it to move the hit. Faint joints are ones "
        "the tool could not see well.</p></div>"
        f'<script type="application/json" id="player-data">{text}</script>'
        f"<script>{SCRIPT}</script>")
