"""The labelling page (FR-17): a coach or the player labels a run's swings.

``swing label <run>`` writes ``label.html`` (and ``labels_template.json``)
into the run folder. The page shows each swing's clip, a verdict choice per
rubric check, a "good rep" box and a way to mark the exact frame of the hit,
and downloads ``labels.json`` in the format ``swing calibrate`` reads. It runs
offline in any browser; nothing is sent anywhere.

The tool's own verdicts are deliberately not shown: labels must be blind, or
AC-10 would partly measure agreement with the tool rather than the coach.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from .rubric import Rubric

CSS = """
:root { --bg:#fff; --fg:#1b1f24; --muted:#5b6470; --line:#d9dde3; --card:#f5f7fa;
        --accent:#c2410c; }
@media (prefers-color-scheme: dark) { :root { --bg:#14171b; --fg:#e7eaee; --muted:#9aa3ae;
  --line:#2c323a; --card:#1c2026; --accent:#fb923c; } }
body { margin:0; background:var(--bg); color:var(--fg);
       font:15px/1.5 system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
main { max-width:1040px; margin:0 auto; padding:24px 16px 96px; }
h1 { font-size:22px; margin:0 0 4px; } .meta { color:var(--muted); }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px;
        padding:12px; margin:12px 0; }
.grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:6px 16px; }
label { display:block; } select, input[type=text] { font:inherit; padding:4px; max-width:100%; }
video { display:block; max-width:100%; max-height:70vh; margin:8px 0; border-radius:6px; }
.bar { position:fixed; bottom:0; left:0; right:0; background:var(--card);
       border-top:1px solid var(--line); padding:10px 16px; }
.step { display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin:8px 0; }
.step input[type=range] { flex:1 1 220px; }
.step button { background:var(--line); color:var(--fg); }
.step button.mark { background:var(--accent); color:#fff; }
button { font:inherit; padding:6px 14px; background:var(--accent); color:#fff; border:0;
         border-radius:6px; cursor:pointer; }
"""

SCRIPT = """
function collect() {
  const out = {labeller: document.getElementById('labeller').value,
               name: document.getElementById('name').value,
               rubric: RUBRIC, run: RUN, swings: []};
  document.querySelectorAll('[data-contact]').forEach(card => {
    const verdicts = {};
    card.querySelectorAll('select[data-check]').forEach(s => {
      if (s.value) verdicts[s.dataset.check] = s.value; });
    const good = card.querySelector('input[type=checkbox]').checked;
    const hit = card.dataset.hit ? parseFloat(card.dataset.hit) : null;
    if (Object.keys(verdicts).length || good || hit !== null)
      out.swings.push({contact: parseFloat(card.dataset.contact), hit, good_rep: good, verdicts});
  });
  return out;
}
function refresh() {
  const data = collect();
  document.getElementById('count').textContent =
    data.swings.length + ' swing(s) labelled, ' +
    data.swings.filter(s => s.hit !== null).length + ' hit(s) marked';
}
function stepper(card) {
  const {fps, times} = JSON.parse(card.dataset.frames);
  const video = card.querySelector('video'), slider = card.querySelector('input[type=range]');
  const where = card.querySelector('.where'), state = card.querySelector('.state');
  const clear = card.querySelector('.clear');
  const clamp = i => Math.max(0, Math.min(times.length - 1, i));
  // The frame on screen. A seek aims at the middle of a frame, so floor() is safe.
  const now = () => clamp(Math.floor(video.currentTime * fps + 1e-3));
  const show = () => { slider.value = now(); where.textContent = times[now()].toFixed(3) + ' s'; };
  const go = i => { video.pause(); video.currentTime = (clamp(i) + 0.5) / fps; };
  const mark = t => {
    if (t === null) delete card.dataset.hit; else card.dataset.hit = t;
    state.textContent = t === null ? 'Hit not marked' : 'Hit marked at ' + t.toFixed(3) + ' s';
    clear.hidden = t === null; refresh();
  };
  const guess = parseFloat(card.dataset.contact);
  let start = 0;
  times.forEach((t, i) => { if (Math.abs(t - guess) < Math.abs(times[start] - guess)) start = i; });
  slider.max = times.length - 1;
  slider.addEventListener('input', () => go(parseInt(slider.value)));
  card.querySelectorAll('[data-by]').forEach(b =>
    b.addEventListener('click', () => go(now() + parseInt(b.dataset.by))));
  card.querySelector('.mark').addEventListener('click', () => { video.pause(); mark(times[now()]); });
  clear.addEventListener('click', () => mark(null));
  video.addEventListener('seeked', show); video.addEventListener('timeupdate', show);
  if (video.readyState >= 1) go(start);
  else video.addEventListener('loadedmetadata', () => go(start), {once: true});
  mark(null);
}
function download() {
  const blob = new Blob([JSON.stringify(collect(), null, 2)], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'labels.json'; a.click();
}
document.addEventListener('change', refresh); refresh();
document.querySelectorAll('[data-frames]').forEach(stepper);
"""


def _e(s) -> str:
    return html.escape(str(s))


def labellable(rubric: Rubric) -> list[dict]:
    return [c for c in rubric.checks if not c.get("not_assessed")]


def template(doc: dict, rubric: Rubric, run_id: str) -> dict:
    return {"labeller": "player", "name": "", "rubric": rubric.key, "run": run_id,
            "swings": [{"contact": s["events"]["contact"], "hit": None, "good_rep": False,
                        "verdicts": {c["id"]: None for c in labellable(rubric)}}
                       for s in doc["swings"]
                       if s.get("events") and s["candidate"]["status"] != "rejected"]}


STEPPER = (
    '<div class="step"><button type="button" data-by="-10">−10</button>'
    '<button type="button" data-by="-1">−1 frame</button>'
    '<input type="range" min="0" value="0" step="1" aria-label="Frame">'
    '<button type="button" data-by="1">+1 frame</button>'
    '<button type="button" data-by="10">+10</button></div>'
    '<div class="step"><button type="button" class="mark">This is the hit</button>'
    '<span class="where meta"></span><strong class="state"></strong>'
    '<button type="button" class="clear" hidden>Clear</button></div>')


def page(doc: dict, rubric: Rubric, run_id: str, clips: dict[int, str],
         frames: dict[int, dict] | None = None) -> str:
    """``frames`` holds, for swings that can be stepped through, ``{"fps", "times"}``."""
    checks = labellable(rubric)
    cards = []
    for s in doc["swings"]:
        if not s.get("events") or s["candidate"]["status"] == "rejected":
            continue
        clip = clips.get(s["id"])
        video = (f'<video src="{_e(clip)}" controls muted playsinline preload="metadata">'
                 "</video>") if clip else '<p class="meta">No clip (run without --no-render).</p>'
        selects = "".join(
            f'<label>{_e(c["name"])} <span class="meta">— {_e(c["standard"])}</span><br>'
            f'<select data-check="{_e(c["id"])}"><option value="">not labelled</option>'
            '<option value="meets">Meets</option><option value="needs_work">Needs work</option>'
            '<option value="cannot_assess">Can&#39;t assess</option></select></label>'
            for c in checks)
        steps = (frames or {}).get(s["id"]) if clip else None
        attr = f' data-frames="{_e(json.dumps(steps))}"' if steps else ""
        cards.append(f'<div class="card" data-contact="{s["events"]["contact"]}"{attr}>'
                     f'<strong>Swing #{s["id"]}</strong> <span class="meta">tool\'s guess '
                     f'{s["events"]["contact"]:.3f} s · {_e(s["candidate"]["status"])}</span>'
                     f"{video}{STEPPER if steps else ''}<label><input type=\"checkbox\"> Good rep (use it as the "
                     f'reference for this player)</label><div class="grid">{selects}</div></div>')
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>Label swings</title><style>{CSS}</style></head><body><main>"
            f"<h1>Label swings</h1><p class='meta'>Run {_e(run_id)} · rubric {_e(rubric.key)}. "
            "Watch each swing and judge it against the standard. The tool's own verdicts are "
            "hidden on purpose, so these labels can test it fairly. Leave a check blank if you "
            "didn't judge it; choose Can't assess if the clip can't show it.</p>"
            "<p class='meta'>Mark the hit: step to the first frame where the ball touches the "
            "strings and press This is the hit. Each clip opens at the tool's guess, which is "
            "usually a few frames early. The arm and contact checks depend on it.</p>"
            '<p><label>Labelled by <select id="labeller"><option value="player">the player</option>'
            '<option value="coach">a coach</option></select></label> '
            '<label>Name <input type="text" id="name"></label></p>'
            + "".join(cards) +
            '</main><div class="bar"><button onclick="download()">Download labels.json</button> '
            '<span class="meta" id="count"></span></div>'
            f"<script>const RUBRIC = {json.dumps(rubric.key)}; const RUN = {json.dumps(run_id)};"
            f"{SCRIPT}</script></body></html>")


def write(run_dir: Path, rubric: Rubric) -> tuple[Path, Path]:
    doc = json.loads((run_dir / "swings.json").read_text(encoding="utf-8"))
    clips, frames = {}, {}
    for s in doc["swings"]:
        stem = f"swings/{s['id']:02d}"
        times = run_dir / f"{stem}_label.json"
        if times.is_file() and (run_dir / f"{stem}_label.mp4").is_file():
            clips[s["id"]] = f"{stem}_label.mp4"
            frames[s["id"]] = json.loads(times.read_text(encoding="utf-8"))
        elif (run_dir / f"{stem}.mp4").is_file():       # a run from before hits could be marked
            clips[s["id"]] = f"{stem}.mp4"
    html_path = run_dir / "label.html"
    html_path.write_text(page(doc, rubric, run_dir.name, clips, frames), encoding="utf-8")
    tmpl = run_dir / "labels_template.json"
    tmpl.write_text(json.dumps(template(doc, rubric, run_dir.name), indent=2))
    return html_path, tmpl
