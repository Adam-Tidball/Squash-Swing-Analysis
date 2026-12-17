"""``report.html`` and ``overlay_curves.svg`` (M3).

The report follows the RFP's order: technique priorities, session medians,
changes against the baseline, the most different swings, then data-quality
warnings. Priorities need the rubric (M4) and changes need a baseline (M5);
until then the report says so instead of leaving a gap that reads as "no
problems". Charts are inline SVG, so the page is one self-contained file
beside the videos it links to.
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np

from .metrics import offsets

LABELS = {
    "swing_duration_ms": "Swing duration",
    "peak_wrist_speed": "Peak wrist speed",
    "kinetic_chain_gaps_ms.hips->shoulders": "Chain gap: hips → shoulders",
    "kinetic_chain_gaps_ms.shoulders->elbow": "Chain gap: shoulders → elbow",
    "kinetic_chain_gaps_ms.elbow->wrist": "Chain gap: elbow → wrist",
    "elbow_angle_at_contact": "Elbow angle at contact",
    "front_knee_angle_at_contact": "Front knee angle at contact",
    "trunk_lean_at_contact": "Trunk lean at contact",
    "contact_offset.x": "Contact point, sideways (image)",
    "contact_offset.up": "Contact point, height above hips",
    "lunge_depth": "Lunge depth (hip drop)",
    "stride_length": "Stride length",
}
UNITS = {
    "swing_duration_ms": "ms", "peak_wrist_speed": "torso/s",
    "elbow_angle_at_contact": "°", "front_knee_angle_at_contact": "°",
    "trunk_lean_at_contact": "°", "lunge_depth": "torso", "stride_length": "torso",
}

CSS = """
:root { --bg:#ffffff; --fg:#1b1f24; --muted:#5b6470; --line:#d9dde3; --card:#f5f7fa;
        --warn:#9a5b00; --warn-bg:#fff4e0; --accent:#c2410c; --swing:#8a94a3; }
@media (prefers-color-scheme: dark) { :root { --bg:#14171b; --fg:#e7eaee; --muted:#9aa3ae;
        --line:#2c323a; --card:#1c2026; --warn:#f0b35a; --warn-bg:#2b2316; --accent:#fb923c;
        --swing:#6b7480; } }
body { margin:0; background:var(--bg); color:var(--fg);
       font:15px/1.5 system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
main { max-width:1040px; margin:0 auto; padding:24px 16px 64px; }
h1 { font-size:24px; margin:0 0 4px; } h2 { font-size:18px; margin:32px 0 8px; }
.meta { color:var(--muted); margin-bottom:16px; }
.note { background:var(--card); border:1px solid var(--line); border-radius:8px;
        padding:12px 14px; }
.warn { background:var(--warn-bg); color:var(--warn); border-radius:8px;
        padding:10px 14px; margin:6px 0; }
table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line);
         vertical-align:top; }
th { color:var(--muted); font-weight:600; font-size:13px; }
td.num, th.num { text-align:right; } .low { color:var(--muted); }
.scroll { overflow-x:auto; }
.cards { display:grid; grid-template-columns:repeat(auto-fit, minmax(300px, 1fr)); gap:12px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px; }
video, img { max-width:100%; border-radius:6px; }
svg text { fill:var(--muted); font-size:11px; }
"""


def _e(s) -> str:
    return html.escape(str(s))


def _num(v, places: int = 1) -> str:
    if v is None:
        return "—"
    text = f"{v:.{places}f}"
    return text[1:] if text.startswith("-") and float(text) == 0 else text   # no "-0.0"


def _places(name: str) -> int:
    """Torso-length values need two decimals; angles, ms and speeds one."""
    return 2 if _unit(name) == "torso" else 1


def _unit(name: str) -> str:
    base = name.split(".")[0]
    if base.startswith("kinetic_chain_gaps"):
        return "ms"
    if base == "contact_offset":
        return "torso"
    return UNITS.get(base, "")


# ── charts ───────────────────────────────────────────────────────────────────
def _polyline(xs, ys, sx, sy, color: str, width: float, opacity: float = 1.0) -> str:
    pts = [f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys, strict=True)
           if np.isfinite(x) and np.isfinite(y)]
    if len(pts) < 2:
        return ""
    return (f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-opacity="{opacity}"/>')


def curves_svg(curves: dict[int, dict], highlight: set[int]) -> str:
    """The two charts as HTML cards for the report."""
    speed_chart, path_chart = charts(curves, highlight, attrs='width="100%"')
    return f'<div class="cards"><div class="card">{speed_chart}</div>' \
           f'<div class="card">{path_chart}</div></div>'


def charts(curves: dict[int, dict], highlight: set[int], *, attrs: str = "",
           attrs2: str | None = None) -> tuple[str, str]:
    """Wrist speed around contact, and the wrist path, one line per swing."""
    w, h, m = 480, 280, 36
    off = offsets()
    speeds = {sid: c["speed"] for sid, c in curves.items() if c.get("speed") is not None}
    paths = {sid: c["path"] for sid, c in curves.items() if c.get("path") is not None}
    vmax = max([float(np.nanmax(s)) for s in speeds.values() if np.isfinite(s).any()] or [1.0])

    def chart(title, body, xlabel, ylabel, extra):
        return (f'<svg viewBox="0 0 {w} {h}" {extra} role="img" aria-label="{_e(title)}">'
                f'<text x="{m}" y="16">{_e(title)}</text>'
                f'<line x1="{m}" y1="{h - m}" x2="{w - 8}" y2="{h - m}" stroke="currentColor" '
                f'stroke-opacity="0.3"/><line x1="{m}" y1="24" x2="{m}" y2="{h - m}" '
                f'stroke="currentColor" stroke-opacity="0.3"/>'
                f'<text x="{w - 8}" y="{h - 8}" text-anchor="end">{_e(xlabel)}</text>'
                f'<text x="4" y="34">{_e(ylabel)}</text>{body}</svg>')

    sx = lambda x: m + (x - off[0]) / (off[-1] - off[0]) * (w - m - 8)   # noqa: E731
    sy = lambda y: (h - m) - y / vmax * (h - m - 28)                     # noqa: E731
    body = [f'<line x1="{sx(0):.1f}" y1="24" x2="{sx(0):.1f}" y2="{h - m}" '
            f'stroke="var(--accent)" stroke-dasharray="4 4"/>'
            f'<text x="{sx(0) + 4:.1f}" y="34">contact</text>']
    for sid, s in sorted(speeds.items(), key=lambda kv: kv[0] in highlight):
        hot = sid in highlight
        body.append(_polyline(off, s, sx, sy, "var(--accent)" if hot else "var(--swing)",
                              2.2 if hot else 1.2, 1.0 if hot else 0.6))
    speed_chart = chart("Hitting-wrist speed around contact", "".join(body),
                        f"{off[0]:+.1f} s … {off[-1]:+.1f} s from contact", "torso/s", attrs)

    allp = [p for p in paths.values()]
    if allp:
        stack = np.concatenate(allp)
        xs, ys = stack[:, 0][np.isfinite(stack[:, 0])], stack[:, 1][np.isfinite(stack[:, 1])]
        x0, x1 = (float(xs.min()), float(xs.max())) if xs.size else (-1.0, 1.0)
        y0, y1 = (float(ys.min()), float(ys.max())) if ys.size else (-1.0, 1.0)
    else:
        x0, x1, y0, y1 = -1.0, 1.0, -1.0, 1.0
    span = max(x1 - x0, y1 - y0, 1e-6)
    px = lambda x: m + (x - x0) / span * (h - m - 28)                     # noqa: E731
    py = lambda y: (h - m) - (y - y0) / span * (h - m - 28)               # noqa: E731
    body = []
    for sid, p in sorted(paths.items(), key=lambda kv: kv[0] in highlight):
        hot = sid in highlight
        body.append(_polyline(p[:, 0], p[:, 1], px, py, "var(--accent)" if hot else "var(--swing)",
                              2.2 if hot else 1.2, 1.0 if hot else 0.6))
    path_chart = chart("Wrist path relative to the hips (same scale both axes)", "".join(body),
                       "torso lengths, image x", "up", attrs if attrs2 is None else attrs2)
    return speed_chart, path_chart


# ── the page ─────────────────────────────────────────────────────────────────
def build(*, run: dict, doc: dict, curves: dict[int, dict], files: dict) -> str:
    """The report page. ``files``: relative paths of the video, clips and sheet."""
    session = doc.get("session") or {}
    swings = doc["swings"]
    by_id = {s["id"]: s for s in swings}
    labelled = [s for s in swings if s.get("events")]
    accepted = [s for s in labelled if s["candidate"]["status"] == "accepted"]
    cap = run.get("capture", {})
    src = run.get("source") or {}
    timing = (src.get("timing") or {}).get("verdict", "?")
    most = session.get("most_different") or []
    highlight = {d["id"] for d in most}
    parts = []

    parts.append(f"<h1>{_e(Path(src.get('path', 'clip')).name)}</h1>")
    parts.append(f'<div class="meta">{_e(cap.get("stroke"))} · {_e(cap.get("view"))} view · '
                 f'{_e(cap.get("hand"))}-handed · clock {_e(timing)} · '
                 f'{_e(src.get("real_fps"))} fps · run {_e(run.get("run_id"))} · '
                 f'{len(accepted)} swings measured, '
                 f'{doc["counts"]["uncertain"]} uncertain, {doc["counts"]["rejected"]} rejected'
                 "</div>")

    parts.append("<h2>Technique priorities</h2>")
    parts.append('<div class="note">Not assessed yet. The coaching rubric and its verdicts '
                 "arrive in M4, after calibration against a coach's labels (AC-10). Nothing in "
                 "this report is a technique judgement; it measures the body, not the shot."
                 "</div>")

    parts.append("<h2>Session medians</h2>")
    meds, sds, counts = (session.get("medians") or {}, session.get("consistency_sd") or {},
                         session.get("counts") or {})
    if meds:
        rows = "".join(
            f"<tr><td>{_e(LABELS.get(k, k))}</td><td class='num'>{_num(meds[k], _places(k))}</td>"
            f"<td class='num'>{_num(sds.get(k), _places(k))}</td><td>{_e(_unit(k))}</td>"
            f"<td class='num'>{counts.get(k, 0)}</td></tr>"
            for k in sorted(meds, key=lambda k: list(LABELS).index(k) if k in LABELS else 99))
        parts.append('<div class="scroll"><table><tr><th>Metric</th><th class="num">Median</th>'
                     '<th class="num">Swing-to-swing SD</th><th>Unit</th>'
                     '<th class="num">Swings</th></tr>'
                     f"{rows}</table></div>")
        spread = session.get("wrist_path_spread")
        if spread is not None:
            parts.append(f'<p class="meta">Wrist-path spread around contact: '
                         f"{_num(spread, 2)} torso lengths (lower is more repeatable).</p>")
        parts.append('<p class="meta">2D estimates from one fixed view: comparable across '
                     "swings and sessions with the same setup, not absolute angles. Low-confidence "
                     "values are left out of these figures.</p>")
    else:
        parts.append('<div class="note">No swing could be measured.</div>')

    parts.append("<h2>Changes against your baseline</h2>")
    parts.append('<div class="note">No baseline yet. Saving a baseline and comparing sessions '
                 "with the same setup arrive in M5 (<code>swing baseline</code>, "
                 "<code>swing compare</code>).</div>")

    parts.append("<h2>Most different swings</h2>")
    if most:
        cards = []
        for d in most:
            s = by_id[d["id"]]
            ms = s.get("metrics") or {}
            what = ", ".join(LABELS.get(k, k) for k in d["most_unlike_session"])
            clip = files.get("clips", {}).get(d["id"])
            video = (f'<video src="{_e(clip)}" controls muted playsinline preload="metadata">'
                     "</video>") if clip else ""
            cards.append(f'<div class="card"><strong>Swing #{d["id"]}</strong> · contact '
                         f'{_num(s["events"]["contact"], 3)} s<br>'
                         f'<span class="meta">Most unlike the session in: {_e(what)}</span>'
                         f"{video}<div class='meta'>{_e(_brief(ms))}</div></div>")
        parts.append(f'<div class="cards">{"".join(cards)}</div>')
    elif len(accepted) < 4:
        parts.append('<div class="note">Needs at least four measured swings.</div>')
    else:
        parts.append('<div class="note">No swing stands out: every swing is within one '
                     "median absolute deviation of the session on average.</div>")

    parts.append("<h2>Wrist curves</h2>")
    parts.append(curves_svg(curves, highlight))
    parts.append('<p class="meta">Each line is one swing, aligned on its contact. The most '
                 "different swings are highlighted.</p>")

    if files.get("contact_sheet"):
        parts.append("<h2>Contact frames</h2>")
        parts.append(f'<img src="{_e(files["contact_sheet"])}" alt="Contact frame of every swing">')

    parts.append("<h2>Every swing</h2>")
    rows = []
    for s in swings:
        ev, ms = s.get("events"), s.get("metrics") or {}
        flags = list(s["candidate"]["reasons"]) + (ev["flags"] if ev else [])
        lows = [LABELS.get(k, k) for k, m in ms.items()
                if isinstance(m, dict) and m.get("low_confidence") and k != "rotation_proxy"]
        if lows:
            flags.append("low confidence: " + ", ".join(lows))
        clip = files.get("clips", {}).get(s["id"])
        link = f'<a href="{_e(clip)}">clip</a>' if clip else ""
        rows.append(f"<tr><td>#{s['id']}</td><td>{_e(s['candidate']['status'])}</td>"
                    f"<td class='num'>{_num(ev['contact'], 3) if ev else '—'}</td>"
                    f"<td>{_e(_brief(ms))}</td><td>{link}</td>"
                    f"<td class='low'>{_e('; '.join(flags))}</td></tr>")
    parts.append('<div class="scroll"><table><tr><th>Swing</th><th>Status</th><th>Contact (s)</th>'
                 f"<th>Measures</th><th></th><th>Notes</th></tr>{''.join(rows)}</table></div>")

    parts.append("<h2>Data quality</h2>")
    warns = [c for c in run.get("checks", []) if c["level"] in ("warn", "error")]
    for c in warns:
        parts.append(f'<div class="warn">{_e(c["id"])}: {_e(c["message"])}</div>')
    relocks = (doc.get("player_lock") or {}).get("relocks") or []
    if relocks:
        parts.append(f'<div class="warn">The player lock was re-acquired {len(relocks)} time(s), '
                     f"at {_e(', '.join(f'{t:.2f} s' for t in relocks))}: check those moments "
                     "in the video for a swapped person.</div>")
    if doc["counts"]["uncertain"]:
        parts.append(f'<div class="warn">{doc["counts"]["uncertain"]} swing(s) are uncertain '
                     "(the wrist was poorly seen) and are not in the session figures.</div>")
    parts.append('<div class="note">The rotation proxy is always low confidence: apparent '
                 "shoulder and hip width in 2D mixes turning with camera angle. Contact is the "
                 "peak-wrist-speed proxy unless a manual contact was given.</div>")
    if files.get("annotated"):
        parts.append(f'<p><a href="{_e(files["annotated"])}">Annotated video of the whole clip</a>'
                     "</p>")

    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>Swing report</title><style>{CSS}</style></head><body><main>"
            + "".join(parts) + "</main></body></html>")


def _brief(ms: dict) -> str:
    def v(name, fmt):
        m = ms.get(name) or {}
        x = m.get("value")
        if x is None or isinstance(x, (dict, list)):
            return "—"
        return fmt.format(x) + ("*" if m.get("low_confidence") else "")
    return (f"elbow {v('elbow_angle_at_contact', '{:.0f}°')}, "
            f"front knee {v('front_knee_angle_at_contact', '{:.0f}°')}, "
            f"trunk {v('trunk_lean_at_contact', '{:.0f}°')}, "
            f"wrist {v('peak_wrist_speed', '{:.1f}')} torso/s, "
            f"{v('swing_duration_ms', '{:.0f}')} ms"
            + (" (* low confidence)" if any(isinstance(m, dict) and m.get("low_confidence")
                                            for k, m in ms.items() if k != "rotation_proxy")
               else ""))


def write(run_dir: Path, *, run: dict, doc: dict, curves: dict[int, dict], files: dict) -> Path:
    most = {d["id"] for d in (doc.get("session") or {}).get("most_different") or []}
    speed_chart, path_chart = charts(curves, most, attrs='x="0" y="0" width="480" height="280"',
                                     attrs2='x="490" y="0" width="480" height="280"')
    (run_dir / "overlay_curves.svg").write_text(
        "<?xml version='1.0' encoding='utf-8'?>"
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 970 280' "
        "style='--accent:#c2410c;--swing:#8a94a3;color:#5b6470'>"
        "<style>text{fill:#5b6470;font:11px sans-serif}</style>"
        f"{speed_chart}{path_chart}</svg>")
    out = run_dir / "report.html"
    out.write_text(build(run=run, doc=doc, curves=curves, files=files))
    return out

