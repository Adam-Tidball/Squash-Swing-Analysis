"""M3: metrics on synthetic keypoints with known geometry (AC-8), rendering, report."""

from __future__ import annotations

import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from swing import backends, cli, config, metrics, render, report
from swing.backends.fake import FakePose
from swing.events import SwingEvents
from swing.track import PlayerTrack, player_track
from swing.upstream.skeleton import INDEX as J

HAS_FFMPEG = bool(shutil.which("ffmpeg"))
FPS = 240


# ── a player with exact, known geometry ──────────────────────────────────────
def geometry(t: float) -> dict[str, tuple[float, float]]:
    """Pixels. Torso exactly 100 px; at contact (t = 0.5 s): elbow 90°, trunk
    lean 30°, left knee 120°, right knee 170°, hips 20 px lower than at 0.2 s."""
    drop = 20 * np.clip((t - 0.2) / 0.3, 0, 1)
    hip = np.array([500.0, 500.0 + drop])
    lean = np.radians(30)
    sh = hip + 100 * np.array([np.sin(lean), -np.cos(lean)])
    pts = {"left_hip": hip + (-10, 0), "right_hip": hip + (10, 0),
           "left_shoulder": sh + (-10, 0), "right_shoulder": sh + (10, 0)}
    rs = pts["right_shoulder"]
    pts["right_elbow"] = rs + (0, 100)                   # straight down from the shoulder
    pts["right_wrist"] = pts["right_elbow"] + (100, 0)   # then straight across: 90°
    pts["left_elbow"] = pts["left_shoulder"] + (0, 80)
    pts["left_wrist"] = pts["left_elbow"] + (0, 60)

    def leg(h, angle_deg, direction):
        knee = h + (0, 120)
        a = np.radians(180 - angle_deg) * direction
        ankle = knee + 120 * np.array([np.sin(a), np.cos(a)])
        return knee, ankle
    pts["left_knee"], pts["left_ankle"] = leg(pts["left_hip"], 120, -1)
    pts["right_knee"], pts["right_ankle"] = leg(pts["right_hip"], 170, 1)
    pts["nose"] = sh + (0, -40)
    for n in ("left_eye", "right_eye", "left_ear", "right_ear"):
        pts[n] = pts["nose"]
    return pts


def player(times=None, *, scores=None, hide=()) -> PlayerTrack:
    times = np.arange(0, 1, 1 / FPS) if times is None else times
    xy = np.full((times.size, 17, 2), np.nan)
    for i, t in enumerate(times):
        for name, p in geometry(float(t)).items():
            if name not in hide:
                xy[i, J[name]] = p
    boxes = np.tile([0.3, 0.1, 0.4, 0.8], (times.size, 1))
    return PlayerTrack(times=times, xy=xy, scores=scores, boxes=boxes, width=1000, height=1000)


EV = SwingEvents(start=0.2, backswing_top=0.3, contact=0.5, end=0.7, peak_speed=12.0)


def test_angle_is_the_angle_at_the_middle_point():
    o = np.array([0.0, 0.0])
    assert metrics.angle(np.array([1.0, 0]), o, np.array([0, 1.0])) == pytest.approx(90)
    assert metrics.angle(np.array([1.0, 0]), o, np.array([-1.0, 0])) == pytest.approx(180)


def test_known_geometry_gives_known_metrics():
    m = metrics.swing_metrics(player(), EV, hand="right")
    assert m["elbow_angle_at_contact"].value == pytest.approx(90, abs=0.01)
    assert m["trunk_lean_at_contact"].value == pytest.approx(30, abs=0.01)
    knee = m["front_knee_angle_at_contact"]
    assert knee.value == pytest.approx(120, abs=0.01) and "(left)" in knee.flags[0]
    assert m["lunge_depth"].value == pytest.approx(0.2, abs=1e-6)       # 20 px / 100 px torso
    assert m["swing_duration_ms"].value == pytest.approx(500)
    hips = geometry(0.5)["left_hip"] / 2 + geometry(0.5)["right_hip"] / 2
    wrist = geometry(0.5)["right_wrist"]
    assert m["contact_offset"].value["x"] == pytest.approx((wrist[0] - hips[0]) / 100)
    assert m["contact_offset"].value["up"] == pytest.approx(-(wrist[1] - hips[1]) / 100)
    stride = np.linalg.norm(geometry(0.5)["left_ankle"] - geometry(0.5)["right_ankle"]) / 100
    assert m["stride_length"].value == pytest.approx(stride)
    assert not m["elbow_angle_at_contact"].low_confidence


def test_low_scores_mark_low_confidence_and_leave_the_statistics():
    t = np.arange(0, 1, 1 / FPS)
    scores = np.ones((t.size, 17))
    scores[:, J["right_elbow"]] = 0.3
    m = {k: v.as_dict() for k, v in
         metrics.swing_metrics(player(t, scores=scores), EV, hand="right").items()}
    assert m["elbow_angle_at_contact"]["low_confidence"]
    assert m["elbow_angle_at_contact"]["value"] == pytest.approx(90, abs=0.01)  # still shown
    assert "elbow_angle_at_contact" not in metrics.scalars(m)
    assert "trunk_lean_at_contact" in metrics.scalars(m)


def test_unseen_joint_gives_no_value_and_says_why():
    m = metrics.swing_metrics(player(hide=("right_wrist",)), EV, hand="right")
    assert m["elbow_angle_at_contact"].value is None
    assert "right_wrist not seen" in m["elbow_angle_at_contact"].flags[0]


def test_rotation_proxy_is_always_low_confidence():
    m = metrics.swing_metrics(player(), EV, hand="right")
    assert m["rotation_proxy"].low_confidence and "by design" in m["rotation_proxy"].flags[0]


def chain_track(peaks: dict[str, float]) -> PlayerTrack:
    """Still body; each segment moves with a speed peak at its given time."""
    pt = player()
    pt.xy[:] = pt.xy[0]                                    # freeze everything, lunge included
    t = pt.times
    for label, when in peaks.items():
        bump = 30 * (1 + np.tanh((t - when) / 0.01))        # displacement; speed peaks at `when`
        joints = {"hips": ("left_hip", "right_hip"),
                  "shoulders": ("left_shoulder", "right_shoulder"),
                  "elbow": ("right_elbow",), "wrist": ("right_wrist",)}[label]
        for j in joints:
            pt.xy[:, J[j], 0] += bump
    return pt


def test_kinetic_chain_order_and_gaps():
    pt = chain_track({"hips": 0.40, "shoulders": 0.43, "elbow": 0.46, "wrist": 0.50})
    m = metrics.swing_metrics(pt, EV, hand="right")
    assert m["kinetic_chain_order"].value == ["hips", "shoulders", "elbow", "wrist"]
    assert "not proximal-to-distal" not in m["kinetic_chain_order"].flags
    gaps = m["kinetic_chain_gaps_ms"].value
    assert gaps["hips->shoulders"] == pytest.approx(30, abs=5)
    assert gaps["elbow->wrist"] == pytest.approx(40, abs=5)


def test_out_of_order_chain_is_flagged_and_still_segments_left_out():
    pt = chain_track({"elbow": 0.40, "wrist": 0.35})
    m = metrics.swing_metrics(pt, EV, hand="right")
    assert m["kinetic_chain_order"].value == ["wrist", "elbow"]
    flags = " ".join(m["kinetic_chain_order"].flags)
    assert "not proximal-to-distal" in flags and "hips: no clear speed peak" in flags
    assert "partial chain" in flags


def test_session_summary_names_only_clear_outliers():
    def swing(elbow):
        return {"elbow_angle_at_contact": {"value": elbow, "low_confidence": False},
                "trunk_lean_at_contact": {"value": 20.0, "low_confidence": False}}
    rows = {i: swing(100 + (i % 3)) for i in range(1, 9)}
    rows[9] = swing(140)
    s = metrics.session_summary(rows, {})
    assert [d["id"] for d in s["most_different"]] == [9]
    assert s["medians"]["elbow_angle_at_contact"] == pytest.approx(101)
    assert s["counts"]["elbow_angle_at_contact"] == 9
    calm = metrics.session_summary({i: swing(100 + (i % 3)) for i in range(1, 9)}, {})
    assert calm["most_different"] == []
    few = metrics.session_summary({1: swing(100), 2: swing(101), 3: swing(150)}, {})
    assert few["most_different"] == []                    # too few swings to call one out


def test_aligned_wrist_is_relative_to_the_hips_on_a_fixed_grid():
    path = metrics.aligned_wrist(player(), EV, hand="right")
    assert path.shape == (metrics.offsets().size, 2)
    at_contact = path[np.argmin(np.abs(metrics.offsets()))]
    hips = geometry(0.5)["left_hip"] / 2 + geometry(0.5)["right_hip"] / 2
    w = geometry(0.5)["right_wrist"]
    assert at_contact[0] == pytest.approx((w[0] - hips[0]) / 100, abs=1e-3)


# ── rendering ────────────────────────────────────────────────────────────────
def test_panel_height_does_not_depend_on_the_text():
    img = Image.new("RGB", (320, 240))
    assert render.panel(img, ["one"], size=14).size == render.panel(img, ["a", "b"], size=14).size


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_writer_refuses_a_frame_of_the_wrong_size(tmp_path):
    w = render.Writer(tmp_path / "v.mp4", 64, 48, 30)
    w.write(Image.new("RGB", (64, 48)))
    with pytest.raises(ValueError, match="frame is"):
        w.write(Image.new("RGB", (64, 50)))
    w.close()


def probe(path: Path) -> tuple[int, int, int]:
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                          "-show_entries", "stream=width,height,nb_read_frames",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    w, h, n = out.strip().split(",")
    return int(w), int(h), int(n)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg not installed")
    path = tmp_path_factory.mktemp("m3") / "drill240.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "testsrc=size=320x180:rate=240", "-t", "6",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def test_swing_clip_and_contact_sheet(clip, tmp_path):
    from swing.ingest import make_rendition, open_source
    src = open_source(clip)
    r = make_rendition(src, start=1.0, duration=1.75, cache_dir=tmp_path / "cache")
    payload, _ = FakePose(swings=(2.0,)).estimate(r)
    from swing.backends.base import PoseChunk, join
    pt = player_track(join([PoseChunk(r, payload, None, 0, False, 0.0)]))
    ev = {"start": 1.85, "contact": 2.0, "end": 2.15}
    n = render.swing_clip(r, pt, ev, tmp_path / "01.mp4", swing_id=1, hand="right", metrics={})
    w, h, frames = probe(tmp_path / "01.mp4")
    assert frames == n == pytest.approx((0.3 + 0.4) * 240, abs=3)     # start-0.2 .. end+0.2
    tiles = render.contact_sheet([{"id": 1, "rendition": r, "track": pt, "contact": 2.0}],
                                 tmp_path / "sheet.png", hand="right")
    assert tiles == 1 and Image.open(tmp_path / "sheet.png").height == config.THUMB_HEIGHT


def test_frames_missing_from_the_poses_are_still_drawn(clip, tmp_path):
    from swing.ingest import coarse_renditions, open_source
    src = open_source(clip)
    rs = coarse_renditions(src, fps=30, cache_dir=tmp_path / "cache")
    payload, _ = FakePose(swings=(2.0,)).estimate(rs[0])
    keep = [f for f in payload["content"]["frames"] if f["frame_id"] % 10]   # gateway skips
    payload["content"]["frames"] = keep
    ids = {f["frame_id"] for f in keep}
    payload["content"]["items"] = [p for p in payload["content"]["items"] if p["frame_id"] in ids]
    from swing.backends.base import PoseChunk, join
    pt = player_track(join([PoseChunk(rs[0], payload, None, 0, False, 0.0)]))
    n = render.annotated_video(rs, pt, [], tmp_path / "a.mp4", hand="right", fps=30)
    w, h, frames = probe(tmp_path / "a.mp4")
    assert n == frames == rs[0].n_frames                 # every frame, skeleton or not


# ── report ───────────────────────────────────────────────────────────────────
def doc_with(n_swings: int) -> dict:
    swings = [{"id": i, "candidate": {"status": "accepted", "time": i, "reasons": []},
               "events": {"contact": float(i), "flags": []},
               "metrics": {"elbow_angle_at_contact": {"value": 100.0, "low_confidence": False}}}
              for i in range(1, n_swings + 1)]
    return {"counts": {"accepted": n_swings, "uncertain": 0, "rejected": 0},
            "session": metrics.session_summary({s["id"]: s["metrics"] for s in swings}, {}),
            "player_lock": {"relocks": [2.5]}, "swings": swings}


def test_report_says_what_is_not_assessed_and_escapes_names():
    run = {"run_id": "r1", "capture": {"stroke": "forehand", "view": "side", "hand": "right"},
           "source": {"path": "<i onmouseover=x>clip.MOV", "timing": {"verdict": "native"},
                      "real_fps": 240},
           "checks": [{"id": "frame_rate", "level": "warn", "message": "60 fps"}]}
    page = report.build(run=run, doc=doc_with(5), curves={}, files={"clips": {}})
    assert "<i onmouseover" not in page and "&lt;i onmouseover=x&gt;clip.MOV" in page
    assert "Not assessed" in page and "No baseline yet" in page
    assert "No swing stands out" in page
    assert "re-acquired 1 time" in page and "60 fps" in page


# ── the whole run ────────────────────────────────────────────────────────────
@pytest.fixture
def fake(monkeypatch):
    def make(name, **kw):
        return FakePose(swings=(1.5, 4.0), hand="right")
    monkeypatch.setattr(backends, "make", make)
    monkeypatch.setattr(cli.backends, "make", make)


def analyze(clip, tmp_path, *extra):
    return cli.main(["analyze", str(clip), "--stroke", "forehand", "--view", "side",
                     "--hand", "right", "--backend", "fake",
                     "--output-dir", str(tmp_path / "out"), "--cache-dir", str(tmp_path / "cache"),
                     *extra])


def latest(tmp_path) -> Path:
    return max((tmp_path / "out").iterdir(), key=lambda p: p.stat().st_mtime_ns)


def test_analyze_writes_every_m3_output(clip, tmp_path, fake):
    assert analyze(clip, tmp_path) == cli.DONE
    run = latest(tmp_path)
    for name in ("report.html", "contact_sheet.png", "overlay_curves.svg",
                 "drill240_annotated.mp4", "swings/01.mp4", "swings/03.mp4"):  # 02 is the arm return
        assert (run / name).is_file(), name
    ET.parse(run / "overlay_curves.svg")                      # well-formed SVG
    doc = json.loads((run / "swings.json").read_text())
    assert doc["contract"] == "swings-v4"
    m = doc["swings"][0]["metrics"]
    assert m["elbow_angle_at_contact"]["value"] is not None
    assert doc["session"]["swings_measured"] == 2
    w, h, frames = probe(run / "drill240_annotated.mp4")
    assert frames == int(6 * config.COARSE_FPS)
    assert 'href="swings/01.mp4"' in (run / "report.html").read_text()


def test_metrics_keep_swings_json_deterministic(clip, tmp_path, fake):
    analyze(clip, tmp_path, "--no-render")
    first = (latest(tmp_path) / "swings.json").read_bytes()
    analyze(clip, tmp_path, "--no-render")
    assert (latest(tmp_path) / "swings.json").read_bytes() == first      # AC-5


def test_no_render_still_writes_the_report(clip, tmp_path, fake):
    analyze(clip, tmp_path, "--no-render")
    run = latest(tmp_path)
    assert (run / "report.html").is_file() and not list(run.rglob("*.mp4"))


def test_a_rendering_failure_does_not_lose_the_run(clip, tmp_path, fake, monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("encoder exploded")
    monkeypatch.setattr(render, "annotated_video", boom)
    assert analyze(clip, tmp_path) == cli.DONE
    assert (latest(tmp_path) / "report.html").is_file()
    assert "encoder exploded" in capsys.readouterr().err
