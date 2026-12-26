"""Labels dragged in the player: what a correction changes, and what it must not."""

from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pytest

from swing import backends, cli, corrections, metrics, player
from swing.backends.fake import FakePose
from swing.events import SwingEvents, load_overrides
from swing.racket import CANT_TELL, LOW, UP, RacketWatch
from swing.track import PlayerTrack
from swing.upstream.skeleton import INDEX as J

FPS = 60
AT = {"left_shoulder": (490, 300), "right_shoulder": (510, 300), "left_hip": (490, 400),
      "right_hip": (510, 400), "right_elbow": (510, 400), "right_wrist": (610, 400),
      "left_elbow": (490, 380), "left_wrist": (490, 440), "left_knee": (490, 520),
      "right_knee": (510, 520), "left_ankle": (490, 640), "right_ankle": (510, 640)}
EV = SwingEvents(start=0.2, backswing_top=0.3, contact=0.5, end=0.7, peak_speed=12.0)


def still(score=0.3) -> PlayerTrack:
    t = np.arange(FPS + 1) / FPS
    xy = np.full((t.size, 17, 2), 500.0)
    for name, p in AT.items():
        xy[:, J[name]] = p
    return PlayerTrack(times=t, xy=xy, scores=np.full((t.size, 17), score),
                       boxes=np.tile([0.3, 0.1, 0.4, 0.8], (t.size, 1)), width=1000, height=1000)


def point(t, joint, x, y):
    return {"time": t, "joint": joint, "x": x, "y": y}


def test_a_moved_point_changes_the_angle_at_its_frame_and_no_speed():
    pt = still()
    fixed = corrections.correct_track(pt, [point(0.5, "right_wrist", 0.51, 0.5)])
    before, after = (metrics.swing_metrics(p, EV, hand="right") for p in (pt, fixed))
    assert before["elbow_angle_at_contact"].value == pytest.approx(90)
    assert after["elbow_angle_at_contact"].value == pytest.approx(180)
    assert np.nanmax(metrics.aligned_speed(fixed, EV, hand="right")) == pytest.approx(0)
    assert after["kinetic_chain_order"].value == before["kinetic_chain_order"].value
    assert metrics.at(fixed, "right_wrist", 0.4)[0].tolist() == [610, 400]    # its frame only
    assert pt.xy[30, J["right_wrist"]].tolist() == [610, 400]                 # the original kept


def test_corrected_points_are_trusted_and_the_rest_keep_their_confidence():
    three = [point(0.5, f"right_{n}", *np.array(AT[f"right_{n}"]) / 1000)
             for n in ("shoulder", "elbow", "wrist")]
    m = metrics.swing_metrics(corrections.correct_track(still(), three), EV, hand="right")
    assert not m["elbow_angle_at_contact"].low_confidence
    assert m["trunk_lean_at_contact"].low_confidence and m["peak_wrist_speed"].low_confidence


def test_correcting_twice_is_the_same_as_once_and_other_times_change_nothing():
    pt, fix = still(), [point(0.5, "left_knee", 0.4, 0.5)]
    once = corrections.correct_track(pt, fix)
    twice = corrections.correct_track(once, fix)
    assert np.array_equal(once.xy, twice.xy) and twice.uncorrected is pt
    assert corrections.correct_track(pt, [point(9.0, "left_knee", 0.4, 0.5)]) is pt


HIGH, DOWN = [0.6, 0.1, 0.7, 0.2], [0.6, 0.5, 0.7, 0.6]


@pytest.mark.parametrize(("found", "fix", "status"), [
    (HIGH, {"time": 0.3, "box": DOWN}, LOW),
    (None, {"time": 0.3, "box": HIGH}, UP),
    (HIGH, {"time": 0.3, "box": None}, CANT_TELL),
    (HIGH, {"time": 0.5, "box": DOWN}, UP),            # not one of the frames that decide
])
def test_a_corrected_racket_box_changes_the_answer(found, fix, status):
    boxes = [] if found is None else [{"time": 0.3, "box": np.array(found) * 1000, "score": 0.9}]
    watch = RacketWatch(UP if found else CANT_TELL, boxes=boxes, looked=[0.3])
    got = corrections.correct_racket(watch, still(), EV, [fix], hand="right")
    assert got.status == status and (got.reason is None) == (status != CANT_TELL)
    drawn = [b for b in got.boxes if abs(b["time"] - fix["time"]) < 1e-6]
    assert len(drawn) == (fix["box"] is not None)


def test_a_file_of_corrections_needs_no_hits_but_must_make_sense(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"swings": [], "points": [point(1, "right_wrist", 0.5, 0.5)]}))
    assert load_overrides(f) == [] and len(corrections.load(f).points) == 1
    for bad in ({"points": [point(1, "tail", 0.5, 0.5)]}, {"points": [point(1, "nose", None, 1)]},
                {"rackets": [{"time": 1, "box": [1, 2]}]}):
        f.write_text(json.dumps({"swings": [], **bad}))
        with pytest.raises(ValueError):
            corrections.load(f)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_a_run_measures_from_the_corrections_and_hands_them_on(tmp_path, monkeypatch):
    clip = tmp_path / "drill.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc=size=320x180:rate=60", "-t", "6", "-pix_fmt", "yuv420p", str(clip)],
                   check=True)
    monkeypatch.setattr(cli.backends, "make", lambda name, **kw: FakePose(swings=(1.5, 4.0)))
    monkeypatch.setattr(backends, "make", cli.backends.make)
    kept, build = [], player.build
    monkeypatch.setattr(player, "build", lambda *a, **k: kept.append(build(*a, **k)) or kept[-1])

    def run(name, *extra):
        assert cli.main(["analyze", str(clip), "--stroke", "forehand", "--view", "side", "--hand",
                         "right", "--backend", "fake", "--output-dir", str(tmp_path / name),
                         "--cache-dir", str(tmp_path / "cache"), *extra]) == cli.DONE
        folder = next((tmp_path / name).iterdir())
        return folder, json.loads((folder / "swings.json").read_text())

    _, first = run("a")
    times = np.array(kept[0]["times"])
    contact = first["swings"][0]["events"]["contact"]
    frame = int(np.argmin(np.abs(times - contact)))
    fixes = {"swings": [], "rackets": [],
             "points": [point(float(times[frame]), "right_elbow", 0.1, 0.1)]}
    (tmp_path / "corrections-1.json").write_text(json.dumps(fixes))
    folder, second = run("b", "--contacts", str(tmp_path / "corrections-1.json"))
    a, b = (d["swings"][0] for d in (first, second))
    key = "elbow_angle_at_contact"
    assert a["metrics"][key]["value"] != b["metrics"][key]["value"]
    assert a["events"] == b["events"]                       # a moved point retimes nothing
    assert second["corrections"] == {"points": 1, "rackets": 0} and "corrections" not in first
    assert (folder / "corrections.json").is_file()
    assert "Corrected by hand: 1 skeleton point" in (folder / "report.html").read_text()
    assert kept[1]["fixes"]["points"] == [[frame, "right_elbow", 0.1, 0.1]]
    assert kept[1]["xy"][frame] == kept[0]["xy"][frame]     # so that undo has something to go to
    # The page can say how far a marked hit moved, and that the rest of the report is older.
    for data, doc in zip(kept, (first, second), strict=True):
        assert data["swings"][0]["guess"] == doc["swings"][0]["events"]["contact"]
        assert data["swings"][0]["angles"][0][0] == round(
            doc["swings"][0]["metrics"][key]["value"], 1)
    page = (folder / "report.html").read_text()
    assert page.count('class="stale warn" hidden') == 2                 # medians, every swing
    assert 'id="contact-frames"' in page and 'class="sheet-made" src="contact_sheet.png"' in page
