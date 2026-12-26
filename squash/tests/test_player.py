"""The report's player: every frame of the clip, with its labels on the right one."""

from __future__ import annotations

import json
import re
import shutil
import subprocess

import numpy as np
import pytest

from swing import backends, cli, config, player
from swing.backends.fake import FakePose
from swing.ingest import open_source
from swing.track import PlayerTrack
from swing.upstream.skeleton import INDEX as J

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("player") / "drill 60.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "testsrc=size=320x180:rate=60", "-t", "6",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def track(times, x, *, score=0.9) -> PlayerTrack:
    """A player whose every joint is at (x, 50) in a 100 px picture."""
    times = np.asarray(times, dtype=float)
    xy = np.full((times.size, 17, 2), 50.0)
    xy[:, :, 0] = np.asarray(x, dtype=float).reshape(-1, 1)
    return PlayerTrack(times=times, xy=xy, scores=np.full((times.size, 17), score),
                       boxes=np.tile([0.3, 0.1, 0.4, 0.8], (times.size, 1)), width=100, height=100)


@needs_ffmpeg
def test_the_video_holds_every_frame_of_the_span_with_its_real_time(clip, tmp_path):
    src = open_source(clip)
    whole = player.make_video(src, tmp_path / "all.mp4")
    assert whole.size == 360 and whole == pytest.approx(src.media_times)
    part = player.make_video(src, tmp_path / "part.mp4", start=1.0, duration=2.0)
    assert part.size == 120 and part[0] == pytest.approx(1.0, abs=1e-4)
    # The first frame of the span is the source's frame at that time, not a neighbour.
    def gray(path, n):
        out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vf",
                              f"select=eq(n\\,{n}),format=gray", "-frames:v", "1", "-f",
                              "rawvideo", "-"], capture_output=True).stdout
        return np.frombuffer(out, np.uint8).astype(int)
    first = gray(tmp_path / "part.mp4", 0)
    off = [np.abs(first - gray(clip, n)).mean() for n in (59, 60, 61)]
    assert int(np.argmin(off)) == 1


@needs_ffmpeg
def test_a_slowed_export_is_timed_in_real_seconds(clip, tmp_path):
    src = open_source(clip, capture_fps=240)
    times = player.make_video(src, tmp_path / "v.mp4", start=0.5, duration=0.5)
    assert times.size == 120 and np.median(np.diff(times)) == pytest.approx(1 / 240, abs=1e-5)


def test_full_rate_poses_win_and_gaps_are_filled_in():
    times = np.arange(12) / 60
    coarse = track(times[::2], times[::2] * 60)             # every other frame, x = frame number
    fine = track(times[6:9], [70, 71, 72])
    xy, sure, posed = player.skeletons(times, coarse, [fine])
    x = xy[:, 0, 0] * 100
    assert x[[0, 2, 4]] == pytest.approx([0, 2, 4])
    assert x[[1, 3]] == pytest.approx([1, 3])               # half way between its neighbours
    assert x[6:9] == pytest.approx([70, 71, 72])
    assert posed.tolist() == [True, False] * 3 + [True] * 3 + [False, True, False]
    assert np.isnan(x[11]) and sure[:11].all()              # nothing after it to fill towards


def test_long_gaps_stay_empty_and_unsure_joints_are_marked():
    times = np.arange(20) / 60
    ends = track(times[[0, 19]], [0, 19], score=0.2)
    xy, sure, posed = player.skeletons(times, ends, [])
    assert np.isnan(xy[1:19]).all() and posed.sum() == 2 and not sure.any()


def test_the_command_to_measure_again_keeps_the_options_and_swaps_the_hits():
    run = {"request": {"argv": ["analyze", "/v/youtube example.mov", "--hand", "right", "--open",
                                "--contacts", "old labels.json", "--capture-fps", "60"]}}
    assert player.again_command(run) == (
        "swing analyze '/v/youtube example.mov' --hand right --capture-fps 60 --open")
    assert player.again_command({}) == ""


@needs_ffmpeg
def test_the_report_carries_the_player(clip, tmp_path, monkeypatch):
    monkeypatch.setattr(cli.backends, "make", lambda name, **kw: FakePose(swings=(1.5, 4.0)))
    monkeypatch.setattr(backends, "make", cli.backends.make)
    assert cli.main(["analyze", str(clip), "--stroke", "forehand", "--view", "side", "--hand",
                     "right", "--backend", "fake", "--output-dir", str(tmp_path / "out"),
                     "--cache-dir", str(tmp_path / "cache")]) == cli.DONE
    run = next((tmp_path / "out").iterdir())
    page = (run / "report.html").read_text()
    assert (run / "player.mp4").is_file() and 'src="player.mp4"' in page
    assert 'href="#swing-1"' in page and "Guesses are usually early" in page
    data = json.loads(re.search(r'id="player-data">(.*?)</script>', page, re.S)[1])
    assert len(data["times"]) == len(data["xy"]) == len(data["sure"]) == len(data["posed"]) == 360
    doc = json.loads((run / "swings.json").read_text())
    kept = [s for s in doc["swings"] if s.get("events") and s["candidate"]["status"] != "rejected"]
    assert [s["contact"] for s in data["swings"]] == [s["events"]["contact"] for s in kept]
    # The wrist drawn at the hit is the one that was measured there.
    i = int(np.argmin(np.abs(np.array(data["times"]) - data["swings"][0]["contact"])))
    k = 2 * data["joints"].index("right_wrist")
    assert data["posed"][i] and all(0 < v < 1 for v in data["xy"][i][k:k + 2])
    assert data["fps"] == config.CLIP_PLAYBACK_FPS and J["right_wrist"] == 10


def test_names_in_the_data_cannot_break_out_of_the_page():
    data = {"video": "player.mp4", "width": 16, "height": 9, "swings": [], "times": [0.0]}
    page = player.section(data, run={"run_id": "</script><script>alert(1)"}, rubric="r")
    assert "</script><script>alert(1)" not in page
