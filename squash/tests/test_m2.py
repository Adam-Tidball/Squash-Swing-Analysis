"""M2: player lock, signals, candidates, non-swing rules, events, scoring. No network."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from swing import backends, cli, config, detect, events, pipeline, score, signal, track
from swing.backends.base import PoseTrack
from swing.backends.fake import FakePose, box_around, pose_at
from swing.upstream.skeleton import INDEX as J

HAS_FFMPEG = bool(shutil.which("ffmpeg"))


def fake_track(times, *, swings=(), walks=(), pickups=(), noise=0.0, seed=0,
               width=1920, height=1080) -> PoseTrack:
    rng = np.random.default_rng(seed)
    persons = []
    for t in times:
        k = pose_at(float(t), hand="right", swings=swings, aspect=width / height,
                    walks=walks, pickups=pickups, rng=rng, noise=noise)
        persons.append([{"bbox_xywh": box_around(k), "kpts_xy": k}])
    return PoseTrack(times=np.asarray(times, dtype=float), persons=persons,
                     width=width, height=height)


# ── signal (FR-7) ────────────────────────────────────────────────────────────
def test_point_speed_is_per_real_second():
    t = np.arange(0, 1, 1 / 30)
    pts = np.c_[t * 200.0, np.zeros_like(t)]          # 200 px/s, unit 100 px
    assert np.allclose(signal.point_speed(pts, t, 100.0)[1:-1], 2.0)


def test_short_gaps_fill_long_gaps_stay_unseen():
    t = np.arange(0, 2, 1 / 240)
    pts = np.c_[t * 100.0, np.zeros_like(t)]
    pts[100:110] = np.nan                              # 42 ms: filled
    pts[300:360] = np.nan                              # 250 ms: left unseen
    speed = signal.point_speed(pts, t, 100.0, max_fill_s=0.1)
    assert np.isnan(speed[100:110]).all()               # unseen frames never get a value
    assert np.isfinite(speed[95:100]).all() and np.isfinite(speed[110:115]).all()
    mask = signal.gap_mask(np.isfinite(pts[:, 0]), t, 0.1)
    assert not mask[100:110].any() and mask[300:360].all()


def test_smoothing_span_is_real_time():
    assert signal.smoothing_samples(1 / 240) == 3
    assert signal.smoothing_samples(1 / 30) == 1        # coarse pass: not flattened


def test_peak_fit_recovers_a_sub_frame_vertex():
    t = np.arange(0, 0.2, 1 / 240)
    speed = 20 - 4000 * (t - 0.1013) ** 2
    row = int(np.argmax(speed))
    assert signal.peak_time(speed, t, row, 0.04) == pytest.approx(0.1013, abs=1e-4)
    assert signal.peak_time(speed, t, row, 0) == pytest.approx(t[row])


def test_peak_fit_beats_argmax_on_noisy_swings():
    """The measurement behind PEAK_FIT_S: median contact error over noise seeds."""
    t = np.arange(0.4, 1.6, 1 / 240)
    argmax_err, fit_err = [], []
    for seed in range(12):
        pt = track.player_track(fake_track(t, swings=(1.0,), noise=0.0015, seed=seed))
        c, speed, _ = signal.contact(pt.xy, None, t, hand="right")
        argmax_err.append(abs(t[c] - 1.0))
        fit_err.append(abs(signal.peak_time(speed, t, c, config.PEAK_FIT_S) - 1.0))
    assert np.median(fit_err) < 0.004 < np.median(argmax_err)


# ── player lock (FR-6) ───────────────────────────────────────────────────────
def person(box):
    return {"bbox_xywh": box, "kpts_xy": [[0.5, 0.5]] * 17}


def test_lock_ignores_a_larger_newcomer():
    player, coach = [0.4, 0.2, 0.2, 0.6], [0.0, 0.0, 0.6, 0.9]
    frames = [[person(player)], [person(player), person(coach)], [person(coach), person(player)]]
    chosen, relocks, crowded = track.lock_player(frames, np.array([0, 0.1, 0.2]))
    assert all(c["bbox_xywh"] == player for c in chosen)
    assert relocks == [] and crowded == 2


def test_lock_marks_unseen_rather_than_swapping_then_relocks():
    player, other = [0.4, 0.2, 0.2, 0.6], [0.0, 0.1, 0.2, 0.6]
    frames = [[person(player)], [person(other)], [person(other)], [person(other)]]
    times = np.array([0.0, 0.1, 0.3, 0.7])
    chosen, relocks, _ = track.lock_player(frames, times, lost_s=0.5)
    assert chosen[1] is None and chosen[2] is None     # not swapped onto someone else
    assert chosen[3]["bbox_xywh"] == other and relocks == [0.7]


def test_seed_box_starts_the_lock_on_the_player():
    player, coach = [0.4, 0.2, 0.2, 0.6], [0.0, 0.0, 0.6, 0.9]
    chosen, _, _ = track.lock_player([[person(coach), person(player)]], np.array([0.0]),
                                     seed_box=player)
    assert chosen[0]["bbox_xywh"] == player


# ── candidates and non-swing rules (FR-4, FR-10) ─────────────────────────────
def coarse(**kw):
    return track.player_track(fake_track(np.arange(0, 14, 1 / 30), **kw))


def test_each_swing_is_one_candidate():
    found, info = detect.find_candidates(coarse(swings=(2.0, 5.0, 8.0)), hand="right")
    swings = [c for c in found if c.status == "accepted"]
    assert np.allclose([c.time for c in swings], [2.0, 5.0, 8.0], atol=1.5 / 30)
    assert info["threshold"] >= config.CANDIDATE_MIN_SPEED


def test_walking_and_pickups_are_rejected_with_reasons():
    found, _ = detect.find_candidates(
        coarse(swings=(2.0, 5.0, 8.0), walks=((10.0, 10.3, 1.0),), pickups=(12.0,)),
        hand="right")
    by_time = {round(c.time): c for c in found}
    assert [by_time[s].status for s in (2, 5, 8)] == ["accepted"] * 3
    # The wrist hardly moves relative to the hips while walking, so a walk is
    # either no candidate at all or a rejected one.
    walk = [c for c in found if 9.8 <= c.time <= 10.5]
    pick = [c for c in found if 11.7 <= c.time <= 12.3]
    assert all(c.status == "rejected" for c in walk)
    assert pick and all(c.status == "rejected" and "pickup" in c.reasons[0] for c in pick)


def test_the_arm_coming_back_is_not_a_second_swing():
    """One swing, then a slow return to ready: exactly one swing is accepted."""
    found, _ = detect.find_candidates(coarse(swings=(2.0,)), hand="right")
    assert [round(c.time) for c in found if c.status == "accepted"] == [2]
    returns = [c for c in found if c.time > 2.5]
    assert returns and all("arm return" in c.reasons[0] for c in returns)


def test_net_speed_ignores_a_jump_and_keeps_a_sweep():
    t = np.arange(0, 3, 1 / 30)
    sweep = np.clip((t - 1.0) / 0.3, 0, 1)                    # 1 unit in 0.3 s
    jump = np.zeros_like(t)
    jump[60] = 5.0                                            # one bad frame at 2 s
    v = signal.net_speed(np.column_stack([sweep + jump, np.zeros_like(t)]), t, 1.0, span_s=0.3)
    assert abs(t[np.argmax(v)] - 1.15) <= 1 / 30 and abs(v.max() - 1 / 0.3) < 0.2
    assert v[t > 1.6].max() < 0.1


def test_guessed_ankles_do_not_make_a_pickup():
    """Legs out of frame: the model's low-scored ankle guesses sit at wrist height."""
    pt = coarse(swings=(2.0, 5.0, 8.0))
    ankles = [J["left_ankle"], J["right_ankle"]]
    pt.xy[:, ankles, 1] = pt.xy[:, [J["right_wrist"]], 1]
    pt.scores = np.full((pt.n, 17), 0.95)
    pt.scores[:, ankles] = 0.1
    found, _ = detect.find_candidates(pt, hand="right")
    assert sum(c.status == "accepted" for c in found) == 3


def test_poorly_seen_peak_is_flagged_uncertain():
    pt = coarse(swings=(2.0, 5.0, 8.0))
    span = np.abs(pt.times - 5.0) <= config.FEATURE_SPAN_S
    hidden = np.flatnonzero(span)[::2]
    pt.xy[hidden, J["right_wrist"]] = np.nan
    found, _ = detect.find_candidates(pt, hand="right")
    mid = min(found, key=lambda c: abs(c.time - 5.0))
    assert mid.status == "uncertain" and "seen" in mid.reasons[0]


# ── events (FR-8) ────────────────────────────────────────────────────────────
def test_events_on_a_full_rate_window():
    t = np.arange(4.0, 5.75, 1 / 240)
    pt = track.player_track(fake_track(t, swings=(5.0,), noise=0.0015, seed=3))
    ev = events.label_events(pt, hand="right", near=5.01)
    assert abs(ev.contact - 5.0) < 0.004
    assert ev.start is not None and ev.end is not None
    assert ev.start <= ev.backswing_top <= ev.contact < ev.end
    assert ev.contact_argmax is not None and ev.contact_source == "wrist_peak"


def test_swing_start_goes_back_past_the_backswing_turnaround():
    #        still  backswing  top  forward swing (contact at 9)
    speed = np.array([0.1, 0.1, 5, 6, 5, 0.2, 0.3, 8, 15, 20, 12, 3, 1.0])
    assert events.swing_start(speed, 9, 0.2 * 20) == 1   # the stillness before the backswing
    no_backswing = np.array([0.1, 0.1, 0.1, 8, 15, 20, 12])
    assert events.swing_start(no_backswing, 5, 4.0) == 2


def test_manual_override_replaces_and_keeps_the_detection(tmp_path):
    ev = events.SwingEvents(start=0.9, backswing_top=0.9, contact=1.0, end=1.1, peak_speed=20)
    unused = events.apply_overrides([ev, None], [1.012, 9.0])
    assert ev.contact == 1.012 and ev.contact_source == "manual"
    assert ev.detected_contact == 1.0 and unused == [9.0]
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"fps": 240, "contacts": [1.5, {"time": 2.0}, {"frame": 720}]}))
    assert events.load_overrides(f) == [1.5, 2.0, 3.0]


# ── windows (FR-5) ───────────────────────────────────────────────────────────
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_overlapping_windows_merge_within_the_request_limit(tmp_path):
    from swing.ingest import open_source
    clip = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "testsrc=size=160x120:rate=240", "-t", "4",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)
    src = open_source(clip)
    cands = [detect.Candidate(1.0, 20), detect.Candidate(2.0, 20),
             detect.Candidate(3.0, 20, status="rejected")]
    merged = pipeline.plan_windows(src, cands, cache_dir=tmp_path / "cache")
    assert len(merged) == 1 and merged[0].members == [0, 1]
    assert merged[0].rendition.n_frames == pytest.approx(2.75 * 240, abs=2)
    split = pipeline.plan_windows(src, cands, max_frames=500, cache_dir=tmp_path / "cache")
    assert [w.members for w in split] == [[0], [1]]


# ── scoring (AC-1 to AC-3) ───────────────────────────────────────────────────
def doc(*contacts, uncertain=()):
    swings = [{"candidate": {"status": "accepted", "time": c}, "events": {"contact": c}}
              for c in contacts]
    swings += [{"candidate": {"status": "uncertain", "time": c}, "events": {"contact": c}}
               for c in uncertain]
    return {"swings": swings}


def test_scoring_matches_one_to_one_within_tolerance():
    result = score.score([(doc(1.002, 3.0, 7.5), [1.0, 3.005, 5.0])])
    assert result["AC-1"]["recall"] == pytest.approx(2 / 3)
    assert result["AC-2"]["precision"] == pytest.approx(2 / 3)
    assert result["AC-3"]["median_abs_error_ms"] == pytest.approx(3.5)
    assert result["clips"][0]["missed"] == [5.0] and result["clips"][0]["false"] == [7.5]
    assert not result["AC-1"]["pass"]


def test_uncertain_swings_do_not_count_as_detections():
    result = score.score([(doc(1.0, uncertain=(2.0,)), [1.0])])
    assert result["AC-2"]["precision"] == 1.0 and result["clips"][0]["uncertain"] == 1


def test_labels_accept_times_or_frames(tmp_path):
    f = tmp_path / "l.json"
    f.write_text(json.dumps({"fps": 240, "swings": [{"contact": 1.5}, {"contact_frame": 480}]}))
    assert score.load_labels(f) == [1.5, 2.0]


# ── the whole pipeline through the CLI ───────────────────────────────────────
SWINGS = (1.5, 4.0, 6.5)


@pytest.fixture(scope="module")
def drill_clip(tmp_path_factory):
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg not installed")
    clip = tmp_path_factory.mktemp("drill") / "drill240.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "testsrc=size=320x180:rate=240", "-t", "8",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)
    return clip


@pytest.fixture
def fake_drill(monkeypatch):
    made = []

    def make(name, **kw):
        fake = FakePose(swings=SWINGS, billable=True, hand=kw.get("hand", "right"))
        made.append(fake)
        return fake
    monkeypatch.setattr(backends, "make", make)
    monkeypatch.setattr(cli.backends, "make", make)
    return made


def analyze(clip, tmp_path, *extra, budget="100000"):
    return cli.main(["analyze", str(clip), "--stroke", "forehand", "--view", "side",
                     "--hand", "right", "--backend", "fake", "--max-billed-frames", budget,
                     "--output-dir", str(tmp_path / "out"), "--cache-dir", str(tmp_path / "cache"),
                     "--no-render", *extra])


def latest(tmp_path) -> Path:
    return max((tmp_path / "out").iterdir(), key=lambda p: p.stat().st_mtime_ns)


def test_pipeline_finds_and_times_every_swing(drill_clip, tmp_path, fake_drill):
    assert analyze(drill_clip, tmp_path) == cli.DONE
    doc_ = json.loads((latest(tmp_path) / "swings.json").read_text())
    accepted = [s for s in doc_["swings"] if s["candidate"]["status"] == "accepted"]
    assert len(accepted) == 3
    contacts = [s["events"]["contact"] for s in accepted]
    assert np.allclose(contacts, SWINGS, atol=0.004)
    run = json.loads((latest(tmp_path) / "run.json").read_text())
    assert run["status"] == "swings_done" and run["fine_billed_frames"] > 0


def test_coarse_track_keeps_only_its_own_chunks(drill_clip, tmp_path, fake_drill):
    analyze(drill_clip, tmp_path)
    run = json.loads((latest(tmp_path) / "run.json").read_text())
    assert run["pose"]["billed_frames"] == int(8 * config.COARSE_FPS)
    assert all(r["target_fps"] == config.COARSE_FPS for r in run["pose"]["renditions"])
    assert run["total_billed_frames"] == run["pose"]["billed_frames"] + run["fine_billed_frames"]


def test_cached_rerun_is_identical_and_free(drill_clip, tmp_path, fake_drill):
    analyze(drill_clip, tmp_path)
    first = (latest(tmp_path) / "swings.json").read_bytes()
    analyze(drill_clip, tmp_path)
    second = latest(tmp_path)
    assert (second / "swings.json").read_bytes() == first           # AC-5
    assert json.loads((second / "run.json").read_text())["total_billed_frames"] == 0


def test_manual_contacts_override_through_the_cli(drill_clip, tmp_path, fake_drill):
    f = tmp_path / "contacts.json"
    f.write_text(json.dumps({"contacts": [4.01]}))
    analyze(drill_clip, tmp_path, "--contacts", str(f))
    doc_ = json.loads((latest(tmp_path) / "swings.json").read_text())
    manual = [s["events"] for s in doc_["swings"]
              if s.get("events") and s["events"]["contact_source"] == "manual"]
    assert len(manual) == 1 and manual[0]["contact"] == 4.01


def test_budget_stops_before_the_fine_pass_and_keeps_candidates(drill_clip, tmp_path,
                                                                 fake_drill):
    code = analyze(drill_clip, tmp_path, budget=str(int(8 * config.COARSE_FPS) + 10))
    assert code == cli.BUDGET
    run_dir = latest(tmp_path)
    assert json.loads((run_dir / "run.json").read_text())["status"] == "budget_exceeded"
    doc_ = json.loads((run_dir / "swings.json").read_text())
    assert doc_["counts"]["accepted"] == 3 and doc_["windows"] == []
    assert fake_drill[-1].calls == 1                    # the coarse chunk only


def test_coarse_only_stops_after_candidates(drill_clip, tmp_path, fake_drill):
    analyze(drill_clip, tmp_path, "--coarse-only")
    run_dir = latest(tmp_path)
    assert json.loads((run_dir / "run.json").read_text())["status"] == "candidates_only"
    assert json.loads((run_dir / "swings.json").read_text())["windows"] == []


def test_score_command_reports_the_acceptance_criteria(drill_clip, tmp_path, fake_drill,
                                                       capsys):
    analyze(drill_clip, tmp_path)
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"swings": [{"contact": s} for s in SWINGS]}))
    out = tmp_path / "score.json"
    assert cli.main(["score", str(latest(tmp_path)), str(labels), "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["AC-1"]["pass"] and result["AC-2"]["pass"] and result["AC-3"]["pass"]
    assert "AC-3" in capsys.readouterr().out


def test_a_hidden_wrist_jump_is_not_contact():
    """A guessed wrist that snaps back is faster than the swing; it must not win."""
    t = np.arange(0, 1.5, 1 / 240)
    ft = fake_track(t, swings=(1.0,))
    pt = track.player_track(ft)
    clean, _, _ = signal.contact(pt.xy, None, t, hand="right")
    xy, scores = pt.xy.copy(), np.ones(pt.xy.shape[:2])
    hidden = (t > 0.80) & (t < 0.86)
    xy[hidden, J["right_wrist"]] += 400.0
    scores[hidden, J["right_wrist"]] = 0.1
    fooled, _, _ = signal.contact(xy, None, t, hand="right")
    fixed, _, _ = signal.contact(xy, scores, t, hand="right")
    assert abs(t[fooled] - t[clean]) > 0.1
    assert abs(t[fixed] - t[clean]) < 0.01


def test_contact_still_works_when_every_wrist_score_is_low():
    t = np.arange(0, 1.5, 1 / 240)
    pt = track.player_track(fake_track(t, swings=(1.0,)))
    low = np.full(pt.xy.shape[:2], 0.2)
    a, _, _ = signal.contact(pt.xy, None, t, hand="right")
    b, _, _ = signal.contact(pt.xy, low, t, hand="right")
    assert a == b
