"""M4: rubric, features, verdicts, vision, calibration (AC-10), evidence (AC-11), labelling."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_m3 import EV, player

from swing import assess, backends, calibrate, cli, config, labelling, rubric, vision
from swing.backends.fake import FakePose
from swing.calibrate import Example

HAS_FFMPEG = bool(shutil.which("ffmpeg"))
RUB = rubric.load_rubric()


# ── the rubric file ──────────────────────────────────────────────────────────
def test_rubric_loads_with_every_rfp_check():
    ids = [c["id"] for c in RUB.checks]
    assert len(ids) == 12 and "forearm_rotation_grip" in ids and RUB.key == "squash_canada_drive@1"


@pytest.mark.parametrize("patch, error", [
    ({"geometry": {"feature": "elbow_angle_at_contact", "rule": "threshold", "threshold": 150}},
     "thresholds belong in calibration"),
    ({"geometry": {"feature": "made_up", "rule": "threshold"}}, "unknown feature"),
    ({"vision": {"frame": "contact", "question": "?",
                 "labels": {"yes": {"meaning": "", "verdict": "meets"}}}}, "abstain"),
])
def test_rubric_refuses_numbers_and_unknowns(tmp_path, patch, error):
    blob = json.loads(config.RUBRIC.read_text())
    blob["checks"][0] = {"id": "x", "name": "x", "standard": "x", **patch}
    path = tmp_path / "r.json"
    path.write_text(json.dumps(blob))
    with pytest.raises(rubric.RubricError, match=error):
        rubric.load_rubric(path)


# ── features on known geometry ───────────────────────────────────────────────
def test_features_on_known_geometry():
    f = rubric.features(player(), EV, hand="right")
    assert f["elbow_angle_at_contact"]["value"] == pytest.approx(90, abs=0.01)
    assert f["wrist_reach_at_contact"]["value"] == pytest.approx(2 ** 0.5, abs=1e-3)
    assert f["wrist_ahead_of_shoulder_at_contact"]["value"] == pytest.approx(1.0, abs=1e-3)
    assert f["shoulder_width_at_contact"]["value"] == pytest.approx(0.2, abs=1e-3)
    # wrist 100 px below the shoulder; the shoulder 86.6 px above the hips; knee 120 below
    assert f["wrist_above_front_knee_at_contact"]["value"] == pytest.approx(
        (120 - (100 - 100 * np.cos(np.radians(30)))) / 100, abs=1e-3)
    assert f["wrist_above_shoulder_at_finish"]["value"] == pytest.approx(-1.0, abs=1e-3)
    assert f["hip_shift_toward_lead_foot"]["value"] == pytest.approx(0.0, abs=1e-6)
    assert f["elbow_angle_at_contact"]["frame"] == "contact"
    assert f["elbow_angle_at_contact"]["time"] == pytest.approx(0.5, abs=1 / 240)


# ── verdicts ─────────────────────────────────────────────────────────────────
def test_geometry_rules():
    above = {"rule": "threshold", "direction": "above", "threshold": 150}
    below = {"rule": "threshold", "direction": "below", "threshold": 150}
    band = {"rule": "band", "lo": 1.0, "hi": 2.0}
    assert rubric.geometry_verdict(160, above) == rubric.MEETS
    assert rubric.geometry_verdict(160, below) == rubric.NEEDS_WORK
    assert rubric.geometry_verdict(1.5, band) == rubric.MEETS
    assert rubric.geometry_verdict(2.5, band) == rubric.NEEDS_WORK
    assert rubric.geometry_verdict(None, band) == rubric.CANNOT


def test_vision_answers_need_confidence_and_a_known_label():
    check = RUB.check("racket_face")
    assert rubric.vision_verdict(check, {"choice": "open",
                                         "probabilities": {"open": 0.9}})[0] == rubric.MEETS
    v, why = rubric.vision_verdict(check, {"choice": "open", "probabilities": {"open": 0.4}})
    assert v == rubric.CANNOT and "0.40" in why
    assert rubric.vision_verdict(check, {"choice": "sideways",
                                         "probabilities": {"sideways": 1.0}})[0] == rubric.CANNOT


def cal(**checks):
    return {"checks": checks}


RELIABLE = {"heldout_n": 20, "heldout_agreement": 0.9, "reliable": True}


def test_without_calibration_every_check_is_cant_assess_with_the_value_kept():
    feats = rubric.features(player(), EV, hand="right")
    out = rubric.assess(RUB, feats, {}, None)
    assert {v["verdict"] for v in out.values()} == {rubric.CANNOT}
    arm = out["arm_at_contact"]
    assert "not calibrated" in arm["reason"]
    assert arm["evidence"]["geometry"]["value"] == pytest.approx(90, abs=0.01)
    assert "not visible from this footage" in out["forearm_rotation_grip"]["reason"].lower()


def test_calibrated_check_gives_a_verdict_with_full_evidence():
    feats = rubric.features(player(), EV, hand="right")
    c = cal(arm_at_contact={"geometry": {"rule": "threshold", "direction": "above",
                                         "threshold": 120.0, **RELIABLE}})
    v = rubric.assess(RUB, feats, {}, c, evidence_images={"contact": "evidence/01_contact.jpg"})
    arm = v["arm_at_contact"]
    assert arm["verdict"] == rubric.NEEDS_WORK and arm["source"] == "geometry"   # 90 < 120
    ev = arm["evidence"]["geometry"]
    assert ev["value"] is not None and ev["frame"] == "contact" and ev["time"] is not None
    assert ev["image"] == "evidence/01_contact.jpg"                             # AC-11
    assert arm["rule"]["standard"] and arm["rule"]["rubric"] == RUB.key
    assert arm["rule"]["geometry"]["threshold"] == 120.0


def test_unreliable_calibration_is_not_shown():
    feats = rubric.features(player(), EV, hand="right")
    c = cal(arm_at_contact={"geometry": {"rule": "threshold", "direction": "above",
                                         "threshold": 120.0, "heldout_n": 30,
                                         "heldout_agreement": 0.7, "reliable": False}})
    arm = rubric.assess(RUB, feats, {}, c)["arm_at_contact"]
    assert arm["verdict"] == rubric.CANNOT and "70% agreement on 30" in arm["reason"]


def test_low_confidence_never_becomes_a_verdict():
    t = np.arange(0, 1, 1 / 240)
    scores = np.ones((t.size, 17))
    scores[:, 8] = 0.2                                     # right elbow
    feats = rubric.features(player(t, scores=scores), EV, hand="right")
    c = cal(arm_at_contact={"geometry": {"rule": "threshold", "direction": "above",
                                         "threshold": 60.0, **RELIABLE}})
    arm = rubric.assess(RUB, feats, {}, c)["arm_at_contact"]
    assert arm["verdict"] == rubric.CANNOT and "low confidence" in arm["reason"]


def test_geometry_and_vision_must_agree():
    feats = rubric.features(player(), EV, hand="right")    # wrist 1 torso below the shoulder
    geo = {"rule": "threshold", "direction": "above", "threshold": 0.0, **RELIABLE}
    c = cal(racket_preparation={"geometry": geo, "vision": RELIABLE})
    say = {"backswing_top": {"racket_preparation": {"choice": "below_shoulder",
                                                    "probabilities": {"below_shoulder": 0.9}}}}
    agree = rubric.assess(RUB, feats, say, c)["racket_preparation"]
    assert agree["verdict"] == rubric.NEEDS_WORK and agree["source"] == "geometry+vision"
    say["backswing_top"]["racket_preparation"] = {"choice": "above_shoulder",
                                                  "probabilities": {"above_shoulder": 0.9}}
    clash = rubric.assess(RUB, feats, say, c)["racket_preparation"]
    assert clash["verdict"] == rubric.CANNOT and "disagree" in clash["reason"]


# ── calibration (FR-17, AC-10) ───────────────────────────────────────────────
def test_threshold_learns_its_direction():
    vals = np.arange(1.0, 11.0)
    fit = calibrate.fit_threshold(vals, vals <= 5)
    assert fit["direction"] == "below" and fit["threshold"] == pytest.approx(5.5)
    assert fit["train_agreement"] == 1.0


def test_band_comes_from_good_reps():
    vals = np.array([1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 3.0, 0.2])
    meets = np.array([True] * 6 + [False, False])
    good = np.array([False, True, True, True, True, True, False, False])
    fit = calibrate.fit_band(vals, meets, good)
    assert (fit["lo"], fit["hi"], fit["basis"]) == (1.2, 2.0, "good reps")


def ex(i, angle, verdict, *, labeller="coach", source="run"):
    return Example(source=source, contact=float(i), good_rep=False, labeller=labeller,
                   verdicts={"arm_at_contact": verdict},
                   features={"elbow_angle_at_contact": {"value": angle, "confidence": 0.9}},
                   vision={})


def labelled(n, *, offset=0, flip=(), labeller="coach", source="run"):
    """Coach says meets above 150 degrees; ``flip`` indices disagree."""
    out = []
    for i in range(n):
        angle = 120 + (i * 7) % 60
        v = rubric.MEETS if angle > 150 else rubric.NEEDS_WORK
        if i in flip:
            v = rubric.NEEDS_WORK if v == rubric.MEETS else rubric.MEETS
        out.append(ex(i + offset, angle, v, labeller=labeller, source=source))
    return out


def test_calibration_fits_on_train_and_judges_on_held_out():
    setup = {"view": "side", "hand": "right", "stroke": "forehand"}
    c = calibrate.calibrate(RUB, labelled(30), labelled(12, offset=100, flip=(3,)),
                            setup=setup)
    g = c["checks"]["arm_at_contact"]["geometry"]
    assert g["direction"] == "above" and 145 < g["threshold"] < 155
    assert g["heldout_n"] == 12 and g["heldout_agreement"] == pytest.approx(11 / 12)
    assert g["reliable"]
    assert c["ac10"]["checks_shown"] == ["arm_at_contact"]
    assert not c["ac10"]["pass"]                         # 12 held-out drives, not 40
    assert "not fitted" in c["checks"]["swing_path"]["geometry"]["status"]


def test_ac10_needs_forty_coach_labelled_held_out_drives():
    setup = {"view": "side", "hand": "right", "stroke": "forehand"}
    ok = calibrate.calibrate(RUB, labelled(30), labelled(40, offset=100), setup=setup)
    assert ok["ac10"]["pass"]
    player_only = calibrate.calibrate(RUB, labelled(30),
                                      labelled(40, offset=100, labeller="player"), setup=setup)
    assert not player_only["ac10"]["pass"] and not player_only["ac10"]["coach_labels"]


def test_too_few_held_out_or_too_little_agreement_is_not_shown():
    setup = {"view": "side", "hand": "right", "stroke": "forehand"}
    few = calibrate.calibrate(RUB, labelled(30), labelled(6, offset=100), setup=setup)
    assert not few["checks"]["arm_at_contact"]["geometry"]["reliable"]
    noisy = calibrate.calibrate(RUB, labelled(30),
                                labelled(12, offset=100, flip=(0, 1, 2, 3)), setup=setup)
    assert not noisy["checks"]["arm_at_contact"]["geometry"]["reliable"]


# ── priorities ───────────────────────────────────────────────────────────────
def swing_with(sid, verdicts):
    return {"id": sid, "candidate": {"status": "accepted"},
            "assessment": {cid: {"verdict": v} for cid, v in verdicts.items()}}


def test_priorities_group_recurring_faults_and_pick_the_best_rep():
    m, n = rubric.MEETS, rubric.NEEDS_WORK
    swings = [swing_with(1, {"spacing": n, "swing_path": m}),
              swing_with(2, {"spacing": n, "swing_path": n}),
              swing_with(3, {"spacing": m, "swing_path": m}),
              swing_with(4, {"spacing": n, "swing_path": m})]
    p = assess.priorities(swings, RUB)
    assert [x["check"] for x in p] == ["spacing"]        # swing path: 1 of 4, not recurring
    assert p[0]["needs_work"] == 3 and p[0]["examples"] == [1, 2, 4] and p[0]["best_rep"] == 3


def test_at_most_two_priorities():
    n = rubric.NEEDS_WORK
    checks = ["spacing", "swing_path", "arm_at_contact"]
    swings = [swing_with(i, dict.fromkeys(checks, n)) for i in range(1, 5)]
    assert len(assess.priorities(swings, RUB)) == config.PRIORITY_MAX


# ── vision ───────────────────────────────────────────────────────────────────
def test_vision_reads_are_cached_and_budgeted(tmp_path):
    fake = vision.FakeVision({"racket_face": ("open", 0.9)}, billable=True)
    cv = vision.CachedVision(fake, vision.ReadBudget(1), tmp_path)
    q = vision.questions_for(RUB, "contact")
    a1, cached1 = cv.ask(b"img", q, "state")
    a2, cached2 = cv.ask(b"img", q, "state")
    assert a1 == a2 and not cached1 and cached2 and fake.calls == 1
    with pytest.raises(vision.VisionBudgetExceeded, match="Nothing was sent"):
        cv.plan([(b"other", q, "state")])
    assert cv.plan([(b"img", q, "state")]) == 0          # cached: free


# ── labelling ────────────────────────────────────────────────────────────────
def test_label_page_hides_the_tool_verdicts():
    doc = {"swings": [{"id": 1, "candidate": {"status": "accepted"},
                       "events": {"contact": 1.5},
                       "assessment": {"spacing": {"verdict": "needs_work",
                                                  "reason": "SECRET-TOOL-REASON"}}}]}
    page = labelling.page(doc, RUB, "run1", {1: "swings/01.mp4"})
    assert "SECRET-TOOL-REASON" not in page and 'data-check="spacing"' in page
    assert 'data-check="forearm_rotation_grip"' not in page
    tmpl = labelling.template(doc, RUB, "run1")
    assert tmpl["swings"][0]["contact"] == 1.5 and len(tmpl["swings"][0]["verdicts"]) == 11


# ── the whole loop through the CLI ───────────────────────────────────────────
SWINGS = (1.5, 4.0, 6.5)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg not installed")
    path = tmp_path_factory.mktemp("m4") / "drill240.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "testsrc=size=320x180:rate=240", "-t", "8",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@pytest.fixture
def fakes(monkeypatch):
    made = {}

    def make_pose(name, **kw):
        return FakePose(swings=SWINGS, hand="right")

    def make_vision(name):
        if name == "none":
            return None
        made["vision"] = vision.FakeVision({"racket_face": ("square", 0.9)},
                                           billable=(name == "typesafe"))
        return made["vision"]
    monkeypatch.setattr(backends, "make", make_pose)
    monkeypatch.setattr(cli.backends, "make", make_pose)
    monkeypatch.setattr(cli.vision, "make", make_vision)
    return made


def analyze(clip, tmp_path, *extra):
    return cli.main(["analyze", str(clip), "--stroke", "forehand", "--view", "side",
                     "--hand", "right", "--backend", "fake",
                     "--output-dir", str(tmp_path / "out"), "--cache-dir", str(tmp_path / "cache"),
                     "--calibration-dir", str(tmp_path / "cal"), *extra])


def latest(tmp_path) -> Path:
    return max((tmp_path / "out").iterdir(), key=lambda p: p.stat().st_mtime_ns)


def write_cal(tmp_path, checks):
    path = rubric.calibration_path("side", "right", "forehand", RUB, tmp_path / "cal")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rubric": RUB.key, "checks": checks}))


def test_every_verdict_carries_its_evidence(clip, tmp_path, fakes):
    """AC-11: each verdict links its evidence frame, measured value and rubric rule."""
    write_cal(tmp_path, {
        "arm_at_contact": {"geometry": {"rule": "threshold", "direction": "above",
                                        "threshold": 150.0, **RELIABLE}},
        "racket_face": {"vision": RELIABLE}})
    assert analyze(clip, tmp_path, "--vision", "fake") == cli.DONE
    run = latest(tmp_path)
    doc = json.loads((run / "swings.json").read_text())
    verdicts = [v for s in doc["swings"] for v in (s.get("assessment") or {}).values()
                if v["verdict"] != rubric.CANNOT]
    assert len(verdicts) == 2 * len(SWINGS)
    for v in verdicts:
        ev = v["evidence"]
        src = ev["geometry"] if v["source"] == "geometry" else ev["vision"]
        assert src["frame"] and src.get("image") and (run / src["image"]).is_file()
        assert src.get("value") is not None or src.get("answer")
        assert v["rule"]["standard"] and v["rule"]["rubric"] == RUB.key
    pri = doc["assessment"]["priorities"]
    assert pri[0]["check"] == "racket_face" and pri[0]["needs_work"] == len(SWINGS)
    page = (run / "report.html").read_text()
    assert "1. Racket face" in page and "Verdicts by swing, with evidence" in page


def test_without_calibration_the_report_says_how_to_get_verdicts(clip, tmp_path, fakes):
    analyze(clip, tmp_path, "--no-render")
    run = latest(tmp_path)
    doc = json.loads((run / "swings.json").read_text())
    assert doc["assessment"]["calibration"] is None and doc["assessment"]["priorities"] == []
    assert "swing calibrate" in (run / "report.html").read_text()


def test_gateway_vision_needs_a_read_budget(clip, tmp_path, fakes, capsys):
    assert analyze(clip, tmp_path, "--vision", "typesafe") == cli.REFUSED
    assert "--max-vision-reads" in capsys.readouterr().err


def test_vision_over_budget_sends_nothing_and_keeps_the_run(clip, tmp_path, fakes):
    assert analyze(clip, tmp_path, "--vision", "typesafe", "--max-vision-reads", "2",
                   "--no-render") == cli.DONE
    info = json.loads((latest(tmp_path) / "swings.json").read_text())["assessment"]
    assert "Nothing was sent" in info["vision_error"] and fakes["vision"].calls == 0


def test_label_calibrate_and_reanalyze(clip, tmp_path, fakes):
    analyze(clip, tmp_path, "--no-render")
    run = latest(tmp_path)
    assert cli.main(["label", str(run)]) == cli.DONE
    assert (run / "label.html").is_file()
    labels = json.loads((run / "labels_template.json").read_text())
    for s in labels["swings"]:
        s["verdicts"]["arm_at_contact"] = "meets"
    lab = tmp_path / "labels.json"
    lab.write_text(json.dumps(labels))
    base = ["calibrate", "--view", "side", "--hand", "right", "--stroke", "forehand",
            "--calibration-dir", str(tmp_path / "cal")]
    assert cli.main(base + ["--train", str(run), str(lab), "--heldout", str(run),
                            str(lab)]) == cli.REFUSED          # same swings both sides
    assert cli.main(base + ["--train", str(run), str(lab)]) == cli.DONE
    cal_file = rubric.calibration_path("side", "right", "forehand", RUB, tmp_path / "cal")
    written = json.loads(cal_file.read_text())
    assert written["train_swings"] == len(SWINGS) and not written["ac10"]["pass"]
    assert "not fitted" in written["checks"]["arm_at_contact"]["geometry"]["status"]
    analyze(clip, tmp_path, "--no-render")                   # picks the calibration up
    doc = json.loads((latest(tmp_path) / "swings.json").read_text())
    assert doc["assessment"]["calibration"] is not None and doc["assessment"]["checks_shown"] == []


# ── marking the hit ──────────────────────────────────────────────────────────
def on_contact(example, basis):
    for f in example.features.values():
        f.update(frame="contact", contact_basis=basis)
    return example


def test_marked_and_guessed_hits_never_mix():
    setup = {"view": "side", "hand": "right", "stroke": "forehand"}
    marked = [on_contact(e, "marked") for e in labelled(30)]
    guessed = [on_contact(e, "estimated") for e in labelled(30, offset=50)]
    held = [on_contact(e, "marked") for e in labelled(12, offset=100)]
    held_guessed = [on_contact(e, "estimated") for e in labelled(12, offset=200)]
    cal = calibrate.calibrate(RUB, marked + guessed, held + held_guessed, setup=setup)
    arm = cal["checks"]["arm_at_contact"]["geometry"]
    assert arm["contact_basis"] == "marked"
    assert arm["train_n"] == 30 and arm["heldout_n"] == 12       # the guessed ones left out
    for basis, expected in (("marked", {"meets", "needs_work"}), ("estimated", {"cannot_assess"})):
        f = {"elbow_angle_at_contact": {"value": 170.0, "confidence": 0.9, "frame": "contact",
                                        "time": 1.0, "contact_basis": basis}}
        got = rubric.assess(RUB, f, {}, cal)["arm_at_contact"]
        assert got["verdict"] in expected
        assert basis == "marked" or "mark it" in got["reason"]


def test_marking_hits_on_the_label_page_and_measuring_at_them(clip, tmp_path, fakes, capsys):
    analyze(clip, tmp_path)
    run = latest(tmp_path)
    cli.main(["label", str(run)])
    page = (run / "label.html").read_text()
    assert "swings/01_label.mp4" in page and "This is the hit" in page
    times = json.loads((run / "swings" / "01_label.json").read_text())["times"]
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                            "stream=nb_read_frames", "-of", "csv=p=0",
                            str(run / "swings" / "01_label.mp4")], capture_output=True, text=True)
    assert int(probe.stdout.strip().strip(",")) == len(times)   # one time per frame shown

    labels = json.loads((run / "labels_template.json").read_text())
    for s in labels["swings"]:
        s["hit"] = round(s["contact"] + 0.03, 5)
        s["verdicts"]["arm_at_contact"] = "meets"
    lab = tmp_path / "labels.json"
    lab.write_text(json.dumps(labels))
    train = ["calibrate", "--view", "side", "--hand", "right", "--stroke", "forehand",
             "--calibration-dir", str(tmp_path / "cal2"), "--train"]
    assert cli.main(train + [str(run), str(lab)]) == cli.REFUSED     # measured at the guess
    assert "--contacts" in capsys.readouterr().err
    analyze(clip, tmp_path, "--no-render", "--contacts", str(lab))
    again = latest(tmp_path)
    got = [s["events"] for s in json.loads((again / "swings.json").read_text())["swings"]
           if s.get("events") and s["candidate"]["status"] != "rejected"]
    assert [e["contact"] for e in got] == [s["hit"] for s in labels["swings"]]
    assert all(e["contact_source"] == "manual" for e in got)
    assert cli.main(train + [str(again), str(lab)]) == cli.DONE


def test_a_labels_file_without_hits_is_refused_as_contacts(clip, tmp_path, fakes, capsys):
    lab = tmp_path / "labels.json"
    lab.write_text(json.dumps({"swings": [{"contact": 1.5, "hit": None, "verdicts": {}}]}))
    assert analyze(clip, tmp_path, "--contacts", str(lab)) == cli.REFUSED
    assert "no swing has its hit marked" in capsys.readouterr().err


def test_a_marked_hit_far_from_the_guess_still_finds_its_swing(clip, tmp_path, fakes):
    analyze(clip, tmp_path)
    run = latest(tmp_path)
    cli.main(["label", str(run)])
    labels = json.loads((run / "labels_template.json").read_text())
    first = labels["swings"][0]
    first["hit"] = round(first["contact"] - 0.5, 5)      # the tool followed the arm's return
    lab = tmp_path / "labels.json"
    lab.write_text(json.dumps(labels))
    analyze(clip, tmp_path, "--no-render", "--contacts", str(lab))
    doc = json.loads((latest(tmp_path) / "swings.json").read_text())
    assert doc["unused_overrides"] == []
    ev = next(s["events"] for s in doc["swings"]
              if s.get("events") and s["events"]["contact_source"] == "manual")
    assert ev["contact"] == first["hit"] and ev["detected_contact"] == first["contact"]
    assert ev["start"] is None or ev["start"] <= ev["contact"]
    assert ev["end"] is None or ev["end"] >= ev["contact"]
