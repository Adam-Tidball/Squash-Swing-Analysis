"""Following the ball and the racket: made-up clips with a known answer."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from swing import ball, follow, racket, render, report
from swing import config as cfg
from swing.ball import BallPath
from swing.calibrate import _basis
from swing.events import SwingEvents, apply_overrides
from swing.ingest import Rendition
from swing.pipeline import Window
from swing.racket import RacketWatch
from swing.rubric import features
from swing.track import PlayerTrack
from swing.upstream.skeleton import INDEX as J

W, H, FPS = 640, 480, 240.0
N = 200
HIT = 120                       # the frame the ball turns round in
WRIST = (300.0, 250.0)


def standing(times, *, wrist=WRIST, shoulder_y=180.0) -> PlayerTrack:
    """A still player 300 px tall whose right wrist is at ``wrist``."""
    xy = np.full((17, 2), np.nan)
    for name, p in {"left_shoulder": (370, shoulder_y), "right_shoulder": (350, shoulder_y),
                    "left_hip": (370, 280), "right_hip": (350, 280), "left_knee": (370, 340),
                    "right_knee": (350, 340), "left_ankle": (370, 400), "right_ankle": (350, 400),
                    "right_elbow": (325, 220), "right_wrist": wrist, "left_elbow": (390, 220),
                    "left_wrist": (400, 260)}.items():
        xy[J[name]] = p
    n = len(times)
    return PlayerTrack(times=np.asarray(times), xy=np.tile(xy, (n, 1, 1)),
                       scores=np.ones((n, 17)),
                       boxes=np.tile([290 / W, 110 / H, 120 / W, 300 / H], (n, 1)),
                       width=W, height=H)


def clip(path: Path, spots, *, fps=FPS) -> Rendition:
    """``spots(i)`` gives the centres of the balls in frame ``i``, over a still background."""
    rng = np.random.default_rng(0)
    back = Image.fromarray(rng.integers(90, 150, (H // 16, W // 16, 3), dtype=np.uint8)
                           ).resize((W, H), Image.NEAREST)
    with render.Writer(path, W, H, 30) as out:
        for i in range(N):
            img = back.copy()
            d = ImageDraw.Draw(img)
            for x, y in spots(i):
                d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(250, 250, 60))
            out.write(img)
    return Rendition(path=path, source_identity="x", start=0.0, duration=N / fps,
                     target_fps=None, width=W, height=H, real_times=np.arange(N) / fps)


def incoming(i, *, hit=HIT, dy=0.0):
    """In from the left on a gentle curve, then away three times as fast."""
    end = np.array([262.0, 262.0 + dy])
    if i <= hit:
        k = hit - i
        return end - [2.4 * k, 0.5 * k - 0.004 * k * k]
    return end - [7.0 * (i - hit), 0.0]


@pytest.fixture(scope="module")
def ball_clip(tmp_path_factory):
    pytest.importorskip("cv2")
    return clip(tmp_path_factory.mktemp("ball") / "in.mp4", lambda i: [incoming(i)])


def test_ball_path_ends_at_the_hit(ball_clip):
    """The wrist's guess is 25 ms early; the ball gives the hit to about two frames."""
    pt = standing(ball_clip.real_times)
    got = ball.follow(ball_clip, pt, peak=(HIT - 6) / FPS, hand="right")
    assert got.status == ball.SEEN
    assert abs(got.contact - HIT / FPS) <= 2.5 / FPS
    truth = np.array([incoming(round(t * FPS)) for t in got.times])
    assert np.abs(got.xy - truth).max() < 4


@pytest.mark.parametrize("case", ["no ball", "leaving", "passes far away", "camera turning"])
def test_ball_says_it_cannot_tell(tmp_path, case):
    pytest.importorskip("cv2")
    spots = {
        "no ball": lambda i: [],
        "leaving": lambda i: [(262 - 2.4 * (i - 60), 262)] if i > 60 else [],
        "passes far away": lambda i: [(20 + 2.4 * i, 40)] if i < HIT else [],
        # Four marks sliding together, one of which ends by the hand.
        "camera turning": lambda i: [incoming(i) + [0, dy] for dy in (0, -90, 60, 120)]
        if i < HIT else [],
    }[case]
    r = clip(tmp_path / "c.mp4", spots)
    got = ball.follow(r, standing(r.real_times), peak=(HIT - 6) / FPS, hand="right")
    assert got.status == ball.CANT_TELL and got.reason and got.contact is None
    assert "contact" not in got.as_dict()


def test_ball_needs_slow_motion(tmp_path):
    pytest.importorskip("cv2")
    r = clip(tmp_path / "c.mp4", lambda i: [incoming(i)], fps=60.0)
    got = ball.follow(r, standing(r.real_times), peak=HIT / 60, hand="right")
    assert got.status == ball.CANT_TELL and "slow motion" in got.reason


def test_two_paths_that_disagree_are_not_guessed_between():
    a = {"frames": 40, "reach": 0.9, "contact": 1.00}
    near = {"frames": 30, "reach": 0.4, "contact": 1.05}
    alike = {"frames": 30, "reach": 0.8, "contact": 1.05}
    hidden = {"frames": 30, "reach": np.nan, "contact": 1.05}
    assert ball._choose([a]) is a
    assert ball._choose([a, near]) is near          # the shadow is the longer path
    assert ball._choose([a, alike]) is None
    assert ball._choose([a, hidden]) is None
    assert ball._choose([hidden]) is None


# ── what the answer is used for ──────────────────────────────────────────────
def swing(contact=0.5) -> SwingEvents:
    return SwingEvents(start=0.1, backswing_top=0.3, contact=contact, end=0.7, peak_speed=5.0)


def followed(contact) -> BallPath:
    return BallPath(ball.SEEN, contact=contact, times=np.array([contact - 0.1, contact]),
                    xy=np.array([[10.0, 10], [20, 20]]))


def test_ball_times_the_hit_and_a_mark_beats_it():
    pt = standing(np.arange(N) / FPS)
    events = {0: swing(), 1: swing(2.0), 2: "no events"}
    follow.time_by_ball(events, {0: pt, 1: pt}, {0: followed(0.53), 1: ball.cant_tell("lost")},
                        hand="right", min_score=None)
    assert (events[0].contact, events[0].contact_source) == (0.53, "ball_path")
    assert events[0].detected_contact == 0.5
    assert (events[1].contact, events[1].contact_source) == (2.0, "wrist_peak")

    assert apply_overrides([events[0]], [(0.54, 0.53)]) == []
    assert (events[0].contact, events[0].contact_source) == (0.54, "manual")


def test_an_end_before_the_hit_is_dropped():
    pt = standing(np.arange(N) / FPS)
    early = swing()
    early.end = 0.51
    events = {0: early}
    follow.time_by_ball(events, {0: pt}, {0: followed(0.53)}, hand="right", min_score=None)
    assert events[0].contact == 0.53 and events[0].start == 0.1
    assert events[0].end is None and "end not found" in events[0].flags[-1]


def test_ball_timed_values_are_their_own_kind():
    """They are not mixed with marked or wrist-timed values when checks are learned."""
    pt = standing(np.arange(N) / FPS)
    ev = swing()
    ev.contact_source = "ball_path"
    f = features(pt, ev, hand="right")["elbow_angle_at_contact"]
    assert f["contact_basis"] == "ball"
    ex = type("Ex", (), {"features": {"elbow_angle_at_contact": f}})
    assert _basis(ex, "elbow_angle_at_contact") == "ball"


# ── the racket ───────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def still(tmp_path_factory):
    return clip(tmp_path_factory.mktemp("still") / "s.mp4", lambda i: [])


def finder(offset, score=0.9):
    """A detector that sees one racket at ``offset`` from where ``WRIST`` is, in pixels.

    The crop is centred on the player's box, so the wrist's place in it is fixed.
    """
    def find(crop):
        corner = np.array([350 - 0.85 * 300, 260 - 0.85 * 300])
        x, y = np.array(WRIST) - np.floor(corner) + offset
        return [(np.array([x - 15, y - 20, x + 15, y + 20]), score)]
    return find


@pytest.mark.parametrize("offset, wrist, expected", [
    ((0, -95), WRIST, "up"),                   # held above the shoulder from a low hand
    ((-20, 30), WRIST, "low"),                  # racket and hand both low
    ((0, 85), (300.0, 185.0), "cannot_tell"),   # low racket, but the hand is up
    ((-250, 0), WRIST, "cannot_tell"),          # somebody else's
])
def test_racket_rule(still, offset, wrist, expected):
    pt = standing(still.real_times, wrist=wrist)
    got = racket.watch(still, pt, swing(), hand="right", finder=finder(offset))
    assert got.status == expected
    assert (got.reason is None) == (expected != "cannot_tell")


def test_racket_not_found_is_not_low(still):
    got = racket.watch(still, standing(still.real_times), swing(), hand="right",
                       finder=lambda crop: [])
    assert got.status == "cannot_tell" and got.looked and not got.boxes


def test_racket_model_output_is_read_as_boxes():
    """Sigmoid scores, centre-size boxes in shares of the crop, rackets only."""
    logits = np.full((1, 3, 80), -9.0)
    logits[0, 1, cfg.RACKET_CLASS] = 3.0
    logits[0, 2, 0] = 5.0                       # a person
    boxes = np.array([[[0.1, 0.1, 0.1, 0.1], [0.5, 0.25, 0.2, 0.1], [0.5, 0.5, 1, 1]]])

    class Session:
        def get_inputs(self):
            return [type("I", (), {"name": "pixel_values"})]

        def run(self, _, feed):
            assert feed["pixel_values"].shape == (1, 3, 640, 640)
            return [logits, boxes]

    f = racket.RacketFinder()
    f.session = Session()
    (box, score), = f(Image.new("RGB", (200, 200)))
    assert np.allclose(box, [80, 40, 120, 60]) and score == pytest.approx(0.953, abs=1e-3)


# ── cache, drawing, report ───────────────────────────────────────────────────
def test_answers_are_kept_and_read_back(still, tmp_path):
    pt, events = standing(still.real_times), {0: swing()}
    windows, calls = [Window(still, [0])], []

    def counting(crop):
        calls.append(1)
        return finder((0, -95))(crop)

    ask = {"hand": "right", "finder": counting, "cache_dir": tmp_path}
    first = follow.watch_rackets(windows, events, {0: pt}, **ask)[0]
    n = len(calls)
    again = follow.watch_rackets(windows, events, {0: pt}, **ask)[0]
    assert len(calls) == n and again.as_dict() == first.as_dict()
    assert np.allclose(again.boxes[0]["box"], first.boxes[0]["box"])
    follow.watch_rackets(windows, events, {0: pt}, **ask, reuse=False)
    assert len(calls) == 2 * n


def test_ball_answers_are_kept_and_read_back(ball_clip, tmp_path):
    pt, events = standing(ball_clip.real_times), {0: swing((HIT - 6) / FPS)}
    first, again = (follow.follow_balls([Window(ball_clip, [0])], events, {0: pt}, hand="right",
                                        cache_dir=tmp_path)[0] for _ in range(2))
    assert first.status == again.status == ball.SEEN and first.contact == again.contact
    assert np.allclose(first.xy, again.xy)


def test_swing_clip_draws_both_tracks(still, tmp_path):
    pt = standing(still.real_times)
    ev = swing()
    path = BallPath(ball.SEEN, contact=0.5, times=np.array([0.40, 0.45, 0.5]),
                    xy=np.array([[60.0, 60], [80, 60], [100, 60]]))
    seen = RacketWatch("up", boxes=[{"time": 0.45, "box": np.array([200.0, 80, 240, 130]),
                                     "score": 0.9}], looked=[0.45])
    render.swing_clip(still, pt, ev, tmp_path / "a" / "01.mp4", swing_id=1, hand="right",
                      metrics={}, ball=path, racket=seen)
    render.swing_clip(still, pt, ev, tmp_path / "b" / "01.mp4", swing_id=1, hand="right",
                      metrics={}, ball=ball.cant_tell("lost"), racket=RacketWatch("cannot_tell"))
    k = round(0.45 * FPS)       # the clip starts with the video: the swing starts 0.1 s in
    a, b = (list(render.frames(tmp_path / d / "01.mp4"))[k].astype(int) for d in "ab")
    assert np.abs(a[80:130, 199:202] - b[80:130, 199:202]).mean() > 40      # racket's box
    assert np.abs(a[58:62, 58:62] - b[58:62, 58:62]).mean() > 40            # ball's first dot
    assert "can't tell (lost)" in render.follow_line(ball.cant_tell("lost"), None)


def test_report_says_what_was_followed():
    def entry(sid, state, source="wrist_peak", **ball_said):
        return {"id": sid, "candidate": {"status": "accepted"}, "racket": {"status": state},
                "events": {"contact_source": source}, "ball": ball_said}
    swings = [entry(1, "up", "ball_path"), entry(2, "low", reason="lost it"),
              entry(3, "cannot_tell", "manual", reason="lost it")]
    text = "".join(report._racket(swings, {"clips": {2: "swings/02.mp4"}}))
    assert "above the shoulder in 1" in text and "Can't tell in 1" in text
    assert '<a href="swings/02.mp4">#2</a>' in text and "not a verdict" in text
    assert report._racket([{"id": 1}], {}) == []
    assert [report._timed_by(s) for s in swings] == ["ball", "wrist (ball: lost it)", "you"]
