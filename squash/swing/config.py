"""Every tunable, with its reason. Snapshotted into each run's ``run.json``.

The RFP's rule is that no threshold is invented silently. Values here are
either plumbing (paths, formats), safety limits, or starting points that say
where they came from and what will replace them. None is a technique
threshold: those come from coach-labelled reps in M4.

Override per run from the CLI where a flag exists. Otherwise edit here.
``run.json`` stores this snapshot with the run's CLI overrides applied, plus
the request itself (``request``), so it records what each run used.
"""

from __future__ import annotations

import os
from pathlib import Path

SQUASH_DIR = Path(__file__).resolve().parents[1]
# Data stays beside the project in a checkout. Set SWING_DATA_DIR to put it
# elsewhere (needed for a non-editable install, which has no project dir).
DATA_DIR = Path(os.environ.get("SWING_DATA_DIR") or SQUASH_DIR / "data")
CACHE_DIR = DATA_DIR / "cache"        # renditions and pose responses, reused across runs
OUTPUT_DIR = DATA_DIR / "output"      # one folder per run
RUN_STAMP_FORMAT = "%Y%m%d-%H%M%S"

# ── Capture (FR-1, FR-2) ─────────────────────────────────────────────────────
# The capture protocol asks for 240 fps. Warn below 200 rather than 240: a
# native file measures 239.98 and the 120 fps mode is a different setup, not a
# rounding error.
MIN_CAPTURE_FPS = 200.0
# Clips shorter than this cannot hold a swing window (FR-5: 1.0 s + 0.75 s).
MIN_CLIP_SECONDS = 1.75

# ── Renditions ───────────────────────────────────────────────────────────────
# Upstream's choice: ViTPose caps the long edge at 2048 px internally, so more
# is upload time for nothing. 1080 is upstream's tested value.
INFERENCE_HEIGHT = 1080
# Visually lossless for H.264. Upstream uses 23 for its uploads; 18 because a
# 240 fps window is short and wrist detail is what the fine pass is for.
CONVERT_CRF = 18
# Bytes hashed from each end of a source file for its cache identity, plus its
# size. Hashing a whole 2 GB slo-mo file on every run is slow; a re-export or
# a trim changes the ends. Renditions (small) are hashed in full.
SOURCE_HASH_BYTES = 4 * 1024 * 1024

# ── Coarse pass (FR-4) ───────────────────────────────────────────────────────
# The RFP default. PROPOSAL.md recommends 15 pending M0's price per frame. The
# gateway does not subsample (`video_fps` is detector cadence), so this rate is
# produced locally with ffmpeg before upload.
COARSE_FPS = 30.0
# Frames per gateway request. 900 is the gateway's own default cap when
# `video_max_frames` is unset; staying at it avoids relying on an
# unverified larger limit. M0 measures the real limit.
CHUNK_FRAMES = 900

# ── Fine pass (FR-5) ─────────────────────────────────────────────────────────
WINDOW_BEFORE_S = 1.0    # RFP default
WINDOW_AFTER_S = 0.75    # RFP default

# ── Pose ─────────────────────────────────────────────────────────────────────
POSE_MODEL = "usyd-community/vitpose-plus-large"
GATEWAY_BASE_URL = "https://gateway.vlm.run/v1/openai"
REQUEST_TIMEOUT = 1800.0  # upstream: video pose takes minutes, not seconds
PRECISION = 4             # upstream: decimal places on normalized coordinates
PERSON_IOU = 0.6          # upstream: above this, two boxes are the same person

# Local stand-in (MediaPipe Pose Landmarker). Not part of the RFP's stack;
# see DECISIONS.md. The model file is downloaded on first use, checked against
# this hash, and kept out of git.
MEDIAPIPE_MODEL = DATA_DIR / "models" / "pose_landmarker_heavy.task"
MEDIAPIPE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                       "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task")
MEDIAPIPE_MODEL_SHA256 = "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b"

# Most windows tracked at once on this computer, to bound memory.
MAX_POSE_WORKERS = 4

# ── Input checks after pose (FR-2, FR-6) ─────────────────────────────────────
# Starting points for warnings, not verdicts. Each says what it guards.
# A box this close to the frame edge (normalized) counts as touching it.
EDGE_MARGIN = 0.01
# Warn when the player's box touches an edge in more than this share of
# posed frames: an occasional lunge to the edge is fine, a cropped player is not.
CLIPPED_WARN_SHARE = 0.05
# Warn when a second distinct person appears in more than this share of
# frames (solo-practice scope: one visible player).
MULTI_PERSON_WARN_SHARE = 0.05
# Warn when nobody is detected in more than this share of frames.
NOBODY_WARN_SHARE = 0.10


# ── Player lock (FR-6) ───────────────────────────────────────────────────────
# Starting points, to check on real footage in the M2 review. The lock keeps
# the person whose box best overlaps the player's previous box. Below this
# IoU it is treated as someone else (or a bad frame), and the player counts
# as unseen for that frame rather than swapping bodies.
LOCK_MIN_IOU = 0.2
# Unseen for longer than this, the lock is re-acquired on the largest person
# and the re-lock is recorded. Half a second is under the shortest gap
# between two drives in a solo drill.
LOCK_LOST_S = 0.5

# ── Signal (FR-7) ────────────────────────────────────────────────────────────
# Keypoints scored below this count as unseen. None until M0 shows whether
# the gateway returns scores at all (G1); 0.5 suited MediaPipe's visibility
# on the YouTube check. Override per run with --min-score.
MIN_KEYPOINT_SCORE = None
# Gaps up to this long are interpolated; longer ones stay unseen and are
# flagged. 0.1 s is a third of a drive's fast phase (~0.3 s), so a filled
# gap can never hide the whole hit.
MAX_FILL_S = 0.1
# Smoothing span for speeds, in real seconds: upstream gait.py's 3-frame
# median + mean, at 240 fps. A sparser track (the coarse pass) is not
# smoothed: at 15 fps three samples span 0.2 s and flattened a drive's peak
# to about a third on the synthetic swing.
SMOOTH_S = 3 / 240

# ── Candidate swings, coarse pass (FR-4) ─────────────────────────────────────
# Set on hand-marked online clips (findings/2026-12-22-online-footage.md); to
# recheck on the player's own 240 fps footage. A candidate is a peak in net
# wrist speed at least CANDIDATE_REL_PEAK of the session's reference (the
# median peak: in a drill clip most large peaks are drives) and at least
# CANDIDATE_MIN_SPEED, the floor for clips with few swings.
CANDIDATE_REL_PEAK = 0.65
CANDIDATE_MIN_SPEED = 2.8      # torso lengths/s, net over CANDIDATE_SPAN_S
# Wrist speed for finding swings is the net movement relative to the hips over
# this span.
CANDIDATE_SPAN_S = 0.3
# A shorter span that times the peak and tells a hit from the arm returning.
QUICK_SPAN_S = 0.1
# Median filter before it, which drops one- and two-frame tracking jumps.
NET_MEDIAN_S = 0.1
# Two peaks closer than this are one swing (the backswing peak is the
# slower one). Drives in a solo drill come 1.5-3 s apart.
MIN_SWING_GAP_S = 0.8
# Around each peak, the span the non-swing rules look at.
FEATURE_SPAN_S = 0.3

# ── Non-swing rules (FR-10) ──────────────────────────────────────────────────
# Each rejection is recorded with its rule; none is a technique judgement.
# Walking: the hips move faster than the wrist moves relative to them. Real
# drives hit on the run reached 0.8 (1.2 in one clip) on online footage.
WALK_HIP_RATIO = 1.25
# Arm return: a candidate this soon after a swing, whose fastest movement over
# QUICK_SPAN_S is under this share of that swing's. Real back-to-back swings
# in online footage were 0.47 or more; the synthetic arm return is about 0.3.
RETURN_WITHIN_S = 1.5
RETURN_REL_SPEED = 0.45
# Ball pickup: around the peak, the wrist comes within this many torso lengths
# of ankle height, for longer than a one-frame tracking error. Drives meet the ball around knee height (Squash Canada).
PICKUP_FLOOR_MARGIN = 0.25
ANKLE_MIN_SCORE = 0.5          # below this an ankle is a guess, not a floor height
# Too small a movement to be a swing: wrist path length over the feature span.
MIN_WRIST_TRAVEL = 1.0         # torso lengths
# Bouncing the ball on the racket moves the wrist up and down. A drive sweeps it
# sideways in the picture, by 0.45 torso lengths or more in the online clips.
MIN_SIDEWAYS = 0.4             # torso lengths, relative to the hips
# Reject a candidate with no sharp sound this close to it. The rise is in
# log10 power (swing.sound). No real swing in the marked clips was under 0.4,
# but some came close, so this only catches silence. Skipped when the clip has
# no sound as sharp as SOUND_USABLE_RISE, or isn't in real time.
SOUND_WITHIN_S = 0.15
SOUND_MIN_RISE = 0.4
SOUND_USABLE_RISE = 1.0
# Flag (not reject) a candidate whose wrist is seen in less than this share
# of the feature span: the peak may be a tracking jump.
MIN_SEEN_SHARE = 0.6
# Shadow swings are rejected only when the clip's sound is usable and quiet.

# ── Events, fine pass (FR-8) ─────────────────────────────────────────────────
# Contact is searched this far either side of the coarse peak: more than
# two coarse frames at 15-30 fps.
CONTACT_SEARCH_S = 0.15
# Swing start / end: where hitting-wrist speed falls below this share of the
# swing's peak, before and after contact. Starting points for the review.
START_REL_SPEED = 0.2
END_REL_SPEED = 0.2
# Contact is the vertex of a parabola fitted to wrist speed within this span
# either side of the fastest frame. On the synthetic swing, the plain argmax
# missed by a median 8.3 ms (AC-3's limit is 8): the peak is flat over
# several frames and jitter moves it. A ±40 ms fit gave 1.6 ms. A wider fit
# did better on the synthetic (symmetric) peak, but a real drive's peak is
# probably asymmetric, so the narrower span is the safer start. Both the
# fitted and the argmax contact are recorded for AC-3 to decide. 0 = no fit.
PEAK_FIT_S = 0.04
# Contact is searched only among frames whose hitting wrist scores at least this
# (all frames, when none does or the backend gives no scores). A hidden wrist's
# guessed position jumps, and the jump beats the real swing: on online slow-motion
# clips that put contact 85 ms early. Even so, the wrist is fastest shortly
# before the hit (see findings/2026-12-22-slow-motion-contact.md).
CONTACT_MIN_SCORE = 0.5
# A manual contact (override file) replaces the detected one within this.
OVERRIDE_TOLERANCE_S = 0.3
# A hit marked this far from the detected contact means the tool followed another
# movement, so the swing's start and end are found again around the hit. The
# wrist's peak speed is then read within the same distance of the hit; tracked
# hits were 12-45 ms from the peak.
HIT_PEAK_S = 0.15
# A hand-marked hit counts as measured only if the run's contact is this close:
# under one frame at 240 fps.
HIT_MATCH_S = 0.004
# Overlapping windows are merged into one request while the union stays
# within CHUNK_FRAMES, so no frame is billed twice.

# ── Ball (swing.ball) ────────────────────────────────────────────────────────
# Set on 8 online slow-motion hits, then checked on others
# (findings/2026-12-23-ball-and-racket.md). Unless they say otherwise, sizes,
# distances and speeds are in player heights (the height of the player's box).
BALL_MIN_FPS = 90.0            # below this the ball is seen too few times on its way in
BALL_BEFORE_S = 0.5            # searched before the wrist's fastest moment
BALL_AFTER_S = 0.25           # and after it
BALL_PLAYER_HEIGHT = 420       # pixels the player is scaled down to
BALL_GAP_S = 14 / 240          # compared with frames this far either side
BALL_MIN_CHANGE = 7            # colour difference (0-255) that counts as a change
BALL_MAX_SIZE = 0.075          # a squash ball is 0.02; motion blur stretches it
BALL_SPOTS = 30                # strongest spots kept per frame
BALL_SPEED = (0.72, 9.6)       # heights/s, across the picture: about 1 to 16 m/s
BALL_SEED_S = (8 / 240, 14 / 240)   # a path starts from two spots this far apart
BALL_CURVE_S = 12 / 240        # and is extended along its last part, this long
BALL_PATH_TOL = 0.008          # how far a spot may be from where the path points
BALL_SMOOTH = 0.012            # and the whole path from one gentle curve (rms)
BALL_MIN_SEEN_S = 20 / 240     # shorter paths are usually something else
# In torso lengths, like the other body measures. A racket is about 1.4 long.
BALL_REACH = 1.6               # the path must end this near the hitting hand
BALL_CLOSING = 1.0             # and get nearer to it this fast (torso lengths/s)
BALL_COMES_IN = 0.4            # by at least this much in all
BALL_HAND_SCORE = 0.3          # a hand scored lower than this is a guess
BALL_FROM_PEAK_S = (-0.2, 0.2)      # when the hit may be, from the wrist's peak
# Two other things moving within this share of the same way: the camera is turning.
BALL_SCENE_MATCH = 0.25
# Another path at least this share as long, ending more than BALL_AGREE_S away,
# makes the answer "can't tell" unless one ends BALL_NEARER closer to the hand.
BALL_RIVAL_SHARE = 0.6
BALL_AGREE_S = 0.02
BALL_NEARER = 0.3
BALL_SHOWN_AFTER_S = 0.1       # its path stays on the swing clip this long after the hit

# ── Racket in the backswing (swing.racket) ───────────────────────────────────
# D-FINE medium (Apache-2.0), a general object detector whose classes include
# "tennis racket". Downloaded on first use like the pose model.
RACKET_MODEL = DATA_DIR / "models" / "dfine_m_coco.onnx"
RACKET_MODEL_URL = ("https://huggingface.co/onnx-community/dfine_m_coco-ONNX/resolve/"
                    "489756db2825cb068a588fe930af239a656d1fe1/onnx/model.onnx")
RACKET_MODEL_SHA256 = "70aaa837978a06ba44ad17398c7079ae5a1a7b1a9032b5d7053981e1ada02d6b"
RACKET_CLASS = 38              # "tennis racket" among COCO's 80 classes
# Set on 46 backswings from online squash clips, labelled by eye
# (findings/2026-12-23-ball-and-racket.md). Distances are in torso lengths.
RACKET_MIN_SCORE = 0.4
RACKET_FROM_WRIST = 0.8        # the box must come this near the hitting wrist
# Looked for at the highest wrist and this long before it: one blurred frame
# should not decide.
RACKET_LOOKS_S = (0.0, 0.08, 0.16)
# "Low" also needs the wrist this far below the shoulder at its highest.
RACKET_WRIST_LOW = 0.15
# For the swing clips, the racket is also looked for this often, from this long
# before the top of the backswing until the hit.
RACKET_DRAW_EVERY_S = 0.05
RACKET_DRAW_BEFORE_S = 0.3

# ── Metrics (FR-9) ───────────────────────────────────────────────────────────
# A metric is reported only when every keypoint it uses scores at least this
# (with scores), or is seen (without). Below it, the value is shown as low
# confidence and left out of medians and trends (RFP). 0.5 matches the
# keypoint gate that suited MediaPipe; to recheck on ViTPose in M0.
METRIC_MIN_CONFIDENCE = 0.5
# A joint unseen at contact may be taken from the nearest seen frame within
# this; beyond it the metric is missing. Half of MAX_FILL_S.
METRIC_NEAREST_S = 0.05
# Kinetic chain: peak speeds of hips, shoulders, elbow and wrist are looked
# for from swing start to this long after contact.
CHAIN_AFTER_CONTACT_S = 0.05
# A segment counts in the chain only if its peak speed is at least this many
# times its median speed over the whole window (which includes stillness
# before and after the swing): a body part that barely moves has a "peak"
# made of keypoint jitter, and ranking it would report noise as order.
# Starting point: a still synthetic hip peaked at ~2x its median from jitter.
CHAIN_MIN_PEAK_RATIO = 3.0
# Wrist path aligned on contact, for consistency and the curves chart.
ALIGN_BEFORE_S = 0.4
ALIGN_AFTER_S = 0.3
ALIGN_STEP_S = 1 / 120
# Swings named in the report as most different from the session: at most
# this many (the RFP's three), at most a quarter of the swings measured, and
# only swings whose mean robust z-score (median absolute deviation units)
# reaches MOST_DIFFERENT_MIN_SCORE. With four swings, naming three as "most
# different" says nothing; a swing within one MAD of the session is ordinary.
MOST_DIFFERENT = 3
MOST_DIFFERENT_MIN_SCORE = 1.0

# ── Rendering and report (M3) ────────────────────────────────────────────────
# Per-swing clips play at this rate; a 240 fps window plays 8x slowed.
CLIP_PLAYBACK_FPS = 30
# Wrist trail on video, in real seconds.
TRAIL_S = 0.25
# The report's player (swing.player). A keyframe this often keeps stepping quick in a
# browser: showing any frame decodes at most this many.
PLAYER_KEYFRAME_EVERY = 8
PLAYER_CRF = 23                # x264's own default; drawn on, not measured from
# Between two posed frames up to this far apart the skeleton is drawn part-way, and
# shown as filled in. The coarse pass poses every 1/30 s.
PLAYER_FILL_S = 0.1
# Contact sheet thumbnail height, px.
THUMB_HEIGHT = 320

# ── Technique assessment (M4: FR-15 to FR-17, AC-10, AC-11) ─────────────────
RUBRIC = SQUASH_DIR / "rubrics" / "squash_canada_drive_v1.json"
CALIBRATION_DIR = DATA_DIR / "calibration"   # one file per setup (view, hand, stroke)
# Calibration only fits a check when the training labels hold at least this
# many swings of each verdict: fewer, and a learned threshold is one or two
# reps' accident. A starting point, not a statistical guarantee.
CAL_MIN_PER_CLASS = 5
# A check is shown as a verdict only with at least this many held-out
# (unseen in fitting) labelled swings, excluding Can't assess, and at least
# AC10_MIN_AGREEMENT agreement with them (RFP AC-10: 80% per reported check).
CAL_MIN_HELDOUT = 10
AC10_MIN_AGREEMENT = 0.80
# AC-10's test set: coach labels on this many held-out drives.
AC10_MIN_HELDOUT_DRIVES = 40
# A vision answer is used only when the model gives its choice at least this
# probability; otherwise Can't assess (RFP: low confidence never guesses).
# Starting point; vision agreement is measured on held-out labels like geometry.
VISION_MIN_CONFIDENCE = 0.6
# The vision model: the one the deadlift demo settled on for fixed-choice
# reads (m0/keyframe_probe uses it too). Unverified for squash until M0.
VISION_MODEL = "google/gemma-4-26b-a4b-it"
TYPESAFE_BASE_URL = "https://gateway.vlm.run/typesafe"
# Report priorities (RFP: group by recurring faults, at most two). A fault
# recurs when a calibrated check says Needs work on at least this many swings
# and this share of the swings it assessed. Product choices, not technique
# thresholds.
PRIORITY_MAX = 2
PRIORITY_MIN_SWINGS = 2
PRIORITY_MIN_SHARE = 0.25

# ── Scoring (AC-1 to AC-3) ───────────────────────────────────────────────────
# A detection matches a labelled swing when contacts are this close; well
# under MIN_SWING_GAP_S, so one detection cannot match two swings.
MATCH_TOLERANCE_S = 0.3
AC1_MIN_RECALL = 0.90          # RFP targets
AC2_MIN_PRECISION = 0.90
AC3_MAX_MEDIAN_ERROR_MS = 8.0


def snapshot(**overrides) -> dict:
    """Every setting above as plain JSON values, with a run's overrides applied."""
    out = {}
    for name, value in {**{k: v for k, v in globals().items() if k.isupper()},
                        **overrides}.items():
        out[name] = str(value) if isinstance(value, Path) else value
    return out
