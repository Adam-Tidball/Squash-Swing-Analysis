# squash

Turns an iPhone slo-mo clip of solo squash practice into a per-swing
technique report. This project lives in a fork of
[jeremyipark/vision-demos](https://github.com/jeremyipark/vision-demos)
(Apache-2.0) and builds on its [`running`](../running) demo.

**Stage: M4 (technique assessment).** `swing analyze` ingests a clip with
real-time timing, runs the input checks and a coarse pose pass, finds
candidate swings and rejects non-swings, poses full-rate windows around
them, and labels each swing's start, backswing top, contact and end (M2).
It measures the RFP's v1 body metrics and writes an annotated video, swing
clips, a contact sheet and `report.html` (M3). It then judges each drive
against the coaching rubric, with evidence for every verdict (M4).
Verdicts need calibration against a coach's labels first: see "Technique
verdicts" below. `swing score` checks swing detection against hand labels
(AC-1 to AC-3). M2's review items are in [M2_REVIEW.md](M2_REVIEW.md). M1 to
M4 were built before the M0 and M2 reviews, at Adam's request. M0 itself
still needs real 240 fps footage and a key, and AC-10 needs a coach. See [PROPOSAL.md](PROPOSAL.md) for the plan and
[DECISIONS.md](DECISIONS.md) for the choices made along the way.

## Set up

```bash
conda env create -f squash/environment.yml     # also installs the swing command
conda activate squash
cp .env.example .env          # at the repo root; paste VLMRUN_API_KEY=
```

**Taking it to the court?** Follow [COURT_GUIDE.md](COURT_GUIDE.md) instead: a
shorter setup, how to film, and what the report can and can't tell you.

Without conda: Python 3.11+, ffmpeg on the PATH, then
`pip install -e "squash[m0,test]"` from the repo root (`[m0]` brings
MediaPipe and the M0 tools' needs; the bare package needs neither).

Footage, poses and run outputs stay under `running/data/` and
`squash/data/`, which are both gitignored. Set `SWING_DATA_DIR` to keep
`swing`'s data somewhere else.

## Analyze a clip

```bash
swing probe clip.MOV                         # what the clip's clock says

swing analyze clip.MOV --stroke forehand --view side --hand right --open
```

- `--backend mediapipe` (the default) tracks poses on this computer, for free.
  Its model is downloaded on first use to
  `squash/data/models/pose_landmarker_heavy.task` and checked against a known
  hash; `--mediapipe-model` uses another file. `--backend fake` is synthetic,
  for tests.
- `--open` opens the report in the browser at the end.
- `--backend vlmrun` is ViTPose+ L on the VLM Run Gateway, the RFP's model.
  It bills per frame, so `--max-billed-frames` is required. A run whose
  uncached frames exceed it is refused before anything is sent. A missing
  API key is reported before any work starts.
- `--trim 30` (with optional `--start 60`) analyzes part of a clip.
  `--coarse-fps 15` changes the coarse-pass rate; it never exceeds the clip's
  own rate, and frames are never duplicated.
- `--capture-fps 240` declares a retimed slo-mo export, and `--capture-fps 60`
  normal-speed video with Apple metadata. Clips with ambiguous timing are
  refused with what to do. One case can't be detected: a slo-mo export whose
  Apple metadata was stripped looks like ordinary video, so it's accepted
  with a warning and its timing is wrong until you pass `--capture-fps 240`
  or use the original file.
- A span too short for one swing (the whole clip, or what `--start`/`--trim`
  leave) is refused before anything is billed.
- `--min-score 0.5` treats low-scored keypoints as unseen (use it when the
  model returns scores; MediaPipe does).
- `--contacts contacts.json` replaces detected contacts with manual ones
  within 0.3 s (FR-8): `{"contacts": [12.345, {"time": 15.2}, {"frame": 4100}]}`,
  with a top-level `"fps"` for frames. A `labels.json` with marked hits works too, and each of its hits
  finds its own swing however far off the detected contact was.
- The ball is followed into each hit, which times the hit better than the
  wrist when it works, and the racket is looked for in the backswing. Both
  say "can't tell" when they lose it: the hit then falls back to the wrist's
  estimate. `--no-ball` and `--no-racket` turn them off. The racket model
  (D-FINE medium, Apache-2.0, 79 MB) is downloaded on first use and checked
  against a known hash. How well both work is in
  [findings/2026-12-23-ball-and-racket.md](findings/2026-12-23-ball-and-racket.md).
- `--coarse-only` stops after the candidates, before any full-rate window.
- `--no-render` skips the videos and contact sheet; `report.html` is still
  written. A rendering failure is reported and never loses the run.
- `--output-dir` and `--cache-dir` move the run folders and the cache.

Exit codes: 0 done; 1 refused (bad input, or no poses); 2 usage error or not
built yet; 3 stopped by the frame budget; 4 failed (no key, no model, or a
gateway or model error). Once a run folder exists, every exit writes its
`run.json`, including failures, with what was already done and billed.

Each run writes `squash/data/output/<stamp>_<clip>/`:

| File | Holds |
|---|---|
| `run.json` | status, the request (every option), capture setup, timing verdict, renditions, backend, billed frames, checks, effective config, code version and whether the tree was dirty |
| `checks.json` | every input check, with its value and limit |
| `poses.json` | the coarse pass's raw model responses, plus the real time of every posed frame |
| `swings.json` | every candidate with its status (accepted, uncertain, rejected) and reasons; for each swing, start, backswing top, contact (fitted and fastest-frame) and end in real seconds, and its metrics; the session summary (medians, swing-to-swing SD, wrist-path spread, most different swings); detection threshold; player re-locks |
| `report.html` | the readable summary: a player for the whole clip (slow motion, frame by frame, with the skeleton, racket, ball and swing labels drawn on, a button to mark each hit, and skeleton points and racket boxes that can be dragged where the tool got them wrong), technique priorities with side-by-side clips and evidence, session medians, baseline changes (M5, marked as not yet), most different swings, wrist curves, contact frames, verdicts by check and by swing with evidence, every swing, data-quality warnings |
| `evidence/NN_<frame>.jpg` | each swing's backswing-top, contact and finish frames, cropped to the player: the evidence behind its verdicts |
| `player.mp4` | every frame of the clip with nothing drawn on it; the report's player draws the labels over it, so keep the two files together |
| `<clip>_annotated.mp4` | the coarse pass at real speed with the player's skeleton, the hitting-wrist trail, swing markers and a metrics panel |
| `swings/NN.mp4` | each swing's full-rate window, slowed to 30 fps (8x for a 240 fps clip), contact marked, with the ball's path (cyan) and a box round the racket (magenta) where they were seen |
| `swings/NN_label.mp4` | the same frames with nothing drawn on them, for the labelling page |
| `contact_sheet.png` | every swing's contact frame, cropped to the player |
| `overlay_curves.svg` | wrist speed and wrist path around contact, every swing overlaid |

### The metrics (FR-9)

Per swing: swing duration, peak wrist speed, kinetic-chain order and gaps
(hips, shoulders, elbow, wrist), elbow angle, front knee angle and trunk lean
at contact, contact point relative to the hips, a rotation proxy, lunge depth
and stride length. Lengths are in torso lengths, angles are 2D image-plane
degrees, and times are real seconds. Every value carries a confidence from
its keypoints. Below 0.5 it's shown with `*` and left out of the session
figures. The rotation proxy is always low confidence. The front leg is
inferred as the more bent knee at contact. Comparisons are valid only
between runs with the same setup.

Billing: the coarse pass is checked against `--max-billed-frames` before it
starts, and the fine pass is checked again before any window is sent. A run
stopped there keeps its candidates in `swings.json`.

## Technique verdicts (M4)

The rubric ([rubrics/squash_canada_drive_v1.json](rubrics/squash_canada_drive_v1.json))
lists the RFP's 12 checks, each with its standard and what is measured:
a geometry feature from the keypoints, a vision question on a key frame
(backswing top, contact, finish), or both. It holds **no thresholds**. Every
verdict is **Meets**, **Needs work** or **Can't assess**, and carries its
measured value, evidence frame, confidence and rubric rule (AC-11).

A check gives Meets or Needs work only once it is calibrated for the setup
(view, hand, stroke) and agrees with the coach on held-out swings (AC-10).
Until then it is Can't assess, with the reason, and its measured value is
still shown. Low confidence is always Can't assess. So is geometry that
disagrees with vision. So is forearm rotation and grip, which this footage
can't show.

The loop:

```bash
swing analyze fh1.MOV --stroke forehand --view side --hand right
                                                 # add --vision typesafe --max-vision-reads 120
swing label squash/data/output/<run>             # writes label.html into the run folder
# the coach opens label.html, watches each clip, picks a verdict per check,
# ticks good reps, steps to the frame where the ball is hit and marks it,
# and downloads labels.json

# if any hits were marked, measure again at those frames (poses come from the cache)
swing analyze fh1.MOV --stroke forehand --view side --hand right \
    --contacts labels.json                       # calibrate on this new run folder

swing calibrate --view side --hand right --stroke forehand \
    --train squash/data/output/<run1> run1-labels.json \
    --train squash/data/output/<run2> run2-labels.json \
    --heldout squash/data/output/<run3> run3-labels.json

swing analyze fh2.MOV --stroke forehand --view side --hand right ...   # now gives verdicts
```

To mark only the hits, use the report's player instead of the labelling page. Its
**Correct the labels** box also lets you drag skeleton points and racket boxes.
The page shows each hit's old and new frame and angles at once, and redraws the
contact frames; the rest of the report is marked as out of date until you measure again. It downloads one `corrections-….json` and shows the command that measures again
with it (`--contacts`). A moved point holds for its own frame: positions and
angles use it, and speeds and timing stay with the tool's own tracking. The run
folder keeps a copy as `corrections.json`.

Marking the hit matters: the tool's own guess runs 12-45 ms early, which moves
the elbow and contact-point measurements a lot. Marked and guessed hits never
mix. A check learned from marked hits is Can't assess on a swing whose hit
isn't marked, and `swing calibrate` refuses a run that wasn't measured at the
marked frames.

`swing calibrate` fits each geometry check on the training labels. A
`threshold` check learns its cut point and which side is "meets"; a `band`
check learns its range from the good reps. Agreement is then measured on
the held-out labels, which must be different swings. It prints each check's
agreement and whether it is shown. It also says whether AC-10 is met:
at least 40 held-out drives labelled by a coach, with every shown check at
80% agreement or better. Vision checks fit nothing, so all their labelled
swings count toward their agreement.

The report then leads with at most two **priorities**: checks that say
Needs work on at least 2 swings and a quarter of those assessed. Each comes
with an example clip and evidence frame side by side with the best rep.
The labelling page hides the tool's own verdicts, so the coach's labels
stay independent.

Vision: `--vision typesafe` asks TypeSafe System One on the VLM Run Gateway
(the deadlift demo's pattern, untested here), with reads cached and
`--max-vision-reads` checked before the first read. It needs `pip install
"squash-swing[m0]"` for its SDK. `--vision none` (the default) runs
geometry only.

Swing finding has been tested on online clips, not yet on 240 fps footage:
[results and known faults](findings/2026-12-22-online-footage.md). Contact time
was checked on online slow-motion clips and
[runs early](findings/2026-12-22-slow-motion-contact.md), so elbow angle and
contact point need the hit marked on the labelling page.

## Score against labels (AC-1 to AC-3)

Label each test clip's contacts in a small JSON file, in real seconds or frames:

```json
{"clip": "fh1.MOV", "fps": 240,
 "swings": [{"contact": 12.345}, {"contact_frame": 3210}]}
```

Then score one or more runs, each followed by its labels:

```bash
swing score squash/data/output/<run1> fh1.labels.json \
    squash/data/output/<run2> bh1.labels.json --out score.json
```

It reports recall (AC-1, target 90%), precision (AC-2, 90%) and median
contact error (AC-3, 8 ms), plus the signed contact bias and the missed and
false swings per clip. Only accepted swings count as detections.

Renditions and pose responses are cached under `squash/data/cache/`, keyed
on content and on everything that shapes them (including `--capture-fps`),
so a re-run bills nothing (AC-5). A different ffmpeg build encodes slightly
different renditions, which miss the pose cache and are billed again.

## Film

Use the original file. In Photos, choose File → Export → Export Unmodified
Original, or import with Image Capture. AirDrop and Messages exports bake in
the slow-motion ramp, which breaks timing. Film from a tripod at 240 fps, with
the whole body and the full swing in frame. Use side-on where it's safe,
otherwise behind the back glass.

## Run M0

From `squash/`:

```bash
# 1. Is the file's clock real time?
python -m m0.timing_probe ~/clips/fh.MOV

# 2. Pose on one swing window (every frame, billed frames capped)
python -m m0.run_pose_m0 ~/clips/fh.MOV --start 12.4 --duration 1.75 \
    --stroke forehand --hand right --view side --max-billed-frames 500

# 3. Vision reads of the racket on backswing, contact and finish
python -m m0.keyframe_probe ../running/data/output/<run-id> --dry-run   # crops only
python -m m0.keyframe_probe ../running/data/output/<run-id>             # 3 reads
```

`--start` is where the swing window begins, in real seconds (the clip's own
seconds for an original). Scrub to just before the backswing. Add
`--min-score 0.5` if the model returns per-keypoint scores: lost joints then
count as unseen, and the key-frame probe uses the same gate. Answered vision
reads are cached in the run folder, so re-running step 3 doesn't pay again. Each run writes `m0_summary.md`,
`m0_quality.json`, `m0_timing.json` and `m0_keyframes.json` next to the
overlay video in `running/data/output/<run-id>/`. Copy the findings into
[M0_NOTE.md](M0_NOTE.md).

To try the whole path without a key or cost, add `--fake-gateway` to step 2.
It runs a synthetic stick figure through the real pipeline. Nothing it
produces says anything about real footage.

## Without the gateway, or with outside clips

`m0.local_pose` runs MediaPipe Pose Landmarker locally and writes
gateway-shaped poses, so `keypoint_quality` reads them unchanged.
It is a stand-in, not ViTPose. Download its model (Apache-2.0) first, and keep
it out of git:

```bash
pip install mediapipe        # already there with the [m0] extra
curl -LO https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
python -m m0.local_pose clip.mov --model pose_landmarker_heavy.task \
    --start 1.12 --duration 3.97 --out data/clip/poses.json
python -m m0.keypoint_quality data/clip/poses.json \
    --width 2064 --height 1166 --hand right --min-score 0.5
```

Clips from YouTube or other edited sources can show how pose handles a
squash arm. They can't support any timing result, because slow motion is
usually edited in. `keypoint_quality` uses the per-frame times `local_pose`
records, so irregular timing in a screen recording is handled. Keep a
segment inside one camera shot: a cut reads as the fastest motion in the
clip. Only use footage you have permission to use.
Example: [m0/findings/2026-11-03-youtube-screen-recordings.md](m0/findings/2026-11-03-youtube-screen-recordings.md).

## Test

```bash
cd squash && python -m pytest
```

The tests use synthetic keypoints and generated clips, so they need no
network and no key. Set `SWING_MEDIAPIPE_MODEL` to a downloaded model file to
include the MediaPipe backend test. One test drives `running/main.py` end to
end with fake poses and cleans up after itself.
