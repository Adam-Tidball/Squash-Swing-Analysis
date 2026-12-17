# M2 review

The RFP asks the agent to stop for review after M2, because real footage may
change the design. This is that stop. M2 is built and tested on synthetic
poses, with a sanity check on two YouTube screen recordings. **AC-1 to AC-3
have not been scored on real data**: that needs the test set (3 forehand and
3 backhand 240 fps drive clips, at least 20 swings each, hand-labelled) and
a pose backend that can run on it.

## What M2 does

| RFP | Where | What it does |
|---|---|---|
| FR-4 | `swing/detect.py` | Candidates are hitting-wrist speed peaks from the coarse pass, above both a session-relative and an absolute floor, at least 0.8 s apart. |
| FR-5 | `swing/pipeline.py` | Full-rate windows (1.0 s before, 0.75 s after). Overlapping windows merge into one request while the result stays within 900 frames. The budget is checked before any is sent. |
| FR-6 | `swing/track.py` | The player is locked by box continuity. A poor match counts as unseen rather than switching person. The lock re-acquires after 0.5 s, and each re-lock is recorded. |
| FR-7 | `swing/signal.py` | Low-scored keypoints are dropped. Gaps up to 0.1 s are filled and longer ones stay unseen. Speeds are per real second on an even grid, smoothed over a fixed 12.5 ms of real time. |
| FR-8 | `swing/events.py` | Start, backswing top, contact and end, with a manual contact-override file. |
| FR-10 | `swing/detect.py` | Walking, ball pickups and too-small movements are rejected with reasons. Poorly seen peaks are flagged *uncertain*. |
| AC-1–3 | `swing/score.py`, `swing score` | Recall, precision and median contact error against hand labels, plus the signed bias. |
| AC-5 | tests | A cached re-run writes a byte-identical `swings.json` and bills nothing. |

## Results so far

**Synthetic poses** (`tests/test_m2.py`):

- Three swings in 8 s were all found, and walking and a ball pickup were rejected with the right reasons.
- Contact error was under 4 ms with keypoint jitter of 0.15% of the frame height.

**Contact timing on synthetic swings** (25 noise seeds, jitter 0.15% of frame height):

| Contact rule | Median error | Worst |
|---|---|---|
| Fastest frame (argmax) | 8.3 ms | 25 ms |
| Parabola fit, ±40 ms (**chosen**) | 1.6 ms | 10.5 ms |
| Parabola fit, ±60 ms | 0.7 ms | 2.6 ms |

The argmax alone fails AC-3 even on clean synthetic data, because the peak is
flat over several frames. The fit fixes that on a symmetric synthetic peak. A
real drive's peak is probably asymmetric, so the narrower fit is the starting
point, and `swings.json` records both contacts for AC-3 to compare.
`test_peak_fit_beats_argmax_on_noisy_swings` re-checks this.

**YouTube screen recordings** (MediaPipe, 60 fps, footage slowed by an
unknown factor, so the timings mean nothing). These were run in an earlier
session container; the clips aren't in the repo:

| Clip | Result |
|---|---|
| Forehand, side-on, 1.15–5.05 s | The drive is found, contact 2.617 s, flagged *uncertain* (wrist seen in 50% of frames around the peak; the follow-through occlusion from the M0 check). The finish at 4.95 s is rejected as too small, by a hair: 0.98 against a limit of 1.0 torso lengths. |
| Backhand, from behind, 0–7.0 s | One swing accepted, contact 2.700 s. |

## Decisions the review should make

1. **Thresholds.** Every detection and event threshold in `swing/config.py`
   is a stated starting point, not a calibrated value. The labelled test set
   sets them. The forehand finish missing "too small" by 0.02 shows how close
   these can run.
2. **Contact rule.** Choose the fitted contact, the argmax, or a different fit
   span from the signed AC-3 bias on real labels. If peak wrist speed
   systematically leads contact (G5 in PROPOSAL), apply a measured offset, or
   move to audio.
3. **Uncertain swings.** They are kept and labelled, but don't count toward
   AC-2. Should they reach the report (M3) with a warning, or be dropped?
4. **Coarse rate.** 30 fps (the RFP default) or 15 fps (cheaper; PROPOSAL §6).
   This is now measurable: run both on a labelled clip and compare AC-1.
5. **Shadow swings.** These can't be separated from real swings without the
   ball or audio. That's the main reason to bring audio onset forward
   (PROPOSAL §6).
6. **M0 is still owed.** The gateway pose model, its scores (G1), its cost
   and its limits are all unmeasured. M2's design holds either way, but its
   thresholds will move once ViTPose output is in hand.

## How to run the review

```bash
swing analyze fh1.MOV --stroke forehand --view side --hand right \
    --backend vlmrun --max-billed-frames 30000          # or --backend mediapipe
swing score squash/data/output/<run> fh1.labels.json --out score.json
```

Open `swings.json` beside the clip. Each swing lists its contact (fitted and
fastest-frame), start, end and any flags. Each rejected candidate gives its
rule and the measured value.
