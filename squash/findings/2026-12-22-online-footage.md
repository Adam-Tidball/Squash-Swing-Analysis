# Swing detection on online footage

Swing finding was tested on public squash and racquetball clips, because no
240 fps footage of the player exists yet. The clips are 10 s excerpts from the
Kinetics-700 research set. They aren't in this repo; `online_labels.json` lists
their ids and the hand-marked contact times.

**What this can test:** whether real swings are found, on real bodies, blur and
backgrounds. **What it can't:** contact timing (25-50 fps, marks good to about
0.1 s), technique verdicts, or 240 fps handling. The marks were made by
Claude from frame strips and the clips' sound, not by a coach or player.

Pose: MediaPipe heavy, local. Every clip was run as right-handed.

## Results

Coarse detection, accepted swings only, matched within 0.3 s:

| Clips | | Found | Correct detections |
|---|---|---|---|
| First 14 (used for tuning) | before | 41/60 (68%) | 41/61 (67%) |
| | after | 48/60 (80%) | 48/60 (80%) |
| Fresh 9 with swings, marked before scoring | before | 8/15 (53%) | 8/18 (44%) |
| | after | 13/15 (87%) | 13/25 (52%) |

The target is 90% for both. The fresh set is the honest number, and it is
small. Four fresh clips with no swing gave 3 false swings before and 4 after.

The first 14 began as 7 for tuning and 7 held back. The held-back 7 scored
badly, so they were used for tuning too, and the fresh set was added.

Not in the table: three rapid volley or tap drills (27 swings under a second
apart) and one clip of soft taps. Detection merges peaks within 0.8 s and does
poorly on both (12/27 and 1/6 found). Drives in a solo drill are slower.

## Faults found and fixed

1. **Tracking jumps looked like the fastest swings.** Speed is now net movement
   relative to the hips over 0.3 s, so a wrist that jumps away and back scores
   almost nothing.
2. **The arm's return counted as a second swing.** It is now rejected when it
   is under 0.45x the speed of the swing just before it.
3. **Real swings were rejected as walking or ball pickups.** The hip limit was
   too tight for shots hit on the run, and guessed ankles or a one-frame
   error could trigger the pickup rule.
4. **One very fast peak hid slower swings.** The threshold now follows the
   session's median peak instead of its 90th percentile.

## Still wrong

- **False swings when little is happening.** Bouncing the ball, walking and
  picking the ball up are still accepted, because the threshold is relative to
  the clip. A practice clip that is mostly drives is less exposed.
- **Moving cameras and cuts** break tracking. The tripod advice matters.
- Ball-impact sound would separate a hit from an arm movement, and is the most
  promising next step. In many of these clips the hits are clearly audible.
