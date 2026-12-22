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

| Clips | Version | Found | Correct detections |
|---|---|---|---|
| **Third set: 9 clips, marked after the rules were fixed** | original | 22/35 (63%) | 22/30 (73%) |
| | first rework | 31/35 (89%) | 31/36 (86%) |
| | now | **31/35 (89%)** | **31/33 (94%)** |
| Second set: 9 clips, since used for tuning | original | 8/15 (53%) | 8/18 (44%) |
| | first rework | 13/15 (87%) | 13/25 (52%) |
| | now | 12/15 (80%) | 12/14 (86%) |
| First set: 14 clips, used for tuning | original | 41/60 (68%) | 41/61 (67%) |
| | first rework | 48/60 (80%) | 48/60 (80%) |
| | now | 46/60 (77%) | 46/57 (81%) |

The target is 90% for both. The third set is the honest number. It is small,
and easier than the second: the first rework already did well on it. Four
clips with no swing gave 3 false swings originally, 4 after the first rework
and 2 now.

Fourteen clips were picked for the third set. Five were dropped on what the
footage shows, before scoring: one of a child, two of what look like shadow
swings, one staged and heavily cut, and one of a feeding drill with several
people.

Not in the table: three rapid volley or tap drills (27 swings under a second
apart; 10 found) and one clip of soft taps (1 of 6 found by the first rework).
Detection merges peaks within 0.8 s.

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

5. **Small and up-and-down movements counted as swings.** The speed floor is
   2.8 torso lengths/s, up from 2.0, and the wrist must move 0.4 torso lengths
   sideways in the picture. Bouncing the ball on the racket mostly fails that.
6. **Silent movements counted as swings.** See below.

## Sound helps less than expected

A hit is loud, but so are walls, bounces and shoes. On its own, the sharpest
sound near a detection separated real from false swings only weakly (AUC about
0.7, where 0.5 is chance). So sound is only used to reject a movement when
nothing sharp is heard within 0.15 s. That removed 4 false swings from the
second set and lost no real ones. On the third set it changed nothing, and the
two movement rules made the whole difference.

Steady hiss scores about as high as the limit, so the rule switches itself off
in noisy recordings. It is skipped for clips with no sound, muted sound, or a
slow-motion clip that isn't played in real time.

## Still wrong

- **Some feeds, walks and practice movements** still count as swings.
- **Hits less than a second apart** are poorly detected.
- **Moving cameras and cuts** break tracking. The tripod advice matters.
