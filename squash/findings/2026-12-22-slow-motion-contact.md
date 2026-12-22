# Contact timing on online slow-motion footage

Contact timing and the measurements taken at contact were checked on public
slow-motion clips, in place of 240 fps drives filmed by the player.

## Footage

SloMo-44K, an open slow-motion collection, has 25 squash and racquetball clips
from 8 videos. Eight show one hit where the ball can be seen meeting the
strings, so contact can be read to about one frame. They cover 5 players and
aren't all forehand drives. Clip names and contact frames are in
`slow_motion_contacts.json`; the footage isn't in this repo.

- **The true capture rate is unknown.** Every clip was treated as 240 fps, so
  the errors below are exact in frames but approximate in ms. If a clip was
  shot at 120 fps, its errors are twice as large.
- Most clips last under 2 real seconds, less than one swing window. Still
  frames were added at both ends so the full pipeline would run.
- Contact frames were marked by Claude, before any tool output was seen.

## Contact time against the visible hit

| Clip | View | Before | After |
|---|---|---|---|
| s00 | side, arm clear | -44 ms | -45 ms |
| s11 | side, arm clear (racquetball) | +8 ms | -12 ms |
| s18 | side, arm hidden before the hit | -85 ms | -35 ms |
| s19 | side, arm hidden before the hit | -84 ms | -37 ms |
| s04 | from behind, arm hidden until the hit | -117 ms | -103 ms |
| s05 | through glass, arms confused | +113 ms | +102 ms |
| s06 | through glass, clip ends just after the hit | -537 ms | -550 ms |
| s07 | through glass, clip ends just after the hit | -529 ms | -527 ms |

The target is 8 ms. The fix was developed on these same clips, so "after" is
not an independent test.

**Fault fixed.** A wrist hidden behind the body gets a guessed position. When
it reappears, the point jumps, and the jump was taken as contact. Contact is
now searched only among frames where the wrist scores 0.5 or more.

**Not fixed: the rule itself runs early.** On the four clips where the arm is
well tracked at the hit, the wrist is fastest 12 to 45 ms before the ball is
struck. That is expected: the arm slows as the racket head whips through. No
constant correction was added, because four swings by three players at an
unknown frame rate can't set one.

## What that does to the measurements

Same four clips, measured at the tool's contact and at the true one:

| Measurement | Change |
|---|---|
| Front knee angle | 1 to 3 degrees |
| Trunk lean | 0 to 3 degrees |
| Stride length | 0.01 to 0.31 torso lengths |
| Elbow angle | 12 to 81 degrees |
| Contact point, relative to the hips | 0.2 to 1.6 torso lengths |

So knee angle and trunk lean can be used now. Elbow angle and contact point
need the contact frame marked by hand, which the labelling page can do. Stride
moved a lot in one of the four clips, so treat it with care. At the true contact, the
drawn skeleton sits on the player's arm in all four clips.

## Sound as a contact clock

Not adopted. On ordinary-speed online clips, the sharpest sound near a hit came
up to about 75 ms after the ball was visibly struck, and in one case was a
different sound. Re-encoded web video doesn't keep sound and picture in step
well enough to test this. A phone's original file might.

## What online footage can't settle

- **Contact to within 8 ms**, because the capture rate is unknown and the
  sound is missing or out of step.
- **Technique verdicts.** They need about 40 labelled side-on forehand drives.
  These 8 mixed swings are too few.
- **The player's own setup**: camera, court, light and swing.
