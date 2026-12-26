# Following the ball and finding the racket, on online footage

First version. Two things were added: the ball's path into each hit, which
gives the contact time, and a look for the racket in the backswing. Both say
"can't tell" when they aren't sure. Everything here is online footage; no
original 240 fps phone clip has been tested.

## Ball: when was the hit?

The ball moves smoothly until it meets the strings, so contact is taken where
its smooth incoming path ends. If the ball is lost, two paths disagree, or the
path doesn't come in to the player and end near the hand, there is no answer
and the wrist's estimate is kept.

Hits were marked by eye by Claude, from frame strips, before the method first
ran on them. Clips and frames are in `ball_contacts.json`.

| Hits | Method at the time | Timed within 20 ms | Wrong (over 45 ms) | Can't tell |
|---|---|---|---|---|
| 16 new (1 squash, 15 tennis) | first version | 6 | 3 | 7 |
| 8 new (tennis) | second version | 0 | 2 | 6 |
| all 24 above and the 8 squash hits of 2026-12-22 | **final version, adjusted on these** | 12 | 0 | 20 |
| **10 new (tennis)** | **final version, unchanged** | **2** | **0** | **8** |

Only the last row is an independent test of the shipped method. Its two answers
were 10 and 11 ms early; the wrist was 64 ms early and 179 ms late on the same
hits.

What this does and doesn't show:

- **It is cautious.** It stays silent on most hits, and two correct answers are
  too few to say how often an answer is wrong.
- **It tends to be about 10 ms early**, so the 8 ms target is not met.
- **The fresh hits are nearly all tennis**, because no more slow-motion squash
  could be found. A squash ball is smaller and darker. On the 8 squash hits,
  which it was adjusted on, it timed 5, from 19 ms early to 7 ms late.
- **The ms figures are approximate.** Capture rates come from the collection's
  estimated playback speeds. Clips below about 100 fps were run as if at 101.
- **One mark was corrected after the method had answered.** Clip 26's second
  hit moved from frame 482 to 486, on a second look at the same frame strip:
  the ball is still coming in at 485. It counts as right in the first row.
- It needs at least 90 fps. Ordinary 30 fps video always gives "can't tell".
  60 fps was tried on 2026-12-26 (below) and is wrong too often.

### At 60 fps

The same 42 marked hits were cut down to 60 fps, with neighbouring frames
blended to imitate a slower shutter, and followed with the 90 fps limit off.

| | Answered | Within 17 ms (one frame) | 88 to 182 ms wrong |
|---|---|---|---|
| Ball's path | 9 of 42 | 5 | 4 |

The limit stays: nearly half its answers were badly wrong, and nothing told
those apart from the good ones. The wrist's estimate on the same hits was a
median 26 ms early, but from 489 ms early to 327 ms late, so no fixed
correction would help either. At 60 fps the hit has to be marked by eye, and the
report calls the tool's frame a guess.

The first clip marked by the player (5 forehand drives, one online clip, 60 fps)
is steadier. The marks fall 76, 70, 71, 62 and 76 ms after the wrist's estimate,
and predicting each from the other four misses by 0 to 11 ms. So a correction
learned from one player's own marks may work where one for everybody doesn't.
That is one clip of one player, the marks are good to a frame (17 ms) at best,
and at least one looks a frame or two late, so nothing is built on it yet.

## Racket: is it up in the backswing?

A general object detector (D-FINE medium, Apache-2.0) looks for a racket near
the hitting hand at the highest-wrist moment and 0.08 and 0.16 s before it.
Above the shoulder in any of them is "up". Found but never above, with the
wrist low too, is "low". Anything else is "can't tell".

Run on 46 backswings from ordinary online squash clips, marked by eye:

| | Called low | Called up or can't tell |
|---|---|---|
| Racket really low (9) | 7 | 2 |
| Racket really high (37) | 2 | 35 |

It said "can't tell" on 5 of the 46. The rule was chosen on these same
backswings, so this is not an independent test. The report shows it as
something to look at, never as a verdict.

## Cost

About 5 to 18 s a swing for the ball and 0.25 s a look for the racket, on a
4-core server. Answers are cached, so a second run is quick.

## Next

Mark about 20 hits on an original 240 fps phone clip and compare. That tests
the real ball, the real frame rate and the real camera position at once.
