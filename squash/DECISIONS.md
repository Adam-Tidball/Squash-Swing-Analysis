# Decisions

Choices made without asking, because they don't change cost or scope. Newest
first. Anything that changes cost or scope is an open question in
`PROPOSAL.md` instead.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-17 | M4 built before the M0 and M2 reviews | Adam asked for M4. With no coach labels yet, every check is Can't assess until calibrated; the machinery is built and tested on synthetic labels. |
| 2026-12-17 | The rubric file holds standards and what to measure, never numbers; loading refuses a threshold in it | RFP: the agent must not invent thresholds; the source's standards are qualitative. |
| 2026-12-17 | Threshold rules learn their direction from the labels, per setup (view, hand, stroke) | Which way is "good" depends on the camera: apparent shoulder width means "sideways" in opposite directions from the side and from behind. |
| 2026-12-17 | Band rules (spacing, contact height, stride) take their range from the good reps, or the Meets swings when fewer than 5 reps are marked good | RFP: spacing is judged "against the player's good reps". |
| 2026-12-17 | Held-out labels are given explicitly (`--heldout`), never split off automatically; overlap with training is refused | AC-10 says held-out; an explicit set is reproducible and can't leak into fitting. |
| 2026-12-17 | A check is shown only with >= 10 held-out swings at >= 80% agreement; fitting needs >= 5 training swings of each verdict | AC-10's 80%, plus floors so a lucky 2-of-2 isn't "reliable". Starting points. |
| 2026-12-17 | AC-10 "pass" requires >= 40 held-out drives, all labelled by a coach | The RFP's test set and its "qualified coach". Player labels calibrate but don't pass AC-10. |
| 2026-12-17 | Geometry and vision disagreeing gives Can't assess, with both shown | A verdict that half the evidence contradicts would be a guess. |
| 2026-12-17 | A vision answer needs probability >= 0.6, and every question has a cannot-tell label | RFP: low confidence becomes Can't assess, never a guess. Starting point. |
| 2026-12-17 | Rubric file is JSON, not YAML | No YAML dependency; same content. |
| 2026-12-17 | The labelling page is a static HTML file that downloads labels.json, and hides the tool's verdicts | Works offline with no server; blind labels keep AC-10 honest. |
| 2026-12-17 | Features and raw vision answers are stored in swings.json | Calibration then runs from saved runs, without re-posing or re-billing. |
| 2026-12-17 | If vision would exceed --max-vision-reads, no read is sent and the run continues geometry-only, with the reason recorded | Same rule as the pose budget, without losing the run. |
| 2026-12-17 | M3 built before the M0 and M2 reviews | Adam asked for M3. Metrics and the report are measurement only; no technique verdicts until M4's calibrated rubric. |
| 2026-12-17 | Videos and the contact sheet are drawn with Pillow through ffmpeg pipes, not upstream's OpenCV drawing code; Pillow joins the core dependencies | One OpenCV build per environment (2026-11-05) and a core package without OpenCV. Upstream's look (skeleton, wrist trail, metrics panel) is kept. |
| 2026-12-17 | Video frames are matched to poses by real time, never by position | A pose response can skip frames; positional matching would shift every later skeleton. |
| 2026-12-17 | Front leg = the more bent knee at contact, flagged as inferred | The RFP doesn't say which leg is in front, and stance varies. A lunge's front knee is the bent one; a fixed convention would be wrong for half of open-stance shots. |
| 2026-12-17 | Kinetic chain ranks a segment only if its peak speed is above zero and at least 3x its median speed over the window; the order is judged only on ranked segments | A still segment's "peak" is jitter (a still synthetic hip peaked at ~2x its median). Ranking it reported noise as order. |
| 2026-12-17 | Metric confidence = the minimum score of the keypoints used (1/0 seen/unseen without scores); below 0.5 the value is shown with * and left out of session figures | The RFP's rule for low-confidence values. 0.5 matches the keypoint gate used on MediaPipe; to recheck on ViTPose. |
| 2026-12-17 | "Most different" names at most min(3, swings/4) swings, and only those with a mean robust z-score of at least 1 | With four swings, naming three as most different said nothing. |
| 2026-12-17 | Charts are inline SVG in report.html, plus overlay_curves.svg (the RFP lists a PNG) | One self-contained page with no plotting dependency; SVG stays sharp and themable. |
| 2026-12-17 | Rendering failures are reported and the run still completes with its report | A video encode problem must not lose measured swings or billed poses. |
| 2026-11-06 | M2 started before the M0 review, and M2 stops for review as the RFP asks (M2_REVIEW.md) | Adam asked for M2. Every detection and event threshold is a config starting point with its reason, to be calibrated by AC-1 to AC-3 on labelled clips. |
| 2026-11-06 | Contact = vertex of a parabola fitted to wrist speed within ±40 ms of the fastest frame; the fastest frame is recorded too | Argmax alone missed by a median 8.3 ms on synthetic swings, failing AC-3 on clean data. ±40 ms gave 1.6 ms, and is narrower than ±60 ms in case real peaks are asymmetric. |
| 2026-11-06 | Speed smoothing spans a fixed 12.5 ms of real time (3 frames at 240 fps); sparser tracks are not smoothed | The 3-sample filter at the 15 fps coarse rate averaged 0.2 s and flattened a drive's peak to about a third. |
| 2026-11-06 | Candidate threshold = max(3 torso/s, 0.5 × the 90th-percentile speed peak), with peaks merged within 0.8 s | It's relative, because absolute wrist speeds depend on the player and the view; the floor covers clips with few swings. Starting points for AC-1/AC-2. |
| 2026-11-06 | Rejected candidates stay in swings.json with the rule and the measured value; poorly seen peaks are "uncertain", not rejected | FR-10 says "reject or flag". Keeping them makes detection reviewable against labels. |
| 2026-11-06 | Player lock: a poor box match counts as unseen; re-lock on the largest person after 0.5 s, recorded | Swapping onto another person mid-swing would corrupt every metric; a gap is honest. |
| 2026-11-06 | Swing start goes back past the backswing turnaround to where the backswing's movement begins | The first speed dip walking back from contact is the top of the backswing, not the start of the swing. |
| 2026-11-06 | Fine windows merge while the union stays within 900 frames | Overlapping swings are posed and billed once. |
| 2026-11-06 | swings.json holds no timestamps or run ids | AC-5: a cached re-run must reproduce it byte for byte. |
| 2026-11-05 | Subsampling uses ffmpeg `select` (first source frame at or after each slot) with `-fps_mode vfr`, not the `fps` filter | The `fps` filter put source frame 8k+3 in slot k (12.5 ms early at 30 fps, more than the 8 ms contact target) and duplicated frames above the source rate. `select` keeps real frames with their own timestamps and never duplicates. Verified with frame-ID clips in the tests. |
| 2026-11-05 | Seeks snap to the first source frame at or after the requested time (tolerance 1e-5 s) | An input seek labels that frame zero; labelling it with the requested time was off by up to one frame. The tolerance absorbs ffprobe's 6-decimal rounding, which otherwise skipped a frame at chunk seams. |
| 2026-11-05 | Coarse chunks are cut on the output frame grid | Cutting in seconds left sub-frame tail chunks that encoded empty files and crashed. |
| 2026-11-05 | The rendition cache key includes the media-time span, rate and real-time scale | Keyed on real-time values alone, a different `--capture-fps` reused renditions with the wrong frames and times (review H1). |
| 2026-11-05 | The budget is checked for the whole run before the first request, then per request; frames count as billed once sent | A run that can't finish now spends nothing. Counting a sent-but-failed request as billed is the conservative reading of an unknown bill. |
| 2026-11-05 | Exit codes 0 done, 1 refused, 2 usage / not built, 3 budget, 4 failed; key and model are checked before a run folder exists, and every later exit writes `run.json` | Crashes used to share code 1 with refusals and leave empty folders with no record of what was billed (review H2). |
| 2026-11-05 | `run.json` records the request (every option and argv), the effective config, and the commit plus a dirty flag | The config snapshot alone reported module defaults, not what a run used (review M8). |
| 2026-11-05 | M0's `running` driver runs in its own process, with `EVERY_FRAME` off, `VIDEO_FPS` at the window rate and `VIDEO_MAX_FRAMES` at the budget-checked count; it refuses if running's own frame count differs | Upstream's `EVERY_FRAME` overrode the frame count with a different file's count (M7). A subprocess keeps upstream's top-level `config`/`main`/`src` imports and patches out of the caller. |
| 2026-11-05 | Quality and key-frame tools work on real time per frame, resampled to an even grid before smoothing, and share one contact rule | Frame-index arithmetic turned a gap in the response into a peak 34× the true speed (M5), and the key-frame probe used an ungated rule of its own (M6). |
| 2026-11-05 | One OpenCV build (opencv-contrib-python, via mediapipe); the core package needs none; the wheel ships only `swing` | Three `cv2` providers in one environment break imports. A top-level `m0` package would clash; the M0 tools run from the checkout. |
| 2026-11-05 | `SWING_DATA_DIR` overrides where data, cache and runs go | A non-editable install has no project folder to write beside. |
| 2026-11-05 | The MediaPipe cache key includes the model file's SHA-256 | Model variants are often saved under the same file name. |
| 2026-11-04 | M1 started before the M0 review | Adam asked for it. The RFP's gate exists because real footage may change the design, so the points M0 could overturn sit behind interfaces (pose backend, timing, coarse rate). |
| 2026-11-04 | `--max-billed-frames` is required for the gateway backend, with no default | A default would be an invented cost limit. Requiring it means no run can bill without a stated ceiling. |
| 2026-11-04 | Coarse requests are chunked at 900 frames | It's the gateway's own default cap, and larger limits are unverified. M0 measures the real limit. |
| 2026-11-04 | Source cache identity = size + SHA-256 of the first and last 4 MB; renditions hashed in full | This survives renames and touches, and changes with any re-export or trim. Hashing a 2 GB original on every run is slow. |
| 2026-11-04 | Upstream `video.py` not copied; `swing.ingest` does renditions itself | M1 needs frame-exact seeking, resampling in real time, and a real-time map of every frame, which upstream's converter doesn't do. A copy would be dead code. |
| 2026-11-04 | The clipped-body check uses the largest person until the one-player lock (FR-6) lands in M2 | A cropped player is usually the largest person in frame. M2 replaces this with the locked player. |
| 2026-11-04 | `--capture-fps` equal to the file's rate declares normal-speed video | Ordinary iPhone video carries Apple metadata and was otherwise always "unknown". |
| 2026-11-03 | `--min-score` gate (0.5 in the YouTube check) applies to peak finding, visibility and gaps, not to jitter | It's a diagnostic setting, not a v1 threshold. Lost joints carry coordinates snapped onto other body parts, and on two clips they produced every false peak. |
| 2026-11-03 | Timing reads decoded frame timestamps, not packets | A screen recording had 582 packets for 464 frames. |
| 2026-11-03 | MediaPipe Pose Landmarker (heavy) as the local stand-in backend for M0 only | It's on PyPI, its model is on a host this environment can reach, and it returns per-keypoint visibility. The model card lists Apache-2.0; confirm before any adoption past M0. |
| 2026-11-03 | Each M0 key-frame question includes a "cannot tell" or "not visible" label | The RFP's rule: low confidence becomes Can't assess, never a guess. A question without an abstain option forces a guess. |
| 2026-11-03 | Key frames come from poses: contact = peak hitting-wrist speed; backswing and finish = highest wrist within 0.6 s either side | These are the RFP's contact proxy, plus the simplest definitions that keypoints support. 0.6 s is a starting value, to be checked by eye on the M0 crops. |
| 2026-11-03 | Vision crops pad the player box by 60% on every side (deadlift uses 15%) | The racket extends well past the body box. Deadlift only needed the back. |
| 2026-11-03 | Swing windows are cut by re-encoding, not by stream copy | A stream copy starts on a keyframe, which silently widens the window and the bill. |
| 2026-11-03 | M0 sets `video_max_frames` to the window's exact frame count and refuses runs over `--max-billed-frames` (default 500) | The RFP's frame-limit and cost-control rows. A 1.75 s window at 240 fps is 420 frames. **Corrected 2026-11-05:** as first written this had no effect, because upstream's `EVERY_FRAME` replaced it with its own count (review M7). |
| 2026-11-03 | M0 drives `running/main.py` with settings overrides (gait analysis, gait panel and foot markers off) rather than editing it | The RFP's M0 asks for the existing pipeline. This leaves upstream untouched. |
| 2026-11-03 | Upstream history imported as the base; `upstream` remote points at jeremyipark/vision-demos; no upstream file modified; `NOTICE` added | The repo was created standalone, not as a GitHub fork. This keeps attribution and clean merges. |
| 2026-11-03 | Wrist-swap rule: crossed pairing < 0.5 × straight pairing, and wrists ≥ 0.25 torso lengths apart | An M0 diagnostic only, not a v1 threshold. The separation floor stops two hands on the grip counting as a swap. |
| 2026-11-03 | Timing verdict boundary at 100 fps | This sits between ordinary iPhone video (≤ 60 fps) and slo-mo (120/240 fps). |
