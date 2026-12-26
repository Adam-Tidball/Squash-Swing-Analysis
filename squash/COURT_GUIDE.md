# Court guide

How to film a session, run it, and read the report. Allow 15 minutes at home
for the setup **before** you go to the court.

## 1. Set up your computer (once)

You need Windows, or a Mac with Apple silicon (M1 or later).

**Mac**, in Terminal, with [Homebrew](https://brew.sh) installed:

```bash
brew install git ffmpeg python@3.12
git clone https://github.com/Adam-Tidball/Squash-Swing-Analysis.git
cd Squash-Swing-Analysis
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e "squash[local]"
```

**Windows**, in PowerShell:

```powershell
winget install Git.Git
winget install Gyan.FFmpeg
winget install Python.Python.3.12
# close PowerShell and open it again, then:
git clone https://github.com/Adam-Tidball/Squash-Swing-Analysis.git
cd Squash-Swing-Analysis
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e "squash[local]"
```

On Windows, type `.venv\Scripts\swing` wherever this guide says `swing`. On a
Mac, run `source .venv/bin/activate` from the repo folder in each new window.

**Check it before you go.** Film any 5 seconds of slo-mo at home, copy it over
as in step 3, and run `swing probe IMG_1234.MOV`. It should say
`"verdict": "native"` and a `measured_fps` close to 240.

## 2. Film

On the iPhone, set **Settings > Camera > Record Slo-mo > 1080p at 240 fps**.
Then, on court, use the **Slo-mo** mode.

- **Fix the phone in place**, on a tripod or propped up, at about waist height.
  Never handheld.
- **Film side-on**, landscape, facing your chest as you hit. Only do this where
  neither you nor the ball can reach the phone. If that isn't possible, film
  through the back glass and use `--view back`.
- **Keep your whole body in frame**, from feet to the top of the racket, with
  some space around you. Be the only person in the picture.
- **Leave extra space in front of you**, on the side the ball comes from. The
  tool times the hit by following the ball in, so it has to see it arrive.
- **Hit forehand drives only**, 8 to 10 in a clip. Leave **2 seconds or more
  between hits**: swings less than a second apart get missed.
- **Keep clips to about 30 seconds.** Film several short ones, not one long one.
- Use a court with bright lights, and a shirt that stands out from the wall.

Play the first clip back before filming the rest, to check that your feet and
racket stay in frame.

## 3. Copy the original file over

Slow-motion clips are easily changed on the way. AirDrop, Messages and cloud
links can bake in the slow motion, which breaks the timing.

- **Mac:** connect the phone by cable, open **Image Capture**, and import. Or
  in Photos, use **File > Export > Export Unmodified Original**.
- **Windows:** on the phone, set Photos to **Keep Originals** under **Transfer
  to Mac or PC** (in the Photos settings). Then connect by cable and copy the
  file from the phone's DCIM folder.

Don't trim or edit the clip first.

## 4. Run it

```bash
swing analyze IMG_1234.MOV --stroke forehand --view side --hand right --open
```

Instead of typing the file name, you can drag the clip into the window. Use `--hand left` if you're left-handed. The first run downloads the pose
model (31 MB) and the racket model (79 MB). The report opens in your browser at the end. It is free, and
nothing is uploaded. Tracking is slow. A 10-second
clip took 6 minutes on a small 4-core server, so allow 10 to 15 minutes for 30
seconds with 10 hits. A recent laptop should be quicker. It shows the time left. Following the ball then
adds up to 20 seconds a hit; `--no-ball` skips it.

If it takes too long, `--trim 10` analyzes only the first 10 seconds.
Running the same clip again reuses the tracking and is quick.

## 5. What the report can tell you

| | |
|---|---|
| **Use it for** | Stepping through the whole video, slowed down or frame by frame, with your skeleton drawn on. Front knee angle and trunk lean. How repeatable your swings are, and which ones differ. |
| **Treat with care** | The racket note: it looks for a low racket in the backswing, and is sometimes wrong. The blue ball path and pink racket box on each swing clip show what it saw. Whether it found every swing. On 9 online clips it found 31 of 35, and 31 of its 33 detections were real. Stride length can be off too. |
| **Don't rely on yet** | Elbow angle and contact point, until you mark the hits (below). Hits timed by the ball are closer than the rest, but often it can't follow the ball and says so. |
| **Can't do yet** | Say whether your technique is good or needs work. Every check says "Can't assess" until it has learned from about 40 labelled drives. It doesn't compare sessions either. |

This has been tested on online clips, including two converted to look like
iPhone 240 fps files, but not on a real one. Your first clip is that test.

**Set this up before 23 December's update?** Run the `pip install` line from
step 1 again. The racket finder needs one more package.

## 6. Mark the hits and label (after the session)

**Only the hits:** use the player at the top of the report. Step to the frame
where the ball meets the strings and press **This is the hit**. If the skeleton
is off on that frame, tick **Correct the labels** and drag the points into place.
The table under the video shows what moved. To update the rest of the report,
press **Download corrections** and run the command it shows.

**The hits and your verdicts on technique:** use the labelling page.

```bash
swing label squash/data/output/<run folder> --open
```

Step each swing to the frame where the ball meets the strings, press **This is
the hit**, choose a verdict for each check you can judge, and download
`labels.json`. Then run step 4 again with `--contacts labels.json` added. The
elbow and contact-point numbers now use the frames you marked.

## If something goes wrong

| What you see | What to do |
|---|---|
| `timing is 'unknown'`, or a frame rate near 30 | The slow motion was baked in. Copy the original again (step 3). |
| `ffmpeg is not installed` | Install it (step 1), then open a new window. |
| `clipped_body` warning | You touched the edge of the picture. Move the phone back. |
| `multiple_people` warning | Someone else was in the picture. Film again without them. |
| Swings missing | Leave more time between hits, and check that the hitting arm is visible. |
| Anything else | Keep the clip and copy the last lines on the screen. |
