"""MediaPipe Pose Landmarker, locally, in the gateway's response shape.

A stand-in, not the RFP's model: no key, no cost, runs on a laptop CPU. On
the two M0 test clips it returned useful per-keypoint visibility (see
``m0/findings``). Whether it can replace ViTPose is open question 2.

BlazePose's 33 landmarks map onto COCO-17; ``visibility`` becomes
``kpts_scores``. Landmarks outside the frame become ``(0, 0)``, the gateway's
"not visible" sentinel.
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .. import config as cfg
from ..ingest import Rendition
from ..upstream.skeleton import KPT_NAMES
from .base import file_digest

# BlazePose landmark index for each COCO-17 joint, in KPT_NAMES order.
BLAZE_FOR_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def landmarks_to_item(frame_id: int, track: int, lms) -> dict:
    """One BlazePose result as a gateway person record."""
    pts = [lms[b] for b in BLAZE_FOR_COCO]
    xs = np.clip([p.x for p in lms], 0, 1)
    ys = np.clip([p.y for p in lms], 0, 1)
    x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
    return {
        "frame_id": frame_id, "track_id": track,
        "bbox_xywh": [round(x0, 4), round(y0, 4), round(x1 - x0, 4), round(y1 - y0, 4)],
        "kpts_xy": [[round(p.x, 4), round(p.y, 4)] if 0 <= p.x <= 1 and 0 <= p.y <= 1
                    else [0, 0] for p in pts],
        "kpts_scores": [round(float(p.visibility), 4) for p in pts],
    }


def download_model(path: Path) -> None:
    """Fetch the default model once, and keep it only if its hash is right."""
    import httpx            # brings its own certificates, unlike urllib on a Mac

    print("downloading the pose model (31 MB, first run only) …", flush=True)
    try:
        r = httpx.get(cfg.MEDIAPIPE_MODEL_URL, timeout=300, follow_redirects=True)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"could not download the pose model ({type(exc).__name__}). Check the internet "
            f"connection, or save {cfg.MEDIAPIPE_MODEL_URL} as {path}") from exc
    if hashlib.sha256(r.content).hexdigest() != cfg.MEDIAPIPE_MODEL_SHA256:
        raise RuntimeError("the downloaded pose model is damaged or has changed; try again")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(r.content)
    tmp.replace(path)


class QuietStderr:
    """Hold back MediaPipe's native log lines, which bury the real output.

    C++ code writes them straight to file descriptor 2. If the work fails they
    are printed after all, since they may say why. Windows are tracked in
    parallel, so the descriptor is shared: the first one in moves it, and the
    last one out puts it back.
    """

    def __init__(self):
        self.lock, self.users, self.failed = threading.Lock(), 0, False

    def __enter__(self):
        with self.lock:
            if self.users == 0:
                sys.stderr.flush()
                self.failed = False
                self.held = tempfile.TemporaryFile()
                self.saved = os.dup(2)
                os.dup2(self.held.fileno(), 2)
            self.users += 1

    def __exit__(self, kind, exc, tb):
        with self.lock:
            self.users -= 1
            self.failed |= kind is not None
            if self.users:
                return
            sys.stderr.flush()
            os.dup2(self.saved, 2)
            os.close(self.saved)
            if self.failed:
                self.held.seek(0)
                sys.stderr.write(self.held.read().decode("utf-8", "replace"))
            self.held.close()


class Progress:
    """One line that updates in a terminal; silent when output goes to a file."""

    def __init__(self, total: int, every: float = 1.0):
        self.total, self.every, self.done = total, every, 0
        self.t0 = self.last = time.monotonic()
        self.lock, self.on = threading.Lock(), sys.stdout.isatty()

    def step(self) -> None:
        with self.lock:
            self.done += 1
            now = time.monotonic()
            if not self.on or (now - self.last < self.every and self.done < self.total):
                return
            self.last = now
            left = (now - self.t0) / self.done * max(0, self.total - self.done)
            print(f"\r  tracking: {self.done} of {self.total} frames, "
                  f"about {left / 60:.1f} min left   ",
                  end="\n" if self.done >= self.total else "", flush=True)


QUIET = QuietStderr()


class MediaPipePose:
    name = "mediapipe"
    billable = False

    def __init__(self, model: Path = cfg.MEDIAPIPE_MODEL, *, num_poses: int = 2):
        self.model = Path(model)
        self.num_poses = num_poses    # 2, so a second person is seen and can be warned about
        # Content, not file name: lite/full/heavy downloads are often saved
        # under the same name, and a swapped model must not reuse old poses.
        # Each landmarker keeps about two cores busy.
        self.workers = max(1, min(cfg.MAX_POSE_WORKERS, (os.cpu_count() or 2) // 2))
        self.progress = Progress(0)
        self._digest = None
        self._read_digest()

    def _read_digest(self) -> None:
        if self.model.is_file():
            self._digest = file_digest(self.model)[:16]

    def expect(self, n_frames: int) -> None:
        """How many frames are coming, for the progress line."""
        self.progress = Progress(n_frames)

    def describe(self) -> dict:
        try:
            import mediapipe
            version = mediapipe.__version__
        except ImportError:
            version = None
        return {"backend": self.name, "model": self.model.name, "model_sha256": self._digest,
                "mediapipe": version, "num_poses": self.num_poses}

    def check_ready(self) -> None:
        try:
            import mediapipe  # noqa: F401  (fails here, not mid-run, if missing)
        except ImportError as exc:
            raise RuntimeError('MediaPipe is not installed: run pip install -e "squash[local]" '
                               "from the repo folder") from exc
        if not self.model.is_file():
            if self.model != cfg.MEDIAPIPE_MODEL:
                raise FileNotFoundError(f"MediaPipe model not found at {self.model}")
            download_model(self.model)
            self._read_digest()

    def estimate(self, rendition: Rendition) -> tuple[dict, dict | None]:
        self.check_ready()
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model)),
            running_mode=vision.RunningMode.VIDEO, num_poses=self.num_poses)
        cap = cv2.VideoCapture(str(rendition.path))
        frames, items = [], []
        try:
            with QUIET, vision.PoseLandmarker.create_from_options(options) as landmarker:
                i, last_ms = 0, -1
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    # The rendition's own real time per frame; the tracker only
                    # needs it increasing, and real time is what it models.
                    t = (rendition.real_times[i] if i < rendition.n_frames
                         else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
                    ms = max(int(round(t * 1000)), last_ms + 1)
                    last_ms = ms
                    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                     data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    result = landmarker.detect_for_video(image, ms)
                    frames.append({"frame_id": i})
                    items += [landmarks_to_item(i, t, lms)
                              for t, lms in enumerate(result.pose_landmarks)]
                    i += 1
                    self.progress.step()
        finally:
            cap.release()
        payload = {"content": {"object": "vid.pose.kpts", "kpts_labels": KPT_NAMES,
                               "frames": frames, "items": items}}
        return payload, {"frames_posed": len(frames), "billed": 0}
