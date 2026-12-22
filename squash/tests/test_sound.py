"""Sound checks on synthetic audio: a click is a hit, silence rules a swing out."""

import subprocess
import wave

import numpy as np
import pytest

from swing import config as cfg
from swing import detect, sound


def track_with_click(at, seconds=4.0, noise=1e-5):
    n = int(seconds * sound.RATE)
    samples = np.random.default_rng(0).normal(0, noise, n)
    i = int(at * sound.RATE)
    burst = np.random.default_rng(1).normal(0, 0.5, 160) * np.exp(-np.arange(160) / 40)
    samples[i:i + 160] += burst
    return samples.astype(np.float32)


def write_wav(path, samples):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sound.RATE)
        f.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


def candidate(t):
    return detect.Candidate(time=t, peak_speed=5.0, status=detect.ACCEPTED,
                            reasons=[], features={})


def test_a_click_is_found_at_its_time():
    times, rise = sound.onset_strength(track_with_click(1.5))
    assert times[rise.argmax()] == pytest.approx(1.5, abs=0.02)


def test_silent_swing_is_rejected_and_heard_one_kept():
    heard, silent = candidate(1.55), candidate(3.0)
    detect.reject_silent([heard, silent], sound.onset_strength(track_with_click(1.5)))
    assert heard.status == detect.ACCEPTED
    assert silent.status == detect.REJECTED and "silent" in silent.reasons[0]


def test_steady_hiss_hides_silence_rather_than_rejecting_swings():
    """In a noisy recording the rule stops working, on the safe side."""
    swing = candidate(3.0)
    detect.reject_silent([swing], sound.onset_strength(track_with_click(1.5, noise=1e-2)))
    assert swing.status == detect.ACCEPTED


def test_no_audio_or_muted_audio_is_not_used(tmp_path):
    muted = tmp_path / "muted.wav"
    write_wav(muted, np.zeros(2 * sound.RATE))
    assert sound.load(muted) is None
    video = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "color=size=64x64:rate=30:duration=1", str(video)], check=True)
    assert sound.load(video) is None
    clicked = tmp_path / "click.wav"
    write_wav(clicked, track_with_click(1.5))
    assert sound.load(clicked) is not None


def test_a_swing_past_the_end_of_the_audio_is_left_alone():
    late = candidate(9.0)
    detect.reject_silent([late], sound.onset_strength(track_with_click(1.5)))
    assert late.status == detect.ACCEPTED
    assert cfg.SOUND_MIN_RISE < cfg.SOUND_USABLE_RISE
