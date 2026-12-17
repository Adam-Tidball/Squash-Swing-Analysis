"""The technique-assessment step of a run (M4: FR-15, FR-16, AC-11).

For each labelled swing: rubric features from its full-rate track, vision
answers on its key frames (cropped to the player, budget planned up front,
cached), evidence images, and a verdict per check. Then the session's
recurring faults become at most ``PRIORITY_MAX`` priorities, each with
example swings and the best rep to compare them against (RFP: group by
recurring faults, not single swings).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config as cfg
from .detect import REJECTED, Candidate
from .events import SwingEvents
from .render import crop_player, evidence_image, frames
from .rubric import KEY_FRAMES, MEETS, NEEDS_WORK, Rubric, assess, features, key_frame_times
from .track import PlayerTrack
from .vision import CachedVision, VisionBudgetExceeded, jpeg, questions_for, state_for


@dataclass
class Assessor:
    rubric: Rubric
    calibration: dict | None
    vision: CachedVision | None
    view: str
    stroke: str
    hand: str
    evidence_dir: Path | None = None        # the run folder, when rendering


def key_frames(rendition, pt: PlayerTrack, times: dict[str, float | None]) -> dict:
    """``{frame name: (pixels, pose row)}`` for each key time, decoding once."""
    want: dict[int, list[str]] = {}
    rows: dict[str, int] = {}
    for name, t in times.items():
        if t is None or not pt.n:
            continue
        row = int(np.argmin(np.abs(pt.times - t)))
        j = int(np.argmin(np.abs(rendition.real_times - pt.times[row])))
        want.setdefault(j, []).append(name)
        rows[name] = row
    out = {}
    if not want:
        return out
    last = max(want)
    for j, frame in enumerate(frames(rendition.path)):
        for name in want.get(j, []):
            out[name] = (frame.copy(), rows[name])
        if j >= last:
            break
    return out


def assess_all(a: Assessor, candidates: list[Candidate], events: dict,
               tracks: dict[int, PlayerTrack], windows: list) -> tuple[dict[int, dict], dict]:
    """Features, vision answers and verdicts per swing, plus a run-level summary."""
    window_of = {i: w for w in windows for i in w.members}
    todo = [i for i, ev in events.items()
            if isinstance(ev, SwingEvents) and i in tracks and i in window_of
            and candidates[i].status != REJECTED]
    state = state_for(a.view, a.stroke)
    need_frames = a.vision is not None or a.evidence_dir is not None

    kf: dict[int, dict] = {}
    if need_frames:
        for i in todo:
            kf[i] = key_frames(window_of[i].rendition, tracks[i], key_frame_times(events[i]))

    info = {"rubric": a.rubric.key, "rubric_digest": a.rubric.digest,
            "calibration": None if not a.calibration else a.calibration.get("_digest"),
            "vision": None if a.vision is None else a.vision.backend.describe(),
            "vision_reads": 0, "vision_cached": 0}
    vision = a.vision
    requests = {}
    if vision is not None:
        for i in todo:
            for name, (frame, row) in kf[i].items():
                q = questions_for(a.rubric, name)
                if q:
                    img, _ = crop_player(frame, tracks[i], row)
                    requests[(i, name)] = (jpeg(img), q, state)
        try:
            vision.plan(list(requests.values()))
        except VisionBudgetExceeded as exc:
            info["vision_error"] = str(exc)
            vision, requests = None, {}

    out: dict[int, dict] = {}
    for i in todo:
        answers: dict[str, dict] = {}
        for name in KEY_FRAMES:
            if (i, name) in requests:
                got, cached = vision.ask(*requests[(i, name)])
                answers[name] = got
                info["vision_cached" if cached else "vision_reads"] += 1
        images = {}
        if a.evidence_dir is not None:
            for name, (frame, row) in kf.get(i, {}).items():
                rel = f"evidence/{i + 1:02d}_{name}.jpg"
                path = a.evidence_dir / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                evidence_image(frame, tracks[i], row, hand=a.hand,
                               label=f"#{i + 1} {name.replace('_', ' ')}").save(path)
                images[name] = rel
        feats = features(tracks[i], events[i], hand=a.hand)
        out[i] = {"features": feats, "vision": answers,
                  "assessment": assess(a.rubric, feats, answers, a.calibration,
                                       evidence_images=images)}
    cal_checks = (a.calibration or {}).get("checks", {})
    info["checks_shown"] = sorted(
        cid for cid, e in cal_checks.items()
        if any((e.get(s) or {}).get("reliable") for s in ("geometry", "vision")))
    return out, info


def priorities(swings: list[dict], rubric: Rubric) -> list[dict]:
    """Recurring faults among accepted swings, worst first (at most PRIORITY_MAX)."""
    accepted = [s for s in swings if s["candidate"]["status"] == "accepted"
                and s.get("assessment")]
    found = []
    for check in rubric.checks:
        cid = check["id"]
        verdicts = {s["id"]: s["assessment"][cid]["verdict"] for s in accepted
                    if cid in s["assessment"]}
        needs = sorted(sid for sid, v in verdicts.items() if v == NEEDS_WORK)
        assessed = [sid for sid, v in verdicts.items() if v in (MEETS, NEEDS_WORK)]
        if not assessed:
            continue
        share = len(needs) / len(assessed)
        if len(needs) < cfg.PRIORITY_MIN_SWINGS or share < cfg.PRIORITY_MIN_SHARE:
            continue
        meets = [sid for sid, v in verdicts.items() if v == MEETS]
        best = _best_rep(accepted, meets)
        found.append({"check": cid, "name": check["name"], "standard": check["standard"],
                      "needs_work": len(needs), "assessed": len(assessed),
                      "share": round(share, 3), "examples": needs[:3], "best_rep": best})
    found.sort(key=lambda p: (-p["share"], -p["needs_work"], p["check"]))
    return found[:cfg.PRIORITY_MAX]


def _best_rep(accepted: list[dict], candidates: list[int]) -> int | None:
    """Of the swings that meet this check, the one meeting the most checks overall."""
    if not candidates:
        return None
    score = {s["id"]: sum(v["verdict"] == MEETS for v in s["assessment"].values())
             for s in accepted if s["id"] in candidates}
    return min(score, key=lambda sid: (-score[sid], sid))
