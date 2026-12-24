"""The coaching rubric: features, verdicts and evidence (FR-15, AC-11).

A verdict is Meets, Needs work or Can't assess, and always carries its
evidence: the measured value, the evidence frame, the confidence and the
rubric rule (AC-11). The rubric file holds the standards and *what* to
measure; it holds no numbers. Thresholds come only from calibration against
a coach's labels (``swing.calibrate``), per setup (view, hand, stroke). A
check without a reliable calibration (AC-10) is Can't assess, and says why,
so nothing is ever a guess presented as a verdict.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config as cfg
from .events import SwingEvents
from .metrics import angle, at
from .signal import SignalError, torso_length
from .track import PlayerTrack

MEETS, NEEDS_WORK, CANNOT = "meets", "needs_work", "cannot_assess"
VERDICTS = (MEETS, NEEDS_WORK, CANNOT)
RULES = ("threshold", "band")
KEY_FRAMES = ("backswing_top", "contact", "finish")


class RubricError(ValueError):
    pass


@dataclass
class Rubric:
    id: str
    version: int
    title: str
    source: str
    checks: list[dict]
    digest: str

    @property
    def key(self) -> str:
        return f"{self.id}@{self.version}"

    def check(self, check_id: str) -> dict:
        return next(c for c in self.checks if c["id"] == check_id)


def load_rubric(path: Path = cfg.RUBRIC) -> Rubric:
    """Load and validate a rubric file."""
    raw = Path(path).read_bytes()
    blob = json.loads(raw)
    ids = set()
    for c in blob["checks"]:
        if c["id"] in ids:
            raise RubricError(f"duplicate check id {c['id']!r}")
        ids.add(c["id"])
        g = c.get("geometry")
        if g:
            if g["feature"] not in FEATURES:
                raise RubricError(f"{c['id']}: unknown feature {g['feature']!r}")
            if g["rule"] not in RULES:
                raise RubricError(f"{c['id']}: rule must be one of {RULES}")
            if any(k in g for k in ("threshold", "lo", "hi")):
                raise RubricError(f"{c['id']}: thresholds belong in calibration, not the rubric")
        v = c.get("vision")
        if v:
            if v["frame"] not in KEY_FRAMES:
                raise RubricError(f"{c['id']}: vision frame must be one of {KEY_FRAMES}")
            bad = [k for k, x in v["labels"].items() if x["verdict"] not in VERDICTS]
            if bad:
                raise RubricError(f"{c['id']}: labels {bad} map to no verdict")
            if not any(x["verdict"] == CANNOT for x in v["labels"].values()):
                raise RubricError(f"{c['id']}: a vision question needs a way to abstain")
        if not g and not v and not c.get("not_assessed"):
            raise RubricError(f"{c['id']}: needs geometry, vision or not_assessed")
    return Rubric(id=blob["id"], version=int(blob["version"]), title=blob["title"],
                  source=blob["source"], checks=blob["checks"],
                  digest=hashlib.sha256(raw).hexdigest()[:12])


# ── key frames and geometry features ─────────────────────────────────────────
def key_frame_times(ev: SwingEvents | dict) -> dict[str, float | None]:
    e = ev if isinstance(ev, dict) else ev.as_dict()
    return {"backswing_top": e.get("backswing_top"), "contact": e["contact"],
            "finish": e.get("end")}


def _height_above(pt, upper: str, lower: str, t: float, unit: float):
    """``upper`` above ``lower`` at ``t``, torso lengths, up positive."""
    a, ca = at(pt, upper, t)
    b, cb = at(pt, lower, t)
    if a is None or b is None:
        return None, 0.0
    return float((b[1] - a[1]) / unit), min(ca, cb)


def _front_side(pt, t: float) -> str | None:
    """The leg with the more bent knee at ``t`` (as metrics infers the front leg)."""
    bends = {}
    for side in ("left", "right"):
        pts = [at(pt, f"{side}_{j}", t)[0] for j in ("hip", "knee", "ankle")]
        if all(p is not None for p in pts):
            bends[side] = angle(*pts)
    return min(bends, key=bends.get) if bends else None


def f_wrist_above_shoulder_at_backswing(pt, ev, hand, unit):
    t = key_frame_times(ev)["backswing_top"]
    if t is None:
        return None, 0.0, "backswing_top", None
    v, c = _height_above(pt, f"{hand}_wrist", f"{hand}_shoulder", t, unit)
    return v, c, "backswing_top", t


def f_shoulder_width_at_contact(pt, ev, hand, unit):
    t = ev.contact
    a, ca = at(pt, "left_shoulder", t)
    b, cb = at(pt, "right_shoulder", t)
    if a is None or b is None:
        return None, 0.0, "contact", t
    return float(np.linalg.norm(a - b) / unit), min(ca, cb), "contact", t


def f_hip_shift_toward_lead_foot(pt, ev, hand, unit):
    t0, t1 = ev.start, ev.contact
    if t0 is None:
        return None, 0.0, "contact", t1
    side = _front_side(pt, t1)
    h0, c0 = at(pt, "hips", t0)
    h1, c1 = at(pt, "hips", t1)
    ankle, ca = at(pt, f"{side}_ankle", t1) if side else (None, 0.0)
    if h0 is None or h1 is None or ankle is None:
        return None, 0.0, "contact", t1
    toward = np.sign(ankle[0] - h0[0]) or 1.0
    return float((h1[0] - h0[0]) * toward / unit), min(c0, c1, ca), "contact", t1


def f_stride_length(pt, ev, hand, unit):
    t = ev.contact
    a, ca = at(pt, "left_ankle", t)
    b, cb = at(pt, "right_ankle", t)
    if a is None or b is None:
        return None, 0.0, "contact", t
    return float(np.linalg.norm(a - b) / unit), min(ca, cb), "contact", t


def f_wrist_ahead_of_shoulder_at_contact(pt, ev, hand, unit):
    t = ev.contact
    w, cw = at(pt, f"{hand}_wrist", t)
    s, cs = at(pt, f"{hand}_shoulder", t)
    if w is None or s is None:
        return None, 0.0, "contact", t
    return float((w[0] - s[0]) / unit), min(cw, cs), "contact", t


def f_wrist_reach_at_contact(pt, ev, hand, unit):
    t = ev.contact
    w, cw = at(pt, f"{hand}_wrist", t)
    s, cs = at(pt, f"{hand}_shoulder", t)
    if w is None or s is None:
        return None, 0.0, "contact", t
    return float(np.linalg.norm(w - s) / unit), min(cw, cs), "contact", t


def f_wrist_above_front_knee_at_contact(pt, ev, hand, unit):
    t = ev.contact
    side = _front_side(pt, t)
    if side is None:
        return None, 0.0, "contact", t
    v, c = _height_above(pt, f"{hand}_wrist", f"{side}_knee", t, unit)
    return v, c, "contact", t


def f_elbow_angle_at_contact(pt, ev, hand, unit):
    t = ev.contact
    pts = [at(pt, f"{hand}_{j}", t) for j in ("shoulder", "elbow", "wrist")]
    if any(p is None for p, _ in pts):
        return None, 0.0, "contact", t
    return angle(*(p for p, _ in pts)), min(c for _, c in pts), "contact", t


def f_wrist_rise_at_contact(pt, ev, hand, unit):
    t, d = ev.contact, 0.03
    a, ca = at(pt, f"{hand}_wrist", t - d)
    b, cb = at(pt, f"{hand}_wrist", t + d)
    if a is None or b is None:
        return None, 0.0, "contact", t
    return float((a[1] - b[1]) / unit / (2 * d)), min(ca, cb), "contact", t


def f_wrist_above_shoulder_at_finish(pt, ev, hand, unit):
    t = ev.end
    if t is None:
        return None, 0.0, "finish", None
    v, c = _height_above(pt, f"{hand}_wrist", f"{hand}_shoulder", t, unit)
    return v, c, "finish", t


# How the contact frame a feature was measured at was found. The wrist's estimate
# runs 12-45 ms early, enough to move the elbow by tens of degrees, and the ball's
# path a little early, so values from different ones must never be compared
# (see findings/2026-12-22-slow-motion-contact.md and 2026-12-23-ball-and-racket.md).
MARKED, BALL, ESTIMATED = "marked", "ball", "estimated"
BASIS_OF = {"manual": MARKED, "ball_path": BALL}       # anything else is the wrist's estimate
BASIS_WORDS = {MARKED: "marked by hand", BALL: "timed by the ball",
               ESTIMATED: "estimated from the wrist"}

FEATURES = {
    "wrist_above_shoulder_at_backswing": f_wrist_above_shoulder_at_backswing,
    "shoulder_width_at_contact": f_shoulder_width_at_contact,
    "hip_shift_toward_lead_foot": f_hip_shift_toward_lead_foot,
    "stride_length": f_stride_length,
    "wrist_ahead_of_shoulder_at_contact": f_wrist_ahead_of_shoulder_at_contact,
    "wrist_reach_at_contact": f_wrist_reach_at_contact,
    "wrist_above_front_knee_at_contact": f_wrist_above_front_knee_at_contact,
    "elbow_angle_at_contact": f_elbow_angle_at_contact,
    "wrist_rise_at_contact": f_wrist_rise_at_contact,
    "wrist_above_shoulder_at_finish": f_wrist_above_shoulder_at_finish,
}


def features(pt: PlayerTrack, ev: SwingEvents, *, hand: str) -> dict[str, dict]:
    """Every rubric feature for one swing: value, confidence, evidence frame and time."""
    try:
        unit = torso_length(pt.xy)
    except SignalError:
        return {}
    out = {}
    for name, fn in FEATURES.items():
        value, conf, frame, t = fn(pt, ev, hand, unit)
        out[name] = {"value": None if value is None else round(float(value), 4),
                     "confidence": round(float(conf), 3), "frame": frame,
                     "time": None if t is None else round(float(t), 5)}
        if frame == "contact":
            out[name]["contact_basis"] = BASIS_OF.get(ev.contact_source, ESTIMATED)
    return out


# ── verdicts ─────────────────────────────────────────────────────────────────
def geometry_verdict(value: float | None, cal: dict | None) -> str:
    """The raw verdict a fitted rule gives a value (no reliability gate)."""
    if value is None or not cal or cal.get("rule") is None:
        return CANNOT
    if cal["rule"] == "band":
        return MEETS if cal["lo"] <= value <= cal["hi"] else NEEDS_WORK
    meets = value >= cal["threshold"] if cal["direction"] == "above" else value <= cal["threshold"]
    return MEETS if meets else NEEDS_WORK


def vision_verdict(check: dict, answer: dict | None) -> tuple[str, str | None]:
    """The raw verdict a vision answer maps to, and why it can't be used if not."""
    if not answer or answer.get("error"):
        return CANNOT, (answer or {}).get("error", "no vision read")
    choice = answer.get("choice")
    prob = (answer.get("probabilities") or {}).get(choice)
    if choice not in check["vision"]["labels"]:
        return CANNOT, f"answer {choice!r} is not one of the rubric's labels"
    if prob is None or prob < cfg.VISION_MIN_CONFIDENCE:
        return CANNOT, (f"the model chose {choice!r} with probability "
                        f"{0 if prob is None else prob:.2f} (needs {cfg.VISION_MIN_CONFIDENCE:g})")
    return check["vision"]["labels"][choice]["verdict"], None


def _gate(source: str, cal: dict | None) -> str | None:
    """Why a source's verdict can't be shown yet, or None if it can (AC-10)."""
    if not cal:
        return f"{source} not calibrated for this setup"
    if not cal.get("reliable"):
        n, agree = cal.get("heldout_n", 0), cal.get("heldout_agreement")
        shown = "no held-out labels" if not n else f"{agree:.0%} agreement on {n} held-out"
        return (f"{source} calibration below AC-10 ({shown}; needs "
                f"{cfg.AC10_MIN_AGREEMENT:.0%} on at least {cfg.CAL_MIN_HELDOUT})")
    return None


def _basis_mismatch(feature: dict, cal: dict | None) -> str | None:
    """Why a contact-frame value can't be held against its calibration, if it can't."""
    basis = feature.get("contact_basis")
    if basis is None or not cal:
        return None
    learned = cal.get("contact_basis", ESTIMATED)
    if learned == basis:
        return None
    if learned == MARKED:
        return ("learned from hand-marked hits, and this swing's hit is "
                f"{BASIS_WORDS[basis]}; mark it on the labelling page and analyze again "
                "with --contacts")
    return (f"learned from hits {BASIS_WORDS[learned]}, and this swing's hit is "
            f"{BASIS_WORDS[basis]}")


def assess(rubric: Rubric, feats: dict, vision: dict, calibration: dict | None, *,
           evidence_images: dict | None = None) -> dict[str, dict]:
    """Verdict, evidence and rule for every check of one swing (AC-11)."""
    out = {}
    cal_checks = (calibration or {}).get("checks", {})
    images = evidence_images or {}
    for check in rubric.checks:
        cid = check["id"]
        rule = {"rubric": rubric.key, "standard": check["standard"], "source": rubric.source,
                "reliability_estimate": check.get("reliability_estimate")}
        if check.get("not_assessed"):
            out[cid] = {"verdict": CANNOT, "source": None, "reason": check["not_assessed"],
                        "evidence": None, "rule": rule}
            continue
        evidence: dict = {}
        verdicts: dict[str, str] = {}
        reasons: list[str] = []
        g = check.get("geometry")
        if g:
            f = feats.get(g["feature"]) or {}
            gcal = (cal_checks.get(cid) or {}).get("geometry")
            evidence["geometry"] = {"feature": g["feature"], "value": f.get("value"),
                                    "unit": g.get("unit"), "confidence": f.get("confidence"),
                                    "frame": f.get("frame"), "time": f.get("time"),
                                    "image": images.get(f.get("frame"))}
            rule["geometry"] = None if not gcal else {
                k: gcal.get(k) for k in ("rule", "direction", "threshold", "lo", "hi",
                                         "heldout_n", "heldout_agreement")}
            if f.get("value") is None:
                reasons.append(f"{g['feature']} not measured (joints unseen at the key frame)")
            elif (f.get("confidence") or 0) < cfg.METRIC_MIN_CONFIDENCE:
                reasons.append(f"{g['feature']} low confidence ({f['confidence']:.2f})")
            elif (why := _gate("geometry", gcal)) is not None:
                reasons.append(why)
            elif (why := _basis_mismatch(f, gcal)) is not None:
                reasons.append(why)
            else:
                verdicts["geometry"] = geometry_verdict(f["value"], gcal)
        v = check.get("vision")
        if v:
            answer = (vision or {}).get(v["frame"], {}).get(cid)
            vcal = (cal_checks.get(cid) or {}).get("vision")
            rule["vision"] = None if not vcal else {
                k: vcal.get(k) for k in ("heldout_n", "heldout_agreement")}
            raw, why_not = vision_verdict(check, answer)
            evidence["vision"] = {"frame": v["frame"], "question": v["question"],
                                  "answer": None if not answer else answer.get("choice"),
                                  "probability": None if not answer else
                                  (answer.get("probabilities") or {}).get(answer.get("choice")),
                                  "image": images.get(v["frame"])}
            if why_not:
                reasons.append(f"vision: {why_not}")
            elif raw == CANNOT:
                reasons.append("vision: the model could not tell")
            elif (why := _gate("vision", vcal)) is not None:
                reasons.append(why)
            else:
                verdicts["vision"] = raw
        definite = {s: x for s, x in verdicts.items() if x in (MEETS, NEEDS_WORK)}
        if not definite:
            verdict, source = CANNOT, None
        elif len(set(definite.values())) > 1:
            verdict, source = CANNOT, None
            reasons.append("geometry and vision disagree")
        else:
            verdict, source = next(iter(definite.values())), "+".join(sorted(definite))
        out[cid] = {"verdict": verdict, "source": source,
                    "reason": "; ".join(reasons) if verdict == CANNOT else None,
                    "evidence": evidence, "rule": rule}
    return out


# ── calibration files ────────────────────────────────────────────────────────
def setup_key(view: str, hand: str, stroke: str) -> str:
    return f"{view}-{hand}-{stroke}"


def calibration_path(view: str, hand: str, stroke: str, rubric: Rubric,
                     directory: Path = cfg.CALIBRATION_DIR) -> Path:
    return Path(directory) / f"{rubric.id}-v{rubric.version}-{setup_key(view, hand, stroke)}.json"


def load_calibration(view: str, hand: str, stroke: str, rubric: Rubric,
                     directory: Path = cfg.CALIBRATION_DIR) -> dict | None:
    path = calibration_path(view, hand, stroke, rubric, directory)
    if not path.is_file():
        return None
    cal = json.loads(path.read_text(encoding="utf-8"))
    if cal.get("rubric") != rubric.key:
        raise RubricError(f"{path.name} was fitted for {cal.get('rubric')}, not {rubric.key}")
    cal["_digest"] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return cal
