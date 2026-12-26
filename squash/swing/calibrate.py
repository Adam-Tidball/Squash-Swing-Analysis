"""Calibration against a coach's labels (FR-17), and the AC-10 check.

The rubric's standards are qualitative, so every number a verdict uses is
learned here, per setup (view, hand, stroke), from labelled swings:

* ``threshold`` rules: the cut point *and* the direction of "meets" that
  best agree with the training labels (which way is good can depend on the
  camera: shoulders look narrow side-on from one view and wide from another).
* ``band`` rules: the range of the player's good reps (or of swings labelled
  Meets, when too few reps are marked good).

Agreement is then measured on **held-out** labels never used in fitting
(AC-10), excluding Can't assess on either side. A check is shown as a
verdict only with at least ``CAL_MIN_HELDOUT`` held-out swings and
``AC10_MIN_AGREEMENT`` agreement. Vision checks fit nothing, so all of their
labelled swings count as held out.

Labels (``swing label`` writes a page that produces this file)::

    {"labeller": "coach", "name": "…", "rubric": "squash_canada_drive@1",
     "swings": [{"contact": 12.345, "good_rep": false,
                 "hit": 12.381, "verdicts": {"racket_preparation": "meets", …}}]}

``hit`` is the real time of the hit, marked by hand (optional). The run must
have been analyzed at those hits (``swing analyze --contacts labels.json``),
or its measurements belong to the wrong frame.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from . import config as cfg
from .rubric import (BALL, CANNOT, ESTIMATED, MARKED, MEETS, NEEDS_WORK, Rubric, calibration_path,
                     geometry_verdict, vision_verdict)
from .score import match


class CalibrationError(ValueError):
    pass


@dataclass
class Example:
    """One labelled swing, as calibration sees it."""

    source: str                # run folder name
    contact: float
    good_rep: bool
    labeller: str
    verdicts: dict             # coach's verdict per check
    features: dict             # swings.json features
    vision: dict               # swings.json vision answers, by frame


def load_labels(path: Path) -> dict:
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    for s in blob.get("swings", []):
        bad = {k: v for k, v in (s.get("verdicts") or {}).items()
               if v not in (MEETS, NEEDS_WORK, CANNOT, None)}
        if bad:
            raise CalibrationError(f"{path}: verdicts must be meets, needs_work or "
                                   f"cannot_assess; got {bad}")
    return blob


def examples(run_dir: Path, labels_path: Path, *, setup: dict, rubric: Rubric) -> list[Example]:
    """Labelled swings matched to a run's detected swings by contact time."""
    run = json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))
    cap = run["capture"]
    if (cap["view"], cap["hand"], cap["stroke"]) != (setup["view"], setup["hand"],
                                                    setup["stroke"]):
        raise CalibrationError(f"{run_dir} was filmed as {cap['view']}/{cap['hand']}/"
                               f"{cap['stroke']}, not the setup being calibrated")
    doc = json.loads((Path(run_dir) / "swings.json").read_text(encoding="utf-8"))
    labels = load_labels(labels_path)
    if labels.get("rubric") not in (None, rubric.key):
        raise CalibrationError(f"{labels_path} labels {labels['rubric']}, not {rubric.key}")
    detected = {s["events"]["contact"]: s for s in doc["swings"]
                if s.get("events") and s["candidate"]["status"] != "rejected"}
    labelled = {float(s["hit"] if s.get("hit") is not None else s["contact"]): s
                for s in labels.get("swings", [])}
    out = []
    for d, lab in match(sorted(detected), sorted(labelled)):
        s, ls = detected[d], labelled[lab]
        if ls.get("hit") is not None and abs(d - lab) > cfg.HIT_MATCH_S:
            raise CalibrationError(
                f"{labels_path} marks a hit at {lab:.3f} s, but {run_dir} was measured at "
                f"{d:.3f} s. Run the same swing analyze command again with "
                f"--contacts {labels_path}, then calibrate on the new run folder")
        out.append(Example(source=Path(run_dir).name, contact=d,
                           good_rep=bool(ls.get("good_rep")),
                           labeller=labels.get("labeller", "unknown"),
                           verdicts={k: v for k, v in (ls.get("verdicts") or {}).items() if v},
                           features=s.get("features") or {}, vision=s.get("vision") or {}))
    return out


def _usable(ex: Example, feature: str) -> float | None:
    f = ex.features.get(feature) or {}
    v, c = f.get("value"), f.get("confidence") or 0
    return None if v is None or c < cfg.METRIC_MIN_CONFIDENCE else float(v)


def _basis(ex: Example, feature: str) -> str | None:
    """How this swing's contact was found, or None if the feature isn't taken there."""
    f = ex.features.get(feature) or {}
    return f.get("contact_basis", ESTIMATED) if f.get("frame") == "contact" else None


def fit_threshold(values: np.ndarray, meets: np.ndarray) -> dict:
    """Cut point and direction with the best training agreement (first best wins)."""
    xs = np.unique(values)
    cuts = (xs[:-1] + xs[1:]) / 2 if xs.size > 1 else xs
    best = None
    for direction in ("above", "below"):
        for t in cuts:
            pred = values >= t if direction == "above" else values <= t
            acc = float(np.mean(pred == meets))
            if best is None or acc > best["train_agreement"]:
                best = {"rule": "threshold", "direction": direction, "threshold": float(t),
                        "train_agreement": acc}
    return best


def fit_band(values: np.ndarray, meets: np.ndarray, good: np.ndarray) -> dict:
    """The range of the good reps, or of the Meets swings when too few are marked good."""
    ref, basis = ((values[good], "good reps") if good.sum() >= cfg.CAL_MIN_PER_CLASS
                  else (values[meets], "swings labelled meets"))
    lo, hi = float(ref.min()), float(ref.max())
    pred = (values >= lo) & (values <= hi)
    return {"rule": "band", "lo": lo, "hi": hi, "basis": basis,
            "train_agreement": float(np.mean(pred == meets))}


def _agreement(pairs: list[tuple[str, str]]) -> tuple[int, float | None]:
    """``(n, share agreeing)`` over pairs where neither side is Can't assess."""
    used = [(p, lab) for p, lab in pairs if p != CANNOT and lab != CANNOT]
    if not used:
        return 0, None
    return len(used), float(np.mean([p == lab for p, lab in used]))


def _reliable(n: int, agreement: float | None) -> bool:
    return (n >= cfg.CAL_MIN_HELDOUT and agreement is not None
            and agreement >= cfg.AC10_MIN_AGREEMENT)


def calibrate(rubric: Rubric, train: list[Example], heldout: list[Example], *,
              setup: dict) -> dict:
    checks: dict[str, dict] = {}
    for check in rubric.checks:
        cid = check["id"]
        entry: dict = {}
        g = check.get("geometry")
        if g:
            # Hits found in different ways don't mix. Any marked training swing means
            # the check is learned, and tested, on marked swings only.
            # Otherwise the way most of them were found decides.
            bases = [b for ex in train if (b := _basis(ex, g["feature"])) is not None]
            basis = (MARKED if MARKED in bases else
                     max((ESTIMATED, BALL), key=bases.count) if bases else None)
            rows = [(v, ex.verdicts[cid] == MEETS, ex.good_rep) for ex in train
                    if ex.verdicts.get(cid) in (MEETS, NEEDS_WORK)
                    and _basis(ex, g["feature"]) == basis
                    and (v := _usable(ex, g["feature"])) is not None]
            n_meets = sum(1 for _, m, _ in rows if m)
            n_needs = len(rows) - n_meets
            if min(n_meets, n_needs) < cfg.CAL_MIN_PER_CLASS:
                entry["geometry"] = {
                    "feature": g["feature"], "rule": None, "reliable": False,
                    "train_n": len(rows), "train_meets": n_meets, "train_needs_work": n_needs,
                    "status": (f"not fitted: needs {cfg.CAL_MIN_PER_CLASS} training swings of "
                               f"each verdict (has {n_meets} meets, {n_needs} needs work)")}
            else:
                vals = np.array([r[0] for r in rows])
                meets = np.array([r[1] for r in rows])
                good = np.array([r[2] for r in rows])
                fit = (fit_threshold(vals, meets) if g["rule"] == "threshold"
                       else fit_band(vals, meets, good))
                pairs = [(geometry_verdict(_usable(ex, g["feature"]), fit),
                          ex.verdicts.get(cid, CANNOT)) for ex in heldout
                         if _basis(ex, g["feature"]) == basis]
                n, agree = _agreement(pairs)
                entry["geometry"] = {"feature": g["feature"], **fit, "train_n": len(rows),
                                     "heldout_n": n, "heldout_agreement": agree,
                                     "reliable": _reliable(n, agree)}
            if basis is not None:
                entry["geometry"]["contact_basis"] = basis
        v = check.get("vision")
        if v:
            pairs = []
            for ex in train + heldout:
                ans = (ex.vision.get(v["frame"]) or {}).get(cid)
                pairs.append((vision_verdict(check, ans)[0], ex.verdicts.get(cid, CANNOT)))
            n, agree = _agreement(pairs)
            entry["vision"] = {"heldout_n": n, "heldout_agreement": agree,
                               "reliable": _reliable(n, agree),
                               "note": "nothing is fitted, so every labelled swing is held out"}
        if entry:
            checks[cid] = entry
    drives = len({(ex.source, ex.contact) for ex in heldout})
    labellers = sorted({ex.labeller for ex in heldout})
    shown = sorted(cid for cid, e in checks.items()
                   if any((e.get(s) or {}).get("reliable") for s in ("geometry", "vision")))
    return {
        "rubric": rubric.key,
        "rubric_digest": rubric.digest,
        "setup": setup,
        "created": date.today().isoformat(),
        "train_swings": len(train),
        "heldout_swings": drives,
        "heldout_labellers": labellers,
        "checks": checks,
        "ac10": {
            "heldout_drives": drives, "min_heldout_drives": cfg.AC10_MIN_HELDOUT_DRIVES,
            "coach_labels": labellers == ["coach"],
            "checks_shown": shown,
            "pass": (drives >= cfg.AC10_MIN_HELDOUT_DRIVES and labellers == ["coach"]
                     and bool(shown)),
            "rule": (f"a check is shown only at >= {cfg.AC10_MIN_AGREEMENT:.0%} agreement on "
                     f">= {cfg.CAL_MIN_HELDOUT} held-out swings; AC-10 also needs "
                     f">= {cfg.AC10_MIN_HELDOUT_DRIVES} held-out drives labelled by a coach"),
        },
    }


def write(cal: dict, rubric: Rubric, directory: Path = cfg.CALIBRATION_DIR) -> Path:
    s = cal["setup"]
    path = calibration_path(s["view"], s["hand"], s["stroke"], rubric, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cal, indent=2))
    return path
