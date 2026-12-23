"""Scoring detections against hand labels: AC-1, AC-2, AC-3.

Labels are a small JSON file per clip::

    {"clip": "fh1.MOV", "fps": 240,
     "swings": [{"contact": 12.345}, {"contact_frame": 3210}, ...]}

Times are real seconds; ``contact_frame`` needs the top-level real ``fps``.
A detection matches the nearest unmatched label within
``MATCH_TOLERANCE_S``. Only accepted swings count as detections; uncertain
ones are reported separately so their effect on precision can be judged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config as cfg


def load_labels(path: Path) -> list[float]:
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    fps = blob.get("fps")
    out = []
    for item in blob.get("swings", []):
        if "contact" in item:
            out.append(float(item["contact"]))
        elif "contact_frame" in item and fps:
            out.append(float(item["contact_frame"]) / float(fps))
        else:
            raise ValueError(f"{path}: swing {item!r} needs contact, or contact_frame and fps")
    return sorted(out)


def detections(swings_doc: dict, *, include_uncertain: bool = False) -> list[float]:
    keep = ("accepted", "uncertain") if include_uncertain else ("accepted",)
    out = []
    for s in swings_doc["swings"]:
        if s["candidate"]["status"] in keep:
            ev = s.get("events")
            out.append(ev["contact"] if ev else s["candidate"]["time"])
    return sorted(out)


def match(detected: list[float], labelled: list[float],
          tolerance: float = cfg.MATCH_TOLERANCE_S) -> list[tuple[float, float]]:
    """One-to-one pairs (detected, labelled), closest pairs first."""
    pairs = sorted((abs(d - lab), d, lab) for d in detected for lab in labelled
                   if abs(d - lab) <= tolerance)
    used_d: set[float] = set()
    used_l: set[float] = set()
    out = []
    for _, d, lab in pairs:
        if d not in used_d and lab not in used_l:
            used_d.add(d)
            used_l.add(lab)
            out.append((d, lab))
    return sorted(out, key=lambda p: p[1])


def score(clips: list[tuple[dict, list[float]]]) -> dict:
    """AC-1..3 over a test set: ``[(swings_doc, labelled contacts), ...]``."""
    n_det = n_lab = 0
    errors: list[float] = []
    per_clip = []
    for doc, labelled in clips:
        det = detections(doc)
        pairs = match(det, labelled)
        n_det += len(det)
        n_lab += len(labelled)
        errors += [(d - lab) * 1000 for d, lab in pairs]
        hit_d, hit_l = {p[0] for p in pairs}, {p[1] for p in pairs}
        per_clip.append({"detected": len(det), "labelled": len(labelled), "matched": len(pairs),
                         "uncertain": len(detections(doc, include_uncertain=True)) - len(det),
                         "missed": [round(lab, 4) for lab in labelled if lab not in hit_l],
                         "false": [round(d, 4) for d in det if d not in hit_d]})
    matched = len(errors)
    recall = matched / n_lab if n_lab else None
    precision = matched / n_det if n_det else None
    abs_err = float(np.median(np.abs(errors))) if errors else None
    return {
        "AC-1": {"recall": recall, "target": cfg.AC1_MIN_RECALL,
                 "pass": recall is not None and recall >= cfg.AC1_MIN_RECALL},
        "AC-2": {"precision": precision, "target": cfg.AC2_MIN_PRECISION,
                 "pass": precision is not None and precision >= cfg.AC2_MIN_PRECISION},
        "AC-3": {"median_abs_error_ms": abs_err,
                 "median_signed_error_ms": float(np.median(errors)) if errors else None,
                 "target_ms": cfg.AC3_MAX_MEDIAN_ERROR_MS,
                 "pass": abs_err is not None and abs_err <= cfg.AC3_MAX_MEDIAN_ERROR_MS},
        "totals": {"labelled": n_lab, "detected": n_det, "matched": matched,
                   "tolerance_s": cfg.MATCH_TOLERANCE_S},
        "clips": per_clip,
    }
