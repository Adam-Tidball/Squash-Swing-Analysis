"""Per-swing body metrics and the session summary (FR-9). Pure functions.

All metrics are 2D estimates from a fixed view, valid for comparing the same
player and setup, not as absolute biomechanics (RFP). Lengths are in torso
lengths; angles are in image-plane degrees; times are real seconds. Each
metric carries a confidence from the keypoints it uses (their scores, or
1.0/0.0 seen/unseen without scores). Below ``METRIC_MIN_CONFIDENCE`` it is
marked low confidence and left out of session statistics and trends.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import config as cfg
from .events import SwingEvents
from .signal import midpoint, point_speed, torso_length
from .track import PlayerTrack
from .upstream.skeleton import INDEX as J

# Order of the kinetic chain the RFP defines, proximal to distal.
CHAIN = ("hips", "shoulders", "elbow", "wrist")


@dataclass
class Metric:
    value: object                       # float, dict or list; None when not measurable
    unit: str
    confidence: float | None
    flags: list[str] = field(default_factory=list)

    @property
    def low_confidence(self) -> bool:
        return self.confidence is None or self.confidence < cfg.METRIC_MIN_CONFIDENCE

    def as_dict(self) -> dict:
        d = asdict(self)
        d["value"] = _round(self.value)
        d["confidence"] = None if self.confidence is None else round(self.confidence, 3)
        d["low_confidence"] = self.low_confidence
        return d


def _round(v, places: int = 4):
    if isinstance(v, dict):
        return {k: _round(x, places) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_round(x, places) for x in v]
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), places)
    return v


# ── reading joints at an instant ─────────────────────────────────────────────
def _joint(pt: PlayerTrack, name: str) -> tuple[np.ndarray, np.ndarray]:
    """``(xy[N, 2], confidence[N])`` for a joint or a midpoint pseudo-joint."""
    pairs = {"hips": ("left_hip", "right_hip"), "shoulders": ("left_shoulder", "right_shoulder")}
    if name in pairs:
        a, b = pairs[name]
        xy = midpoint(pt.xy, a, b)
        conf = np.minimum(_conf(pt, a), _conf(pt, b))
        return xy, conf
    return pt.xy[:, J[name]], _conf(pt, name)


def _conf(pt: PlayerTrack, name: str) -> np.ndarray:
    seen = np.isfinite(pt.xy[:, J[name], 0]).astype(float)
    if pt.scores is None:
        return seen
    return np.where(seen > 0, np.nan_to_num(pt.scores[:, J[name]], nan=0.0), 0.0)


def at(pt: PlayerTrack, name: str, t: float) -> tuple[np.ndarray | None, float]:
    """A joint's position at ``t``: the nearest seen frame within METRIC_NEAREST_S."""
    xy, conf = _joint(pt, name)
    seen = np.isfinite(xy[:, 0])
    near = seen & (np.abs(pt.times - t) <= cfg.METRIC_NEAREST_S)
    if not near.any():
        return None, 0.0
    idx = np.flatnonzero(near)
    i = idx[np.argmin(np.abs(pt.times[idx] - t))]
    return xy[i], float(conf[i])


def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """The angle at ``b`` between ``b->a`` and ``b->c``, degrees (180 = straight)."""
    u, v = a - b, c - b
    cos = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _joint_angle(pt: PlayerTrack, names: tuple[str, str, str], t: float) -> Metric:
    pts = [at(pt, n, t) for n in names]
    if any(p is None for p, _ in pts):
        return Metric(None, "degrees (2D)", None, [f"{n} not seen at contact" for n, (p, _)
                                                    in zip(names, pts, strict=True) if p is None])
    return Metric(angle(pts[0][0], pts[1][0], pts[2][0]), "degrees (2D)",
                  min(c for _, c in pts))


# ── per swing ────────────────────────────────────────────────────────────────
def swing_metrics(pt: PlayerTrack, ev: SwingEvents, *, hand: str) -> dict[str, Metric]:
    """The RFP's v1 metric table for one swing, measured on its full-rate window."""
    unit = torso_length(pt.xy)
    tc = ev.contact
    out: dict[str, Metric] = {}

    out["swing_duration_ms"] = (
        Metric((ev.end - ev.start) * 1000, "ms", 1.0) if ev.start is not None and ev.end is not None
        else Metric(None, "ms", None, ["start or end not found in the window"]))
    _, wconf = at(pt.uncorrected or pt, f"{hand}_wrist", tc)
    out["peak_wrist_speed"] = Metric(ev.peak_speed, "torso lengths/s", wconf)

    order, gaps, chain_conf, chain_flags = kinetic_chain(pt, ev, hand=hand, unit=unit)
    flags = list(chain_flags)
    expected = [c for c in CHAIN if c in order]          # judged only on what was ranked
    if len(order) >= 2 and list(order) != expected:
        flags.append("not proximal-to-distal")
    if 0 < len(order) < len(CHAIN):
        flags.append(f"partial chain: {len(order)} of {len(CHAIN)} segments ranked")
    out["kinetic_chain_order"] = Metric(order, "sequence", chain_conf, flags)
    out["kinetic_chain_gaps_ms"] = Metric(gaps, "ms", chain_conf, list(chain_flags))

    out["elbow_angle_at_contact"] = _joint_angle(
        pt, (f"{hand}_shoulder", f"{hand}_elbow", f"{hand}_wrist"), tc)

    knees = {side: _joint_angle(pt, (f"{side}_hip", f"{side}_knee", f"{side}_ankle"), tc)
             for side in ("left", "right")}
    measured = {s: m for s, m in knees.items() if m.value is not None}
    if measured:
        front = min(measured, key=lambda s: measured[s].value)
        m = measured[front]
        m.flags.append(f"front leg inferred: the more bent knee at contact ({front})")
        out["front_knee_angle_at_contact"] = m
    else:
        out["front_knee_angle_at_contact"] = Metric(None, "degrees (2D)", None,
                                                     ["neither knee seen at contact"])

    hips, hc = at(pt, "hips", tc)
    shoulders, sc = at(pt, "shoulders", tc)
    if hips is not None and shoulders is not None:
        d = shoulders - hips                                   # image y grows downward
        lean = float(np.degrees(np.arctan2(abs(d[0]), -d[1])))
        out["trunk_lean_at_contact"] = Metric(lean, "degrees from vertical (2D)", min(hc, sc))
    else:
        out["trunk_lean_at_contact"] = Metric(None, "degrees from vertical (2D)", None,
                                              ["hips or shoulders not seen at contact"])

    wrist, wc = at(pt, f"{hand}_wrist", tc)
    if wrist is not None and hips is not None:
        off = (wrist - hips) / unit
        out["contact_offset"] = Metric({"x": float(off[0]), "up": float(-off[1])},
                                       "torso lengths from the hip midpoint", min(wc, hc),
                                       ["x is image-right; forward depends on the view"])
    else:
        out["contact_offset"] = Metric(None, "torso lengths from the hip midpoint", None,
                                       ["wrist or hips not seen at contact"])

    out["rotation_proxy"] = rotation_proxy(pt, ev)

    start_hips = at(pt, "hips", ev.start) if ev.start is not None else (None, 0.0)
    if hips is not None and start_hips[0] is not None:
        drop = (hips[1] - start_hips[0][1]) / unit
        out["lunge_depth"] = Metric(float(drop), "torso lengths of hip drop since swing start",
                                    min(hc, start_hips[1]))
    else:
        out["lunge_depth"] = Metric(None, "torso lengths of hip drop since swing start", None,
                                    ["hips not seen at swing start or contact"])

    la, lc = at(pt, "left_ankle", tc)
    ra, rc = at(pt, "right_ankle", tc)
    if la is not None and ra is not None:
        out["stride_length"] = Metric(float(np.linalg.norm(la - ra) / unit),
                                      "torso lengths between ankles", min(lc, rc))
    else:
        out["stride_length"] = Metric(None, "torso lengths between ankles", None,
                                      ["an ankle not seen at contact"])
    return out


def kinetic_chain(pt: PlayerTrack, ev: SwingEvents, *, hand: str, unit: float
                  ) -> tuple[list[str], dict, float | None, list[str]]:
    """Order of peak speeds (hips, shoulders, elbow, wrist) and the gaps between them."""
    pt = pt.uncorrected or pt           # a point moved on one frame would read as speed
    lo = ev.start if ev.start is not None else pt.times[0]
    hi = ev.contact + cfg.CHAIN_AFTER_CONTACT_S
    span = (pt.times >= lo) & (pt.times <= hi)
    names = {"hips": "hips", "shoulders": "shoulders", "elbow": f"{hand}_elbow",
             "wrist": f"{hand}_wrist"}
    peaks: dict[str, float] = {}
    confs: list[float] = []
    flags: list[str] = []
    for label, joint in names.items():
        xy, conf = _joint(pt, joint)
        speed = point_speed(xy, pt.times, unit, max_fill_s=cfg.MAX_FILL_S)
        s = np.where(span, speed, np.nan)
        if not np.isfinite(s).any():
            flags.append(f"{label} not seen during the swing")
            continue
        i = int(np.nanargmax(s))
        # Against the whole window's median, and never a zero "peak" (a joint
        # that did not move at all passes any ratio test against zero).
        if s[i] <= 0 or s[i] < cfg.CHAIN_MIN_PEAK_RATIO * float(np.nanmedian(speed)):
            flags.append(f"{label}: no clear speed peak (barely moved); left out of the order")
            continue
        peaks[label] = float(pt.times[i])
        confs.append(float(np.mean(conf[span])))
    order = sorted(peaks, key=peaks.get)
    gaps = {f"{a}->{b}": (peaks[b] - peaks[a]) * 1000
            for a, b in zip(CHAIN, CHAIN[1:], strict=False) if a in peaks and b in peaks}
    return order, gaps, (min(confs) if confs else None), flags


def rotation_proxy(pt: PlayerTrack, ev: SwingEvents) -> Metric:
    """Apparent shoulder and hip width at contact over width at the backswing top.

    A 2D width proxy for turning, flagged low confidence by design: it mixes
    rotation with camera angle and with the arm crossing the body.
    """
    flags = ["low confidence by design: 2D width proxy for rotation"]
    if ev.backswing_top is None:
        return Metric(None, "ratio", None, flags + ["no backswing top"])
    value = {}
    for label, (a, b) in (("shoulders", ("left_shoulder", "right_shoulder")),
                          ("hips", ("left_hip", "right_hip"))):
        widths = []
        for t in (ev.backswing_top, ev.contact):
            pa, _ = at(pt, a, t)
            pb, _ = at(pt, b, t)
            widths.append(None if pa is None or pb is None else float(np.linalg.norm(pa - pb)))
        if None in widths or widths[0] == 0:
            continue
        value[label] = widths[1] / widths[0]
    return Metric(value or None, "ratio", 0.0, flags)


def aligned_wrist(pt: PlayerTrack, ev: SwingEvents, *, hand: str) -> np.ndarray | None:
    """Wrist relative to the hip midpoint, in torso lengths, on a grid around contact.

    Rows are offsets from ``-ALIGN_BEFORE_S`` to ``+ALIGN_AFTER_S``; NaN where
    unseen. Used for the consistency spread and the curves chart.
    """
    pt = pt.uncorrected or pt
    unit = torso_length(pt.xy)
    rel = (pt.xy[:, J[f"{hand}_wrist"]] - midpoint(pt.xy, "left_hip", "right_hip")) / unit
    ok = np.isfinite(rel[:, 0])
    if ok.sum() < 2:
        return None
    grid = ev.contact + offsets()
    out = np.full((grid.size, 2), np.nan)
    inside = (grid >= pt.times[ok][0]) & (grid <= pt.times[ok][-1])
    for k in (0, 1):
        out[inside, k] = np.interp(grid[inside], pt.times[ok], rel[ok, k])
    out[:, 1] *= -1                                           # up is positive
    return out


def aligned_speed(pt: PlayerTrack, ev: SwingEvents, *, hand: str) -> np.ndarray:
    """Hitting-wrist speed on the same grid around contact (torso lengths/s)."""
    pt = pt.uncorrected or pt
    unit = torso_length(pt.xy)
    speed = point_speed(pt.xy[:, J[f"{hand}_wrist"]], pt.times, unit,
                        max_fill_s=cfg.MAX_FILL_S)
    ok = np.isfinite(speed)
    grid = ev.contact + offsets()
    out = np.full(grid.size, np.nan)
    if ok.sum() >= 2:
        inside = (grid >= pt.times[ok][0]) & (grid <= pt.times[ok][-1])
        out[inside] = np.interp(grid[inside], pt.times[ok], speed[ok])
    return out


def offsets() -> np.ndarray:
    return np.arange(-cfg.ALIGN_BEFORE_S, cfg.ALIGN_AFTER_S + 1e-9, cfg.ALIGN_STEP_S)


# ── session ──────────────────────────────────────────────────────────────────
def scalars(metrics: dict[str, dict]) -> dict[str, float]:
    """Confident numeric values, flattened (``contact_offset.up``), for statistics."""
    out: dict[str, float] = {}
    for name, m in metrics.items():
        if m["low_confidence"] or m["value"] is None:
            continue
        v = m["value"]
        if isinstance(v, (int, float)):
            out[name] = float(v)
        elif isinstance(v, dict):
            for k, x in v.items():
                if isinstance(x, (int, float)):
                    out[f"{name}.{k}"] = float(x)
    return out


def session_summary(per_swing: dict[int, dict], paths: dict[int, np.ndarray]) -> dict:
    """Medians, consistency and the most different swings (by swing id)."""
    table = {sid: scalars(m) for sid, m in per_swing.items()}
    names = sorted({k for row in table.values() for k in row})
    medians, spread, counts = {}, {}, {}
    for k in names:
        vals = np.array([row[k] for row in table.values() if k in row])
        counts[k] = int(vals.size)
        medians[k] = float(np.median(vals))
        spread[k] = float(np.std(vals, ddof=1)) if vals.size > 1 else None

    deviation: dict[int, dict] = {}
    for sid, row in table.items():
        zs = {}
        for k, v in row.items():
            vals = np.array([r[k] for r in table.values() if k in r])
            mad = 1.4826 * float(np.median(np.abs(vals - np.median(vals))))
            if vals.size >= 3 and mad > 0:
                zs[k] = (v - medians[k]) / mad
        if zs:
            deviation[sid] = {"score": float(np.mean(np.abs(list(zs.values())))),
                              "top": sorted(zs, key=lambda k: -abs(zs[k]))[:2],
                              "z": zs}
    limit = min(cfg.MOST_DIFFERENT, len(table) // 4)
    ranked = [s for s in sorted(deviation, key=lambda s: -deviation[s]["score"])
              if deviation[s]["score"] >= cfg.MOST_DIFFERENT_MIN_SCORE][:limit]

    path_spread = None
    stack = [p for p in paths.values() if p is not None]
    if len(stack) >= 2:
        arr = np.stack(stack)                                   # [swings, t, 2]
        var = np.nanvar(arr[..., 0], axis=0, ddof=1) + np.nanvar(arr[..., 1], axis=0, ddof=1)
        path_spread = float(np.nanmean(np.sqrt(var)))

    return {
        "swings_measured": len(table),
        "medians": _round(medians),
        "consistency_sd": _round(spread),
        "counts": counts,
        "wrist_path_spread": _round(path_spread),
        "most_different": [{"id": sid, "score": round(deviation[sid]["score"], 3),
                            "most_unlike_session": deviation[sid]["top"]}
                           for sid in ranked],
    }
