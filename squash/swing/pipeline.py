"""The two-pass pipeline: coarse detection, fine windows, events (FR-4, FR-5, FR-8).

    coarse track -> player lock -> candidates (+ non-swing rules)
                 -> full-rate windows around accepted/uncertain candidates
                 -> player lock per window (seeded from the coarse box)
                 -> events per swing -> ball and racket followed (swing.follow)
                 -> manual overrides
                 -> metrics per swing + session summary
                 -> rubric features, vision answers, verdicts, priorities -> swings.json

Nothing here calls a model directly; poses come through ``CachedPose``, so
the whole pipeline runs offline on cached or fake poses.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from . import config as cfg
from .assess import Assessor, assess_all, priorities
from .backends.base import CachedPose, PoseTrack, join
from .corrections import Corrections, correct_racket, correct_track
from .detect import ACCEPTED, REJECTED, UNCERTAIN, Candidate, find_candidates, reject_silent
from .events import SwingEvents, apply_overrides, label_events
from .metrics import aligned_speed, aligned_wrist, session_summary, swing_metrics
from .ingest import Rendition, Source, make_rendition
from .signal import SignalError
from .track import PlayerTrack, player_track

SWINGS_CONTRACT = "swings-v4"


@dataclass
class Window:
    rendition: Rendition
    members: list[int]          # indices into the candidate list
    posed: PoseTrack | None = None   # filled once the window is posed


def detect(track: PoseTrack, *, hand: str, min_score: float | None,
           sound: tuple | None = None) -> tuple[PlayerTrack, list[Candidate], dict]:
    """Coarse pass to candidates. Returns ``(player track, candidates, info)``.

    ``sound`` is the clip's onset strength in real seconds (``swing.sound``), if usable.
    """
    coarse = player_track(track)
    candidates, info = find_candidates(coarse, hand=hand, min_score=min_score)
    if sound is not None:
        reject_silent(candidates, sound)
    info["sound_checked"] = sound is not None
    return coarse, candidates, info


def plan_windows(source: Source, candidates: list[Candidate], *,
                 before: float = cfg.WINDOW_BEFORE_S, after: float = cfg.WINDOW_AFTER_S,
                 max_frames: int = cfg.CHUNK_FRAMES, cache_dir=cfg.CACHE_DIR) -> list[Window]:
    """Full-rate windows for every candidate that is not rejected (FR-5).

    Overlapping spans merge into one request while the union holds at most
    ``max_frames`` frames, so overlapping swings are not billed twice.
    """
    spans: list[tuple[float, float, list[int]]] = []
    for i, cand in sorted(enumerate(candidates), key=lambda ic: ic[1].time):
        if cand.status == REJECTED:
            continue
        lo = max(0.0, cand.time - before)
        hi = min(source.real_seconds, cand.time + after)
        if spans and lo <= spans[-1][1] and (hi - spans[-1][0]) * source.real_fps <= max_frames:
            plo, phi, members = spans[-1]
            spans[-1] = (plo, max(phi, hi), members + [i])
        else:
            spans.append((lo, hi, [i]))
    return [Window(make_rendition(source, start=lo, duration=hi - lo, fps=None,
                                  cache_dir=cache_dir), members)
            for lo, hi, members in spans]


def label_windows(runner: CachedPose, windows: list[Window], candidates: list[Candidate],
                  coarse: PlayerTrack, *, hand: str, min_score: float | None
                  ) -> tuple[dict[int, SwingEvents | str], dict[int, PlayerTrack]]:
    """Pose each window (through the cache and budget) and label its swings.

    Returns events per candidate index (or the reason none could be labelled),
    and each swing's full-rate player track for metrics and rendering.
    """
    runner.plan([w.rendition for w in windows])        # refuses up front if over budget
    out: dict[int, SwingEvents | str] = {}
    tracks: dict[int, PlayerTrack] = {}
    chunks = runner.run_all([w.rendition for w in windows])
    for w, chunk in zip(windows, chunks, strict=True):
        w.posed = join([chunk])
        for i in w.members:
            cand = candidates[i]
            pt = player_track(w.posed, seed_box=coarse.box_at(cand.time))
            tracks[i] = pt
            try:
                out[i] = label_events(pt, hand=hand, near=cand.time, min_score=min_score)
            except SignalError as exc:
                out[i] = f"no events: {exc}"
    return out, tracks


def swings_document(candidates: list[Candidate], info: dict, events: dict, *,
                    coarse: PlayerTrack, unused_overrides: list[float],
                    windows: list[Window], metrics: dict[int, dict] | None = None,
                    session: dict | None = None, assessed: dict[int, dict] | None = None,
                    assessment_info: dict | None = None,
                    balls: dict | None = None, rackets: dict | None = None) -> dict:
    """Deterministic for the same poses: no timestamps or run ids (AC-5)."""
    swings = []
    for i, cand in enumerate(candidates):
        ev = events.get(i)
        entry = {"id": i + 1, "candidate": cand.as_dict()}
        if isinstance(ev, SwingEvents):
            entry["events"] = ev.as_dict()
            entry["metrics"] = (metrics or {}).get(i)
            if i in (balls or {}):
                entry["ball"] = balls[i].as_dict()
            if i in (rackets or {}):
                entry["racket"] = rackets[i].as_dict()
            entry.update((assessed or {}).get(i) or {})
        elif ev is not None:
            entry["events"] = None
            entry["candidate"]["reasons"].append(ev)
        swings.append(entry)
    counts = {s: sum(c.status == s for c in candidates) for s in (ACCEPTED, UNCERTAIN, REJECTED)}
    return {
        "contract": SWINGS_CONTRACT,
        "detection": info,
        "counts": counts,
        "player_lock": {"relocks": [round(t, 4) for t in coarse.relocks],
                        "frames_with_more_than_one_person": coarse.crowded},
        "windows": [{"start": round(w.rendition.start, 5),
                     "frames": w.rendition.n_frames, "swings": [m + 1 for m in w.members]}
                    for w in windows],
        "unused_overrides": unused_overrides,
        "session": session,
        "assessment": assessment_info,
        "swings": swings,
    }


def measure(candidates: list[Candidate], events: dict, tracks: dict[int, PlayerTrack], *,
            hand: str) -> tuple[dict[int, dict], dict, dict[int, dict]]:
    """Metrics per labelled swing, and the session summary over accepted swings.

    Returns ``(metrics by candidate index, session summary, aligned curves by
    index)``; the curves (wrist path and speed around contact) feed the report.
    """
    per: dict[int, dict] = {}
    curves: dict[int, dict] = {}
    for i, ev in events.items():
        if not isinstance(ev, SwingEvents) or i not in tracks:
            continue
        try:
            per[i] = {k: m.as_dict() for k, m in
                      swing_metrics(tracks[i], ev, hand=hand).items()}
            curves[i] = {"path": aligned_wrist(tracks[i], ev, hand=hand),
                         "speed": aligned_speed(tracks[i], ev, hand=hand)}
        except SignalError as exc:
            per[i] = {"error": str(exc)}
    accepted = [i for i in per if candidates[i].status == ACCEPTED and "error" not in per[i]]
    session = session_summary({i + 1: per[i] for i in accepted},
                              {i + 1: curves[i]["path"] for i in accepted if i in curves})
    return per, session, curves


def finish(candidates: list[Candidate], info: dict, events: dict, *, coarse: PlayerTrack,
           windows: list[Window], overrides: list,
           tracks: dict[int, PlayerTrack] | None = None, hand: str = "right",
           min_score: float | None = None,
           assessor: Assessor | None = None, balls: dict | None = None,
           rackets: dict | None = None,
           corrections: Corrections | None = None) -> tuple[dict, dict[int, dict]]:
    """Apply manual contacts and corrections, measure, assess, and build ``swings.json``.

    ``corrections`` replace entries of ``tracks`` and ``rackets`` in place, so what is
    drawn afterwards shows them too.

    Returns ``(swings document, aligned curves by candidate index)``.
    """
    labelled = [events.get(i) if isinstance(events.get(i), SwingEvents) else None
                for i in range(len(candidates))]
    unused = apply_overrides(labelled, overrides) if overrides else []
    for i, ev in enumerate(labelled):
        if (ev is not None and ev.contact_source == "manual" and i in (tracks or {})
                and abs(ev.contact - ev.detected_contact) > cfg.HIT_PEAK_S):
            events[i] = replace(
                label_events(tracks[i].uncorrected or tracks[i], hand=hand, near=ev.detected_contact,
                             min_score=min_score, hit=ev.contact),
                contact_source="manual", detected_contact=ev.detected_contact)
    if corrections:
        for i in tracks or {}:
            tracks[i] = correct_track(tracks[i], corrections.points)
            if i in (rackets or {}) and isinstance(events.get(i), SwingEvents):
                rackets[i] = correct_racket(rackets[i], tracks[i], events[i], corrections.rackets,
                                            hand=hand)
    metrics, session, curves = measure(candidates, events, tracks or {}, hand=hand)
    assessed, assessment_info = ({}, None)
    if assessor is not None:
        assessed, assessment_info = assess_all(assessor, candidates, events, tracks or {},
                                               windows)
    doc = swings_document(candidates, info, events, coarse=coarse, unused_overrides=unused,
                          windows=windows, metrics=metrics, session=session,
                          assessed=assessed, assessment_info=assessment_info,
                          balls=balls, rackets=rackets)
    if corrections:
        doc["corrections"] = {"points": len(corrections.points),
                              "rackets": len(corrections.rackets)}
    if assessor is not None:
        doc["assessment"]["priorities"] = priorities(doc["swings"], assessor.rubric)
    return doc, curves
