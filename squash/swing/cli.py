"""The ``swing`` command.

    swing probe clip.mov                       # is the clock real time?
    swing analyze clip.mov --stroke forehand --view side --hand right --open

``analyze`` runs ingest, input checks, the coarse pose pass, swing candidates
and non-swing rules, the full-rate windows and swing events (M1-M2), the
per-swing metrics, annotated video, swing clips, contact sheet and
``report.html`` (M3), and writes a run folder. ``score`` checks runs against
hand labels (AC-1 to AC-3). The rubric (M4) and baselines, ``compare`` and
``history`` (M5) build on it.

Exit codes: 0 done; 1 refused (bad input, no poses or no swings); 2 usage error or not
built yet; 3 stopped by the frame budget; 4 failed (setup, gateway or model
error). Once a run folder exists, every exit writes its ``run.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from dataclasses import asdict
from pathlib import Path

from . import (backends, calibrate, checks, corrections, follow, labelling, pipeline, player,
               racket, render, report, sound, vision)
from .assess import Assessor
from . import config as cfg
from .events import load_overrides
from .ingest import Capture, IngestError, coarse_renditions, open_source
from .rubric import load_calibration, load_rubric
from .run import new_run_dir, write_run
from .score import load_labels
from .score import score as score_clips
from .signal import SignalError

DONE, REFUSED, USAGE, BUDGET, FAILED = 0, 1, 2, 3, 4
LEVEL_MARK = {"ok": "  ok ", "info": " info", "warn": " WARN", "error": "ERROR"}


def _print_checks(items) -> None:
    for c in items:
        print(f"  [{LEVEL_MARK[c.level]}] {c.id}: {c.message}")


def cmd_probe(args) -> int:
    try:
        source = open_source(args.clip, capture_fps=args.capture_fps)
    except IngestError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return REFUSED
    print(json.dumps(asdict(source.timing), indent=2))
    return DONE


def _request(args, backend_kwargs: dict) -> dict:
    """What was asked for, recorded in every run.json."""
    return {
        "argv": sys.argv[1:],
        "clip": str(args.clip),
        "backend": args.backend,
        "backend_kwargs": {k: str(v) for k, v in backend_kwargs.items()},
        "coarse_fps": args.coarse_fps,
        "start": args.start,
        "trim": args.trim,
        "reuse": not args.no_reuse,
        "chunk_frames": cfg.CHUNK_FRAMES,
        "max_billed_frames": args.max_billed_frames,
        "min_score": args.min_score,
        "contacts": None if args.contacts is None else str(args.contacts),
        "coarse_only": args.coarse_only,
        "render": not args.no_render,
        "ball": not args.no_ball,
        "racket": not args.no_racket,
        "vision": args.vision,
        "max_vision_reads": args.max_vision_reads,
        "rubric": str(args.rubric),
    }


def _invalid_args(args) -> str | None:
    if args.start < 0:
        return f"--start must be 0 or more (got {args.start})"
    if args.trim is not None and args.trim <= 0:
        return f"--trim must be above 0 (got {args.trim})"
    if args.coarse_fps <= 0:
        return f"--coarse-fps must be above 0 (got {args.coarse_fps})"
    if args.max_billed_frames is not None and args.max_billed_frames < 0:
        return f"--max-billed-frames must be 0 or more (got {args.max_billed_frames})"
    if args.contacts is not None and not args.contacts.is_file():
        return f"--contacts file not found: {args.contacts}"
    if args.contacts is not None:
        try:
            load_overrides(args.contacts)       # before any pose work
            corrections.load(args.contacts)
        except (ValueError, KeyError, TypeError) as exc:
            return f"--contacts file unreadable: {exc}"
    if args.max_vision_reads is not None and args.max_vision_reads < 0:
        return f"--max-vision-reads must be 0 or more (got {args.max_vision_reads})"
    return None


def cmd_analyze(args) -> int:
    problem = _invalid_args(args)
    if problem:
        print(f"refused: {problem}", file=sys.stderr)
        return REFUSED
    capture = Capture(stroke=args.stroke, view=args.view, hand=args.hand,
                      capture_fps=args.capture_fps)
    try:
        source = open_source(args.clip, capture_fps=args.capture_fps)
    except IngestError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return REFUSED
    if args.start >= source.real_seconds:
        print(f"refused: --start {args.start:g} s is past the end of the clip "
              f"({source.real_seconds:.2f} s)", file=sys.stderr)
        return REFUSED

    kwargs: dict = {}
    if args.backend == "mediapipe" and args.mediapipe_model:
        kwargs["model"] = args.mediapipe_model
    if args.backend == "fake":
        kwargs["hand"] = args.hand
    backend = backends.make(args.backend, **kwargs)
    coarse_fps = min(args.coarse_fps, source.real_fps)
    span = (min(source.real_seconds, args.start + args.trim) if args.trim else
            source.real_seconds) - args.start
    if backend.billable and args.max_billed_frames is None:
        print(f"refused: the {args.backend} backend bills per frame; pass "
              "--max-billed-frames so a run cannot overspend. This span needs about "
              f"{int(span * coarse_fps)} frames for the coarse pass.", file=sys.stderr)
        return REFUSED
    try:
        rubric = load_rubric(args.rubric)
        calibration = load_calibration(args.view, args.hand, args.stroke, rubric,
                                       args.calibration_dir or cfg.CALIBRATION_DIR)
    except (OSError, ValueError, KeyError) as exc:
        print(f"refused: rubric or calibration unreadable: {exc}", file=sys.stderr)
        return REFUSED
    vision_backend = vision.make(args.vision)
    if vision_backend is not None and vision_backend.billable and args.max_vision_reads is None:
        print(f"refused: the {args.vision} vision backend bills per read; pass "
              "--max-vision-reads (each swing needs up to 3).", file=sys.stderr)
        return REFUSED
    try:
        backend.check_ready()           # key, model: fail before any work
        if vision_backend is not None:
            vision_backend.check_ready()
    except Exception as exc:            # noqa: BLE001 (any setup failure ends here)
        print(f"failed: {exc}", file=sys.stderr)
        return FAILED

    output_dir = args.output_dir or cfg.OUTPUT_DIR
    cache_dir = args.cache_dir or cfg.CACHE_DIR
    request = _request(args, kwargs)
    overrides = {"COARSE_FPS": coarse_fps, "CACHE_DIR": cache_dir, "OUTPUT_DIR": output_dir}
    run_dir = new_run_dir(source.path, output_dir=output_dir)
    print(f"run {run_dir.name}")
    print(f"source {source.path.name}: {source.timing.verdict}, "
          f"{source.real_fps:.1f} real fps, {source.real_seconds:.2f} s")

    def finish(status: str, code: int, items, **kw) -> int:
        write_run(run_dir, source=source, capture=capture, status=status, checks=items,
                  request=request, config_overrides=overrides, backend=backend.describe(),
                  budget_limit=args.max_billed_frames, **kw)
        return code

    pre = checks.before_pose(source, capture, start=args.start, duration=args.trim,
                             coarse_fps=args.coarse_fps)
    _print_checks(pre)
    if checks.worst(pre) == "error":
        print(f"refused by input checks; see {run_dir / 'checks.json'}")
        return finish("refused", REFUSED, pre)

    budget = backends.FrameBudget(args.max_billed_frames)
    runner = backends.CachedPose(backend, budget=budget, cache_dir=cache_dir,
                                 reuse=not args.no_reuse)
    try:
        renditions = coarse_renditions(source, fps=coarse_fps, start=args.start,
                                       duration=args.trim, cache_dir=cache_dir)
        n = sum(r.n_frames for r in renditions)
        print(f"coarse pass: {len(renditions)} chunk(s), {n} frames at {coarse_fps:g} fps "
              f"({'billed' if backend.billable else 'local, not billed'})")
        track = runner.run(renditions)
    except backends.BudgetExceeded as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        return finish("budget_exceeded", BUDGET, pre, extra=_partial(exc, budget, runner))
    except IngestError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return finish("refused", REFUSED, pre, extra=_partial(exc, budget, runner))
    except Exception as exc:            # noqa: BLE001 (gateway, model, join: recorded)
        print(f"failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"recorded in {run_dir / 'run.json'}", file=sys.stderr)
        return finish("failed", FAILED, pre, extra=_partial(exc, budget, runner))

    post = checks.after_pose(track)
    _print_checks(post)
    cached = sum(c.cached for c in track.chunks)
    print(f"posed {len(track.persons)} frames; billed {track.billed}; "
          f"{cached}/{len(track.chunks)} chunk(s) from cache")
    if checks.worst(post) == "error":
        print(f"no usable poses; see {run_dir / 'checks.json'}")
        return finish("no_poses", REFUSED, pre + post, track=track)

    # ── M2: candidates, fine windows, events ──────────────────────────────────
    items = pre + post
    try:
        # Retimed clips are skipped: their sound may not follow the picture.
        heard = sound.load(source.path) if source.scale == 1.0 else None
        print("sound: " + ("checking swings against it" if heard is not None
                           else "not usable in this clip, so swings are not checked against it"))
        coarse, candidates, info = pipeline.detect(track, hand=args.hand,
                                                   min_score=args.min_score, sound=heard)
    except SignalError as exc:
        print(f"no swings: {exc}", file=sys.stderr)
        return finish("no_swings", REFUSED, items, track=track, extra={"error": str(exc)})
    counts = {s: sum(c.status == s for c in candidates)
              for s in ("accepted", "uncertain", "rejected")}
    print(f"candidates: {len(candidates)} ({counts['accepted']} accepted, "
          f"{counts['uncertain']} uncertain, {counts['rejected']} rejected); "
          f"threshold {info['threshold']:.2f} torso lengths/s")

    windows, events, tracks = [], {}, {}
    status, code = "swings_done", DONE
    extra: dict = {}
    if not args.coarse_only:
        try:
            windows = pipeline.plan_windows(source, candidates, cache_dir=cache_dir)
            print(f"fine pass: {len(windows)} window(s), "
                  f"{sum(w.rendition.n_frames for w in windows)} frames at full rate")
            events, tracks = pipeline.label_windows(runner, windows, candidates, coarse,
                                                    hand=args.hand, min_score=args.min_score)
        except backends.BudgetExceeded as exc:
            print(f"stopped before the fine pass: {exc}", file=sys.stderr)
            status, code, extra = "budget_exceeded", BUDGET, _partial(exc, budget, runner)
            windows, events, tracks = [], {}, {}    # planned, never posed
        except Exception as exc:        # noqa: BLE001 (gateway, model: recorded)
            print(f"failed in the fine pass: {type(exc).__name__}: {exc}", file=sys.stderr)
            status, code, extra = "failed", FAILED, _partial(exc, budget, runner)
            windows, events, tracks = [], {}, {}
    else:
        status = "candidates_only"

    balls, rackets = _follow(args, windows, events, tracks, cache_dir)
    manual = load_overrides(args.contacts) if args.contacts else []
    fixes = corrections.load(args.contacts)
    if args.contacts:                   # what this run was measured with, whatever happens to it
        (run_dir / "corrections.json").write_bytes(Path(args.contacts).read_bytes())
    found_rackets = dict(rackets)       # as found: the player lays the corrections over them
    assessor = Assessor(
        rubric=rubric, calibration=calibration,
        vision=None if vision_backend is None else vision.CachedVision(
            vision_backend, vision.ReadBudget(args.max_vision_reads), cache_dir),
        view=args.view, stroke=args.stroke, hand=args.hand,
        evidence_dir=None if args.no_render else run_dir)
    try:
        doc, curves = pipeline.finish(candidates, info, events, coarse=coarse,
                                      windows=windows, overrides=manual, tracks=tracks,
                                      hand=args.hand, min_score=args.min_score,
                                      assessor=assessor, balls=balls, rackets=rackets,
                                      corrections=fixes)
    except Exception as exc:            # noqa: BLE001 (assessment must not lose the swings)
        print(f"assessment failed, swings kept without verdicts: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        doc, curves = pipeline.finish(candidates, info, events, coarse=coarse,
                                      windows=windows, overrides=manual, tracks=tracks,
                                      hand=args.hand, min_score=args.min_score,
                                      balls=balls, rackets=rackets, corrections=fixes)
    (run_dir / "swings.json").write_text(json.dumps(doc, indent=2))
    _print_swings(doc)
    if doc["unused_overrides"]:
        print(f"note: {len(doc['unused_overrides'])} manual contact(s) matched no swing: "
              f"{doc['unused_overrides']}")
    fine_billed = budget.billed - track.billed
    a_info = doc.get("assessment") or {}
    finish(status, code, items, track=track,
           extra={**extra, "swings": doc["counts"], "fine_billed_frames": fine_billed,
                  "total_billed_frames": budget.billed,
                  "vision_reads": a_info.get("vision_reads", 0)})
    print(f"billed {budget.billed} frames in total ({fine_billed} in the fine pass)")
    _print_assessment(a_info, calibration)

    # ── M3: videos, contact sheet, report ─────────────────────────────────────
    files: dict = {"clips": {}}
    if not args.no_render:
        try:
            files = _render(run_dir, source, renditions, coarse, doc, windows, tracks,
                            hand=args.hand, fps=coarse_fps, balls=balls, rackets=rackets)
        except Exception as exc:        # noqa: BLE001 (rendering must not lose the run)
            print(f"rendering failed, report has no videos: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
        try:
            files["player"] = _player(run_dir, source, coarse, doc, tracks, start=args.start,
                                      trim=args.trim, hand=args.hand, balls=balls,
                                      rackets=found_rackets, fixes=fixes)
        except Exception as exc:        # noqa: BLE001
            print(f"player not made, use the swing clips instead: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
    run_record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    report_path = report.write(run_dir, run=run_record, doc=doc,
                               curves={i + 1: c for i, c in curves.items()}, files=files)
    print(f"report: {report_path}")
    print(f"wrote {run_dir}")
    if args.open:
        webbrowser.open(report_path.resolve().as_uri())
    return code


def _follow(args, windows, events: dict, tracks: dict, cache_dir) -> tuple[dict, dict]:
    """Ball paths and racket looks by swing, with contacts moved to the ball's (in place).

    Neither may stop a run: whatever fails here, the wrist's estimates still stand.
    """
    balls, rackets = {}, {}
    if not windows or args.backend == "fake":       # fake poses match no real picture
        return balls, rackets
    where = {"hand": args.hand, "cache_dir": cache_dir, "reuse": not args.no_reuse}
    if not args.no_ball:
        try:
            print("following the ball …", flush=True)
            balls = follow.follow_balls(windows, events, tracks, **where)
            follow.time_by_ball(events, tracks, balls, hand=args.hand, min_score=args.min_score)
            seen = sum(b.status == "seen" for b in balls.values())
            print(f"ball: timed {seen} of {len(balls)} hits; the rest use the wrist's estimate")
        except Exception as exc:        # noqa: BLE001
            print(f"ball not followed: {type(exc).__name__}: {exc}", file=sys.stderr)
            balls = {}
    if not args.no_racket:
        try:
            finder = racket.RacketFinder()
            finder.check_ready()
            print("looking for the racket …", flush=True)
            rackets = follow.watch_rackets(windows, events, tracks, finder=finder, **where)
            n = {k: sum(r.status == k for r in rackets.values())
                 for k in (racket.UP, racket.LOW, racket.CANT_TELL)}
            print(f"racket at the top of the backswing: up in {n[racket.UP]}, low in "
                  f"{n[racket.LOW]}, can't tell in {n[racket.CANT_TELL]}")
        except Exception as exc:        # noqa: BLE001
            print(f"racket not looked for: {type(exc).__name__}: {exc}", file=sys.stderr)
            rackets = {}
    return balls, rackets


def _player(run_dir: Path, source, coarse, doc: dict, tracks: dict, *, start: float,
            trim: float | None, hand: str, balls: dict, rackets: dict,
            fixes: corrections.Corrections) -> dict:
    """The report's player: its video is written here, its labels are returned."""
    print("making the player's video …", flush=True)
    video = run_dir / "player.mp4"
    times = player.make_video(source, video, start=start, duration=trim)
    return player.build(times, video=video.name, width=coarse.width, height=coarse.height,
                        coarse=coarse, tracks=tracks, doc=doc, balls=balls, rackets=rackets,
                        hand=hand, brief=report.brief, fixes=fixes)


def _render(run_dir: Path, source, renditions, coarse, doc: dict, windows, tracks: dict, *,
            hand: str, fps: float, balls: dict, rackets: dict) -> dict:
    """Annotated video, per-swing clips and contact sheet; returns their relative paths."""
    files: dict = {"clips": {}}
    video = run_dir / f"{source.path.stem}_annotated.mp4"
    print("rendering the annotated video …")
    if render.annotated_video(renditions, coarse, doc["swings"], video, hand=hand, fps=fps):
        files["annotated"] = video.name
    window_of = {i: w for w in windows for i in w.members}
    sheet_items = []
    for s in doc["swings"]:
        i = s["id"] - 1
        if not s.get("events") or s["candidate"]["status"] == "rejected" or i not in tracks:
            continue
        clip = run_dir / "swings" / f"{s['id']:02d}.mp4"
        if render.swing_clip(window_of[i].rendition, tracks[i], s["events"], clip,
                             swing_id=s["id"], hand=hand, metrics=s.get("metrics"),
                             ball=balls.get(i), racket=rackets.get(i)):
            files["clips"][s["id"]] = f"swings/{clip.name}"
        sheet_items.append({"id": s["id"], "rendition": window_of[i].rendition,
                            "track": tracks[i], "contact": s["events"]["contact"],
                            "guess": render.is_guess(s["events"])})
    print(f"rendered {len(files['clips'])} swing clip(s)")
    sheet = run_dir / "contact_sheet.png"
    if render.contact_sheet(sheet_items, sheet, hand=hand):
        files["contact_sheet"] = sheet.name
    return files


def _print_assessment(info: dict, calibration: dict | None) -> None:
    if not info:
        return
    if calibration is None:
        print(f"technique: no calibration for this setup, so every check is Can't assess "
              f"(rubric {info['rubric']}; see swing label and swing calibrate)")
    else:
        shown = info.get("checks_shown") or []
        print(f"technique: {len(shown)} check(s) calibrated and reliable: "
              f"{', '.join(shown) or 'none'}")
    if info.get("vision"):
        print(f"vision: {info['vision_reads']} read(s) sent, {info['vision_cached']} from cache"
              + (f"; {info['vision_error']}" if info.get("vision_error") else ""))
    for p in info.get("priorities") or []:
        best = (f"best rep #{p['best_rep']}" if p["best_rep"] is not None
                else "no swing meets it yet")
        print(f"  priority: {p['name']} needs work on {p['needs_work']} of {p['assessed']} "
              f"swings (examples #{', #'.join(map(str, p['examples']))}; {best})")


def _print_swings(doc: dict) -> None:
    for s in doc["swings"]:
        cand, ev = s["candidate"], s.get("events")
        when = f"{ev['contact']:.3f}s ({ev['contact_source']})" if ev else f"~{cand['time']:.2f}s"
        why = "; ".join(cand["reasons"] + (ev["flags"] if ev else []))
        print(f"  #{s['id']:<3} {cand['status']:<9} contact {when}"
              + (f"  — {why}" if why else ""))


def _partial(exc: Exception, budget, runner) -> dict:
    """What a stopped run had already done and spent."""
    return {"error": f"{type(exc).__name__}: {exc}",
            "billed_before_stop": budget.billed,
            "chunks_done": [{**c.rendition.describe(), "cached": c.cached, "billed": c.billed}
                            for c in runner.done]}


def cmd_label(args) -> int:
    run_dir = Path(args.run_dir)
    if not (run_dir / "swings.json").is_file():
        print(f"refused: {run_dir / 'swings.json'} not found (run swing analyze first)",
              file=sys.stderr)
        return REFUSED
    page_path, tmpl = labelling.write(run_dir, load_rubric(args.rubric))
    if args.open:
        webbrowser.open(Path(page_path).resolve().as_uri())
    print(f"open {page_path} in a browser, label the swings, and download labels.json")
    print(f"(or fill in {tmpl} by hand)")
    print("if you mark any hits, run the same swing analyze command again with "
          "--contacts labels.json before calibrating")
    return DONE


def cmd_calibrate(args) -> int:
    rubric = load_rubric(args.rubric)
    setup = {"view": args.view, "hand": args.hand, "stroke": args.stroke}
    try:
        train = [ex for run, labels in args.train
                 for ex in calibrate.examples(Path(run), Path(labels), setup=setup, rubric=rubric)]
        heldout = [ex for run, labels in (args.heldout or [])
                   for ex in calibrate.examples(Path(run), Path(labels), setup=setup,
                                                rubric=rubric)]
    except (OSError, ValueError, KeyError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return REFUSED
    overlap = {(e.source, e.contact) for e in train} & {(e.source, e.contact) for e in heldout}
    if overlap:
        print(f"refused: {len(overlap)} swing(s) are in both the training and held-out labels; "
              "held-out swings must be unseen in fitting (AC-10)", file=sys.stderr)
        return REFUSED
    cal = calibrate.calibrate(rubric, train, heldout, setup=setup)
    path = calibrate.write(cal, rubric, args.calibration_dir or cfg.CALIBRATION_DIR)
    print(f"{len(train)} training and {cal['heldout_swings']} held-out labelled swings matched")
    for cid, entry in cal["checks"].items():
        for source in ("geometry", "vision"):
            e = entry.get(source)
            if not e:
                continue
            if e.get("rule") is None and source == "geometry":
                state = e["status"]
            else:
                n, agree = e.get("heldout_n", 0), e.get("heldout_agreement")
                state = (f"{'RELIABLE' if e['reliable'] else 'not shown'}: "
                         + (f"{agree:.0%} on {n} held-out" if agree is not None
                            else "no held-out labels"))
            print(f"  {cid:<22} {source:<8} {state}")
    ac10 = cal["ac10"]
    print(f"AC-10: {ac10['heldout_drives']} held-out drives (needs "
          f"{ac10['min_heldout_drives']}), coach labels: {ac10['coach_labels']}, "
          f"checks shown: {', '.join(ac10['checks_shown']) or 'none'} -> "
          f"{'pass' if ac10['pass'] else 'not met'}")
    print(f"wrote {path}")
    return DONE


def cmd_score(args) -> int:
    if len(args.pairs) % 2:
        print("refused: give run folders and labels files in pairs", file=sys.stderr)
        return USAGE
    clips = []
    for run_dir, labels in zip(args.pairs[::2], args.pairs[1::2], strict=True):
        swings = Path(run_dir) / "swings.json"
        if not swings.is_file():
            print(f"refused: {swings} not found (run swing analyze first)", file=sys.stderr)
            return REFUSED
        clips.append((json.loads(swings.read_text(encoding="utf-8")), load_labels(Path(labels))))
    result = score_clips(clips)
    for ac, key in (("AC-1", "recall"), ("AC-2", "precision"), ("AC-3", "median_abs_error_ms")):
        value = result[ac][key]
        if value is None:
            shown = "n/a"
        elif key == "median_abs_error_ms":
            shown = f"{value:.1f} ms"
        else:
            shown = f"{value:.1%}"
        print(f"{ac} {key}: {shown}  ({'pass' if result[ac]['pass'] else 'FAIL'})")
    signed = result["AC-3"]["median_signed_error_ms"]
    if signed is not None:
        print(f"contact bias (detected minus labelled): {signed:+.1f} ms median")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2))
    return DONE


def cmd_not_yet(milestone: str):
    def run(args) -> int:
        print(f"'swing {args.command}' is not built yet; it arrives in {milestone}.",
              file=sys.stderr)
        return USAGE
    return run


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="swing", description="Squash swing analysis.")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("probe", help="read a clip's clock and refuse ambiguous timing")
    p.add_argument("clip", type=Path)
    p.add_argument("--capture-fps", type=float, help="declare 240 for a retimed export")
    p.set_defaults(func=cmd_probe)

    a = sub.add_parser("analyze", help="ingest, check and pose a practice clip")
    a.add_argument("clip", type=Path)
    a.add_argument("--stroke", required=True, choices=("forehand", "backhand"))
    a.add_argument("--view", required=True, choices=("side", "back"))
    a.add_argument("--hand", required=True, choices=("right", "left"))
    a.add_argument("--capture-fps", type=float, help="declare 240 for a retimed export")
    a.add_argument("--backend", default="mediapipe", choices=("mediapipe", "vlmrun", "fake"),
                   help="mediapipe is free and local (default); vlmrun bills per frame")
    a.add_argument("--max-billed-frames", type=int,
                   help="stop before billing more than this (required for vlmrun)")
    a.add_argument("--coarse-fps", type=float, default=cfg.COARSE_FPS,
                   help=f"coarse-pass rate in real fps (default {cfg.COARSE_FPS:g})")
    a.add_argument("--start", type=float, default=0.0, help="real seconds to skip")
    a.add_argument("--trim", type=float, help="analyze only this many real seconds")
    a.add_argument("--no-reuse", action="store_true", help="ignore cached poses")
    a.add_argument("--mediapipe-model", type=Path, help="path to pose_landmarker_heavy.task")
    a.add_argument("--min-score", type=float, default=cfg.MIN_KEYPOINT_SCORE,
                   help="treat keypoints scored below this as unseen")
    a.add_argument("--contacts", type=Path,
                   help="JSON of manual contact times that replace detected ones (FR-8), "
                        "and corrected labels saved by the report's player")
    a.add_argument("--coarse-only", action="store_true",
                   help="stop after finding candidates (no full-rate windows)")
    a.add_argument("--open", action="store_true", help="open the report in the browser at the end")
    a.add_argument("--no-render", action="store_true",
                   help="skip the videos and contact sheet (report.html is still written)")
    a.add_argument("--no-ball", action="store_true",
                   help="don't follow the ball; time every hit from the wrist")
    a.add_argument("--no-racket", action="store_true",
                   help="don't look for the racket in the backswing")
    a.add_argument("--vision", choices=("none", "typesafe", "fake"), default="none",
                   help="vision reads of the racket on key frames (FR-16; default none)")
    a.add_argument("--max-vision-reads", type=int,
                   help="stop before sending more vision reads than this (required for typesafe)")
    a.add_argument("--rubric", type=Path, default=cfg.RUBRIC, help="the rubric file")
    a.add_argument("--calibration-dir", type=Path,
                   help=f"where calibrations are read (default {cfg.CALIBRATION_DIR})")
    a.add_argument("--output-dir", type=Path,
                   help=f"where run folders go (default {cfg.OUTPUT_DIR})")
    a.add_argument("--cache-dir", type=Path,
                   help=f"renditions and pose cache (default {cfg.CACHE_DIR})")
    a.set_defaults(func=cmd_analyze)

    lb = sub.add_parser("label", help="write a page for labelling a run's swings (FR-17)")
    lb.add_argument("run_dir", type=Path)
    lb.add_argument("--open", action="store_true", help="open the page in the browser")
    lb.add_argument("--rubric", type=Path, default=cfg.RUBRIC)
    lb.set_defaults(func=cmd_label)

    cb = sub.add_parser("calibrate", help="fit the rubric to a coach's labels; check AC-10")
    for flag in ("--view", "--hand", "--stroke"):
        cb.add_argument(flag, required=True,
                        choices={"--view": ("side", "back"), "--hand": ("right", "left"),
                                 "--stroke": ("forehand", "backhand")}[flag])
    cb.add_argument("--train", nargs=2, action="append", required=True,
                    metavar=("RUN_DIR", "LABELS"), help="labelled runs to fit on (repeatable)")
    cb.add_argument("--heldout", nargs=2, action="append", metavar=("RUN_DIR", "LABELS"),
                    help="labelled runs kept out of fitting, for AC-10 (repeatable)")
    cb.add_argument("--rubric", type=Path, default=cfg.RUBRIC)
    cb.add_argument("--calibration-dir", type=Path,
                    help=f"where to write it (default {cfg.CALIBRATION_DIR})")
    cb.set_defaults(func=cmd_calibrate)

    sc = sub.add_parser("score", help="score runs against hand labels (AC-1 to AC-3)")
    sc.add_argument("pairs", nargs="+", metavar="RUN_DIR LABELS",
                    help="one or more run folders, each followed by its labels JSON")
    sc.add_argument("--out", type=Path, help="write the score JSON here")
    sc.set_defaults(func=cmd_score)

    for name, ms in (("baseline", "M5"), ("compare", "M5"), ("history", "M5")):
        s = sub.add_parser(name, help=f"arrives in {ms}")
        s.add_argument("rest", nargs="*")
        s.set_defaults(func=cmd_not_yet(ms))
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
