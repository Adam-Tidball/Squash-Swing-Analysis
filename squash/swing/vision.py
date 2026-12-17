"""Vision-model checks on key frames (FR-16), behind one interface.

The rubric's vision questions are fixed-choice (TypeSafe System One, the
deadlift demo's pattern): the answer is one of the rubric's labels, with a
probability per label, never free text. Each key frame (backswing top,
contact, finish) is cropped to the player and sent once with every question
that frame carries. Reads are cached on the image bytes, the model and the
exact questions, so a re-run pays nothing, and a read budget is checked for
the whole run before the first read is sent (as the pose budget is).
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from PIL import Image

from . import config as cfg

VIEW_WORDS = {"side": "side", "back": "behind-the-player"}


class VisionBudgetExceeded(RuntimeError):
    pass


def state_for(view: str, stroke: str) -> str:
    return (f"A {VIEW_WORDS.get(view, view)} view of a squash player hitting a {stroke} "
            "drive during solo practice.")


def questions_for(rubric, frame: str) -> dict[str, dict]:
    """The rubric's questions asked of one key frame: ``{check id: {question, labels}}``."""
    return {c["id"]: {"question": c["vision"]["question"],
                      "labels": {k: v["meaning"] for k, v in c["vision"]["labels"].items()}}
            for c in rubric.checks if c.get("vision") and c["vision"]["frame"] == frame}


class VisionBackend(Protocol):
    name: str
    billable: bool

    def describe(self) -> dict: ...

    def check_ready(self) -> None: ...

    def ask(self, image_jpeg: bytes, questions: dict[str, dict], state: str) -> dict:
        """``{check id: {"choice", "probabilities"}}`` or ``{check id: {"error"}}``."""


@dataclass
class ReadBudget:
    limit: int | None = None
    sent: int = 0

    def check_total(self, n: int) -> None:
        if self.limit is not None and self.sent + n > self.limit:
            raise VisionBudgetExceeded(
                f"this run needs {n} vision reads, over --max-vision-reads {self.limit}. "
                "Nothing was sent.")

    def charge(self, n: int = 1) -> None:
        self.check_total(n)
        self.sent += n


@dataclass
class CachedVision:
    backend: VisionBackend
    budget: ReadBudget = field(default_factory=ReadBudget)
    cache_dir: Path = cfg.CACHE_DIR

    def _path(self, image: bytes, questions: dict, state: str) -> Path:
        key = json.dumps({"backend": self.backend.describe(), "state": state,
                          "questions": questions}, sort_keys=True).encode()
        digest = hashlib.sha256(key + image).hexdigest()[:16]
        return Path(self.cache_dir) / "vision" / f"read.{digest}.json"

    def plan(self, requests: list[tuple[bytes, dict, str]]) -> int:
        n = sum(1 for img, q, s in requests if q and not self._path(img, q, s).is_file())
        if self.backend.billable:
            self.budget.check_total(n)
        return n

    def ask(self, image: bytes, questions: dict, state: str) -> tuple[dict, bool]:
        """Answers, and whether they came from the cache."""
        if not questions:
            return {}, True
        path = self._path(image, questions, state)
        if path.is_file():
            return json.loads(path.read_text())["answers"], True
        if self.backend.billable:
            self.budget.charge()
        answers = self.backend.ask(image, questions, state)
        if not any("error" in a for a in answers.values()):     # errors are retried next run
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"backend": self.backend.describe(), "answers": answers}))
        return answers, False


def jpeg(img: Image.Image, *, long_edge: int = 1024, quality: int = 90) -> bytes:
    scale = long_edge / max(img.size)
    if scale < 1:
        img = img.resize((int(img.width * scale), int(img.height * scale)))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


# ── backends ─────────────────────────────────────────────────────────────────
class FakeVision:
    """Fixed answers, for tests: ``answers = {check id: (label, probability)}``."""

    name = "fake"

    def __init__(self, answers: dict[str, tuple[str, float]] | None = None, *,
                 billable: bool = False):
        self.answers = answers or {}
        self.billable = billable
        self.calls = 0

    def describe(self) -> dict:
        return {"backend": self.name, "answers": {k: list(v) for k, v in self.answers.items()}}

    def check_ready(self) -> None:
        pass

    def ask(self, image_jpeg: bytes, questions: dict, state: str) -> dict:
        self.calls += 1
        out = {}
        for cid, q in questions.items():
            label, prob = self.answers.get(cid, ("cannot_tell", 0.9))
            rest = (1 - prob) / max(1, len(q["labels"]) - 1)
            out[cid] = {"choice": label,
                        "probabilities": {k: (prob if k == label else rest) for k in q["labels"]}}
        return out


class TypeSafeVision:
    """TypeSafe System One on the VLM Run Gateway (deadlift demo's pattern).

    Untested against the live gateway from this project's sandbox: M0 checks
    whether its reads of racket position and face are usable at all.
    """

    name = "typesafe"
    billable = True

    def __init__(self, *, model: str = cfg.VISION_MODEL, base_url: str = cfg.TYPESAFE_BASE_URL):
        self.model, self.base_url = model, base_url
        self._key = None

    def describe(self) -> dict:
        return {"backend": self.name, "model": self.model}

    def check_ready(self) -> None:
        try:
            import typesafe_sdk  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("the typesafe vision backend needs typesafe-sdk "
                               "(pip install 'squash-swing[m0]')") from exc
        from .upstream.env import load_api_key
        try:
            self._key, _ = load_api_key(cfg.SQUASH_DIR)
        except RuntimeError as exc:
            raise RuntimeError("no VLMRUN_API_KEY for vision reads") from exc

    def ask(self, image_jpeg: bytes, questions: dict, state: str) -> dict:
        import base64

        from typesafe_sdk import AsyncTypeSafeClient, Choice, RetryPolicy, TypeSafeError

        if self._key is None:
            self.check_ready()
        url = "data:image/jpeg;base64," + base64.b64encode(image_jpeg).decode()
        wanted = {cid: Choice(instructions=q["question"], criteria=q["labels"])
                  for cid, q in questions.items()}

        async def run():
            async with AsyncTypeSafeClient(api_key=self._key, base_url=self.base_url,
                                           model=self.model, timeout=60.0,
                                           retry=RetryPolicy(max_retries=2)) as client:
                return await client.system_one(state, wanted, extra_body={"content": [
                    {"type": "image_url", "image_url": {"url": url, "detail": "high"}}]})
        try:
            r = asyncio.run(run())
        except TypeSafeError as exc:
            msg = str(exc).splitlines()[0][:200]
            return {cid: {"error": msg} for cid in questions}
        return {cid: {"choice": a.choice, "probabilities": dict(a.probabilities)}
                for cid, a in r.answers.items()}


def make(name: str, **kw) -> VisionBackend | None:
    if name == "none":
        return None
    if name == "typesafe":
        return TypeSafeVision(**kw)
    if name == "fake":
        return FakeVision(**kw)
    raise ValueError(f"unknown vision backend {name!r}: none, typesafe or fake")
