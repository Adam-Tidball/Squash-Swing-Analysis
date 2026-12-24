"""Fetch a model file once, and keep it only if its hash is right."""

from __future__ import annotations

import hashlib
from pathlib import Path


def fetch(url: str, sha256: str, path: Path, *, what: str, size: str) -> None:
    import httpx            # brings its own certificates, unlike urllib on a Mac

    print(f"downloading the {what} ({size}, first run only) …", flush=True)
    try:
        r = httpx.get(url, timeout=300, follow_redirects=True)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"could not download the {what} ({type(exc).__name__}). Check the internet "
            f"connection, or save {url} as {path}") from exc
    if hashlib.sha256(r.content).hexdigest() != sha256:
        raise RuntimeError(f"the downloaded {what} is damaged or has changed; try again")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(r.content)
    tmp.replace(path)
