"""Strict, versioned, local-only JSON. Save with a same-directory atomic rename."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path


def real(v, name="number", low=-1e100, high=1e100):
    if (
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not math.isfinite(v)
        or not low <= v <= high
    ):
        raise ValueError(f"{name} must be finite in [{low}, {high}]")
    return float(v)


def whole(v, name="count", low=0, high=10**12):
    if type(v) is not int or not low <= v <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return v


def label(v, name="label"):
    if not isinstance(v, str) or not v.strip() or len(v) > 200 or not v.isprintable():
        raise ValueError(f"Invalid {name}. Use a short nonempty printable identifier.")
    return v


def strict(obj, keys):
    if type(obj) is not dict or set(obj) != set(keys):
        raise ValueError("Expected exactly these fields: " + ", ".join(sorted(keys)))
    return obj


def _unique(pairs):
    parsed = dict(pairs)
    if len(parsed) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return parsed


def _nonfinite(value):
    raise ValueError(f"Invalid JSON number {value}")


def read(path):
    path = Path(path)
    if path.stat().st_size > 64_000_000:
        raise ValueError("Use a compact aggregate or split the log (64 MB limit)")
    return json.loads(
        path.read_text(encoding="utf8"), object_pairs_hook=_unique, parse_constant=_nonfinite
    )


def fingerprint(obj):
    blob = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def write(path, doc, *, replace=False):
    payload = json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return write_text(path, payload, replace=replace)


def write_text(path, payload, *, replace=False):
    """Publish a complete UTF-8 artifact without an observable partial file."""
    path = Path(path)
    if path.is_symlink():
        raise FileExistsError(f"Refusing to replace a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, encoding="utf8", newline="\n", delete=False
        ) as stream:
            tmp = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return path
