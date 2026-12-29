"""Prepare causal *launch window* counts, including unpaired and empty windows.

Raw CSV format: time_ms,side,class (A or B and an integer class 0..2). Times
refer to arrivals. The launch decision is taken at a window boundary. Service
duration and the remote present are NEVER forecast features.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from math import ceil

DAY = 86_400_000
DEFAULT = dict(frame_ms=100, delay_ms=230, deadline_ms=4)


def read_custom(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        yield from parse_custom(f)


def parse_custom(f):
    data = csv.DictReader(f)
    if data.fieldnames != ["time_ms", "side", "class"]:
        raise ValueError("expected time_ms,side,class")
    for line, r in enumerate(data, 2):
        try:
            side = ("A", "B").index(r["side"])
            if r["class"] not in ("0", "1", "2") or not re.fullmatch(
                r"(?:0|[1-9][0-9]*)(?:\.[0-9]{1,3})?", r["time_ms"]
            ):
                raise ValueError
            label = int(r["class"])
            t = Decimal(r["time_ms"])
            if None in r or not 0 <= label < 3 or not t.is_finite() or t < 0 or t > 10**12:
                raise ValueError
            yield int(t * 1000), side, label
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise ValueError(f"invalid row {line}") from exc


def azure(path):
    """Original Azure Functions 2021 schema, measured in seconds.

    Replay the provided (modified by Microsoft) timestamps. Numeric identifiers
    are assigned to two synthetic ingresses and three synthetic traffic classes.
    Recover arrivals from reported completion minus duration before bucketing.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        if next(rows) != ["app", "func", "end_timestamp", "duration"]:
            raise ValueError("wrong Azure source header")
        for app, func, end, duration in rows:
            t = (Decimal(end) - Decimal(duration)) * 1000000
            if t < 0 or Decimal(duration) < 0:
                raise ValueError("negative time")
            yield int(t), int(app[:8], 16) % 2, int(func[:8], 16) % 3


def prepare(
    events, *, frame_ms=100, delay_ms=230, deadline_ms=4, blocks=7, span_ms=None, include_pairs=False
):
    """Aggregate without storing empty windows individually.

    One descriptor launches all local arrivals from a frame. The oldest call
    determines its class. Ties resolve by file order. One free branch at every
    unpaired launch. A collision costs one descriptor, regardless of batch size.
    """
    if not all(type(t) is int and 0 < t <= 10**8 for t in (frame_ms, delay_ms, deadline_ms, blocks)):
        raise ValueError("positive integer frame, delay, deadline and block count required")
    if not 3 <= blocks <= 128 or deadline_ms > frame_ms:
        raise ValueError("need 3 to 128 blocks and a deadline inside a frame")
    width = frame_ms * 1000
    lag = ceil(delay_ms / frame_ms)
    windows = {}
    count = 0
    for t, side, x in events:
        if not (type(t) is int and t >= 0 and side in (0, 1) and 0 <= x <= 2):
            raise ValueError("invalid event")
        tick = t // width
        key = 2 * tick + side
        if key not in windows or windows[key][0] > t:
            windows[key] = (t, x)
        count += 1
    if not count:
        raise ValueError("empty trace")
    origin = 0 if span_ms is not None else min(windows) // 2
    stop = ceil(span_ms / frame_ms) if span_ms is not None else max(windows) // 2 + 1
    if max(windows) // 2 >= stop or stop - origin < blocks:
        raise ValueError("span too short")

    # Public code for a delayed pair of classes. Three stands for no launch.
    def code(t):
        return 4 * windows.get(2 * t, (0, 3))[1] + windows.get(2 * t + 1, (0, 3))[1]

    n = stop - origin

    def block(t):
        return (t - origin) * blocks // n

    pairs = []
    hist = [Counter() for _ in range(blocks)]
    for i, h in enumerate(hist):
        h[15, 6, 6] = (n * (i + 1) + blocks - 1) // blocks - (n * i + blocks - 1) // blocks
    # Visit exactly the frames with a current or a delayed announcement.
    for key in windows:
        tick, side = divmod(key, 2)
        if side and key - 1 in windows:
            continue
        for t in (tick, tick + lag):
            if t >= stop or (t != tick and (2 * t in windows or 2 * t + 1 in windows)):
                continue
            h = hist[block(t)]
            h[15, 6, 6] -= 1
            a, b = divmod(code(t), 4)
            # The local previous busy bit stays private. No outstanding queue is shared.
            u = 2 * a + int(2 * t - 2 in windows) if a < 3 else 6
            v = 2 * b + int(2 * t - 1 in windows) if b < 3 else 6
            public = code(t - lag)
            h[public, u, v] += 1
            if include_pairs and max(u, v) < 6:
                pairs.append([t - origin, public, u, v])
    data = [[[g, i, j, w] for (g, i, j), w in sorted(h.items()) if w] for h in hist]
    result = dict(
        format="blackout.windows/1",
        frame_ms=frame_ms,
        delay_ms=delay_ms,
        deadline_ms=deadline_ms,
        lag=lag,
        events=count,
        windows=n,
        bundles=len(windows),
        blocks=data,
    )
    validate(result)
    if include_pairs:
        result["pairs"] = sorted(pairs)
    return result


def validate(t):
    if t.get("format") != "blackout.windows/1" or not 3 <= len(t["blocks"]) <= 128:
        raise ValueError("unknown or incomplete trace")
    for k in ("frame_ms", "delay_ms", "deadline_ms", "lag", "events", "windows", "bundles"):
        if type(t[k]) is not int or not 0 < t[k] < 10**15:
            raise ValueError(f"invalid {k}")
    if t["deadline_ms"] > t["frame_ms"] or t["lag"] != ceil(t["delay_ms"] / t["frame_ms"]):
        raise ValueError("timing mismatch")
    w = b = 0
    for block in t["blocks"]:
        if not block:
            raise ValueError("missing block")
        seen = set()
        for g, x, y, c in block:
            if not (
                all(type(i) is int for i in (g, x, y, c))
                and 0 <= g < 16
                and 0 <= x <= 6
                and 0 <= y <= 6
                and c > 0
                and (g, x, y) not in seen
            ):
                raise ValueError("invalid count cell")
            seen.add((g, x, y))
            w += c
            b += c * ((x != 6) + (y != 6))
    if w != t["windows"] or b != t["bundles"] or b > t["events"]:
        raise ValueError("trace totals do not reconcile")
