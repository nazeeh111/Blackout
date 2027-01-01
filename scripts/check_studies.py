"""Reconstruct benchmark arithmetic with the standard library. Never trains a model."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import runpy
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean, median, stdev

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TOL = 1e-9
ACCESS = "replay refined refit split pauli grouped rotated rotated_y restart restart_y".split()
DECISION = "fixed envelope width specialist".split()
STRATA = "fixed prior stratified neyman paired".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b, tolerance=TOL):
    require(abs(a - b) <= tolerance, f"Different numerical values {a} versus {b}")


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf8"))


def reference():
    """Recheck the physical hard pairs, test power and exclusion of N-1."""
    check = runpy.run_path(str(ROOT / "src/blackout/audit.py"))["check"]
    docs = read("prices")
    limits = {}
    for key, expected in dict(ideal=307, tv=853, noise=None, restricted=None).items():
        doc = docs[key]
        summary = check(doc)
        require(
            summary["shots"] == expected and summary["status"] == ("minimum" if expected else "blind"),
            "one-qubit price",
        )
        require(
            dict(doc["comparison"]["question"]["terms"]) == {"X0": 0.4, "Z0": 0.6}, "one-qubit gain"
        )
        require(doc["gain"] == 0.2 and doc["alpha"] == 0.0125 and doc["miss"] == 0.1, "one-qubit risks")
    for eta in (0.01, 0.02, 0.04):
        doc = docs[str(eta)]
        summary = check(doc)
        q = doc["comparison"]["question"]
        require(summary["status"] == "minimum" and summary["affordable"], "missing uniform minimum")
        require(
            dict(q["terms"]) == {"X0 X1": 0.5, "Z0 Z1": -0.5, "Y0 Y1 Z2": eta},
            "incorrect signed objective",
        )
        require(
            doc["gain"] == eta / 2
            and doc["alpha"] == 0.025
            and doc["miss"] == 0.1
            and doc["allowed"] is None
            and q["offset"] == q["margin"] == q["approximation"] == 0,
            "price conditions",
        )
        limits[eta] = summary["shots"]
    return limits


def forte():
    data = read("forte")
    require(
        data["format"] == "blackout.forte/1"
        and data["archive_sha256"]
        == "ebaa8563ed37a71e17c36bd72dcae6ab25bce65d8af0ff36f3d9f9f17d9c3474",
        "Forte revision",
    )
    rows = data["records"]
    require(
        data["original_attempts"] == 645000
        and data["original_records"] == 258
        and data["excluded_below_ten"] == 99
        and len(rows) == len({r["row"] for r in rows}) == 159,
        "Forte coverage",
    )
    require(
        [data[k] for k in ("pilot", "audit", "cap", "chunk", "width", "alpha")]
        == [200, 1100, 1200, 50, 0.2, 0.05],
        "Forte protocol",
    )
    parts = {"all": [], "pe": [], "qft": [], "hsim": []}
    for r in rows:
        w, mask = r["wires"], r["mask"]
        require(
            0 <= r["row"] < 258 and 10 <= w <= 30 and len(mask) == w and set(mask) <= set("01"), "mask"
        )
        d = sum(x != y for x, y in itertools.pairwise(mask))
        require(d == r["reversed"], "changed edges")
        for k, n in (("audit_change", d), ("alternating_change", w - 1)):
            x = r[k]
            require(type(x) is int and abs(x) <= 1100 * n and (x + 1100 * n) % 2 == 0, "audit sum")
        for v in r["methods"].values():
            require(0 <= v["attempts"] <= 1200 and v["attempts"] % 50 == 0, "unpaid attempts")
            lo, hi = v["lower"], v["upper"]
            require(
                -1 - TOL <= lo <= hi <= 1 + TOL
                and v["accept"] == (lo > 0)
                and v["passed"] == (hi - lo <= 0.2 + 1.1e-9),
                "reported decision",
            )
        parts["all"].append(r)
        parts[r["family"]].append(r)

    def scores(group, key):
        return [v[key] / (1100 * (v["wires"] - 1)) for v in group]

    require(parts.keys() == data["groups"].keys(), "missing Forte group")
    for group, items in parts.items():
        metrics = data["groups"][group]
        require(metrics["records"] == len(items), "group count")
        y = scores(items, "audit_change")
        close(metrics["mean_gain"], fmean(y), 5.1e-8)
        close(metrics["alternating"], fmean(scores(items, "alternating_change")), 5.1e-8)
        for m in ("fixed", "dedicated", "lab"):
            trials = [r["methods"][m] for r in items]
            summary = metrics[m]
            attempts = sum(v["attempts"] for v in trials)
            require(
                attempts == summary["comparison"] and summary["total"] == attempts + len(items) * 1300,
                "Forte accounting",
            )
            require(
                summary["reads"]
                == sum((1 if m == "fixed" else v["attempts"] // 50) for v in trials if v["attempts"]),
                "prefix count",
            )
            require(summary["failed"] == sum(not v["passed"] for v in trials), "failures")
            require(summary["deployed"] == sum(v["accept"] for v in trials), "deployment count")
            require(
                summary["negative_audits"]
                == sum(v["accept"] and z < 0 for z, v in zip(y, trials, strict=True)),
                "adverse outcomes",
            )
            close(
                summary["deployed_gain"],
                fmean(z * v["accept"] for z, v in zip(y, trials, strict=True)),
                5.1e-8,
            )
            close(
                summary["held_out_mae"],
                fmean(abs(z - (v["lower"] + v["upper"]) / 2) for z, v in zip(y, trials, strict=True)),
                5.1e-8,
            )
    return data["groups"]


BITS = tuple(itertools.product((0, 1), repeat=2))


@lru_cache(maxsize=64)
def oracle(family, positive, first):
    """Exhaust all binary classical encoders and decoders. Use the exact Bloch lengths."""
    prob = {"rotated": (0.275, 0.225, 0.24, 0.26), "biased": (0.45, 0.05, 0.05, 0.45)}.get(
        family, (0.25,) * 4
    )
    rules = tuple(itertools.product((0, 1), repeat=4))
    best = max(
        sum(
            p * (first * (a == g[f[k]]) + (1 - first) * (b == g[2 + f[k]]))
            for k, ((a, b), p) in enumerate(zip(BITS, prob, strict=True))
        )
        for f in rules
        for g in rules
    )
    d = prob[0] + prob[3] - prob[1] - prob[2]
    scale = 0.996 * {"weak": 0.1, "biased": 0.55}.get(family, 0.995)
    angle = math.pi * 0.25 * (1.04 if positive else 0.96)
    u, v = math.cos(angle), math.sin(angle)
    left = max(abs(prob[0] + prob[1] - prob[2] - prob[3]), scale * math.hypot(u, v * d))
    right = max(abs(prob[0] + prob[2] - prob[1] - prob[3]), scale * math.hypot(v, u * d))
    return prob, best, 0.5 + 0.5 * (first * left + (1 - first) * right)


def actual_bit(doc, prob, p):
    sent, parity = int(doc["send"]), int(doc["parity"])
    require(sent in (0, 1) and parity in (0, 1) and doc["guess"] in ("", "0", "1"), "classical code")
    chance = 0.0
    for pair, weight in zip(BITS, prob, strict=True):
        for coin in (0, 1):
            guess = int(doc["guess"]) if doc["guess"] else coin
            response = guess ^ (parity * pair[sent])
            chance += weight * 0.5 * (pair[1 - sent] == response)
    return p + (1 - p) * chance if sent == 0 else 1 - p + p * chance


def access_bill(method, n, calls, unresolved):
    """Derive calls from the actual pilot and all complete looks."""
    if method in ("replay", "refined", "refit"):
        return 1024 <= n <= 13312 and n % 128 == 0 and calls == 3 + (n - 1024) // 128
    if method == "pauli":
        return (
            1024 <= n <= 13312
            and n % 1024 == 0
            and calls == 2 + n // 1024
            and (not unresolved or n == 13312)
        )
    if method == "split" and n == 1024:
        return calls == 3 and not unresolved
    runs = 3 if method.startswith("restart") else 1
    grouped = method in ("split", "grouped")
    pilot = int(grouped or method.endswith("_y"))
    width = 3 if grouped else 2
    base = 1024 + 512 * pilot
    jobs = calls - 2 - runs * (1 + pilot)
    rounds, remainder = divmod(jobs, width)
    full = (13312 - base) // (128 * width)
    # Each unresolved restart must have exhausted all complete looks.
    unfinished = unresolved if runs == 3 else int(unresolved > 0)
    return (
        remainder == 0
        and runs + unfinished * (full - 1) <= rounds <= runs * full
        and n == runs * base + 128 * jobs
    )


def access():
    allrows = defaultdict(list)
    with (RESULTS / "access.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            allrows[int(r["seed"]), r["method"]].append(r)
    keys = set(itertools.product(range(790100, 790148), ACCESS))
    require(set(allrows) == keys, "missing access trial")
    profiles = {}
    for seed, method in sorted(keys):
        i = seed - 790100
        rows = allrows[seed, method]
        m = 8 * (1 + i % 2)
        family = "planar" if i < 24 else "rotated" if i < 36 else "weak" if i < 42 else "biased"
        charges = {tuple(map(int, (r["training"], r["calls"], r["audit_hits"]))) for r in rows}
        require(len(charges) == 1, "split billing")
        n, calls, hits = charges.pop()
        require(
            0 <= hits <= 2048 * m
            and access_bill(method, n, calls, sum(x["status"] == "unresolved" for x in rows)),
            "invalid access bill",
        )
        require([float(v["first"]) for v in rows] == [0.5, 0.03, 0.97], "changed task")
        scores = []
        choices = []
        errors = misses = 0
        for r in rows:
            require(int(r["sensors"]) == m and r["family"] == family, "population changed")
            p = float(r["first"])
            prob, cl, quantum = oracle(family, i % 4 < 2, p)
            bit = actual_bit(r, prob, p)
            close(float(r["bit"]), bit)
            close(float(r["qubit"]), quantum)
            close(float(r["classical"]), cl)
            lo, hi, left, right, cap, x = [
                float(r[k]) for k in ("lo", "hi", "cl", "cu", "ceiling", "trained")
            ]
            require(
                0 <= lo <= hi <= 1
                and 0 <= left <= right <= 1
                and 0 <= cap <= 1
                and 0 <= x <= quantum + TOL,
                "accuracy range",
            )
            answer = (
                "qubit" if lo > right + 1e-12 else "classical" if cap < left - 1e-12 else "unresolved"
            )
            require(r["status"] == answer, "inconsistent resource choice")
            bad = (answer == "qubit" and x <= cl) or (answer == "classical" and bit < quantum - TOL)
            miss = (
                x < lo - TOL
                or x > hi + TOL
                or cl < left - TOL
                or cl > right + TOL
                or bit < left - TOL
                or quantum > cap + TOL
            )
            require(int(r["wrong"]) == bad and int(r["miscovered"]) == miss, "altered error indicator")
            errors += bad
            misses += miss
            choices.append(answer)
            if answer != "unresolved":
                scores.append(bit if answer == "classical" else x)
        profiles[seed, method] = dict(
            family=family,
            n=n,
            calls=calls,
            accuracy=hits / (m * 2048),
            solved=len(scores) == 3,
            scores=scores,
            choices=choices,
            errors=errors,
            misses=misses,
        )

    for s in range(790100, 790148):
        base, adjusted = profiles[s, "replay"], profiles[s, "refined"]
        for item in ("n", "calls"):
            require(base[item] == adjusted[item], "extra measurement in offline refinement")
        require(
            all(
                x == "unresolved" or x == y
                for x, y in zip(base["choices"], adjusted["choices"], strict=True)
            ),
            "lost a required decision",
        )

    def results(subset):
        metrics = {}
        for method in ACCESS:
            rows = [profiles[s, method] for s in subset]
            losses = [
                profiles[s, "replay"]["accuracy"] - profiles[s, method]["accuracy"] for s in subset
            ]
            adjusted = [
                profiles[s, "refined"]["accuracy"] - profiles[s, method]["accuracy"] for s in subset
            ]
            changed = fmean(adjusted)
            error = 1.96 * stdev(adjusted) / math.sqrt(len(rows))
            selected = [x for r in rows for x in r["scores"]]
            diff = fmean(losses)
            half = 1.96 * stdev(losses) / math.sqrt(len(rows))
            metrics[method] = dict(
                complete=sum(r["solved"] for r in rows),
                shots=fmean(r["n"] for r in rows),
                all_cost=fmean(r["n"] + 2048 for r in rows),
                calls=fmean(r["calls"] for r in rows),
                within_cap=sum(r["solved"] and r["n"] <= 13312 for r in rows),
                plus_calibration=fmean(r["n"] + 2048 + 8 * r["calls"] for r in rows),
                accuracy=fmean(r["accuracy"] for r in rows),
                paired=[diff, diff - half, diff + half],
                paired_refined=[changed, changed - error, changed + error],
                achieved=fmean(selected) if selected else None,
                choices=Counter(x for r in rows for x in r["choices"]),
                wrong=sum(r["errors"] for r in rows),
                miscovered=sum(r["misses"] for r in rows),
            )
        return metrics

    return {
        g: results(
            [s for s in range(790100, 790148) if g == "all" or profiles[s, "replay"]["family"] == g]
        )
        for g in ("all", "planar", "rotated", "biased", "weak")
    }


def circuit_bill(method, terms, n, calls, bill):
    """Rebuild the shot and job totals with the declared acquisition stages."""
    if (
        method not in DECISION + STRATA
        or terms not in (3, 5)
        or type(n) is not int
        or not 0 <= n <= 1_000_048
        or type(calls) is not int
        or type(bill) is not dict
        or set(bill) != {"screen_jobs", "blocks", "allocation", "terminal"}
    ):
        return False
    early, blocks, allocation, terminal = (
        bill[k] for k in ("screen_jobs", "blocks", "allocation", "terminal")
    )
    if (
        type(early) is not int
        or not 0 <= early <= (64 if terms == 3 else 0)
        or type(blocks) is not int
        or not 0 <= blocks <= 64
        or type(allocation) is not list
        or len(allocation) != (terms if blocks else 0)
        or type(terminal) is not list
        or len(terminal) > terms
        or any(type(x) is not int or x <= 0 for x in allocation + terminal)
    ):
        return False
    if method == "fixed" and (not terminal or early or blocks):
        return False
    if blocks:
        if method == "paired":
            if allocation != [2048 // terms] * terms:
                return False
        elif method not in ("stratified", "neyman") or sum(allocation) != 2048:
            return False
    if method == "paired" or (terms == 5 and method in ("stratified", "neyman")):
        if (not blocks and not early) or (terminal and blocks != 64):
            return False
    if terms == 5 and method == "prior" and not terminal:
        return False
    pilots = 0 if method == "fixed" else 2
    return n == pilots * 24 + early * 64 + blocks * sum(allocation) + sum(
        terminal
    ) and calls == terms + pilots + early + blocks * len(allocation) + len(terminal)


def decisions(dataset, limits):
    data = read(dataset)
    more = dataset == "stratified"
    methods = STRATA if more else DECISION
    start, count = (921400, 48) if more else (845300, 36)
    rows = data["records"]
    require(
        data["format"] == "blackout." + ("stratified-study" if more else "decision") + "/1"
        and data["level"] == 0.025
        and data["pilot"] == 48
        and len(rows) == count,
        "experimental design",
    )
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        j = i % (16 if more else 12)
        scale = (0.01, 0.02, 0.04)[i // (16 if more else 12)]
        if more:
            expected = "aligned" if j < 4 else "defects" if j < 8 else "incompatible"
            sign = 0 if j == 1 or j >= 12 else -1 if j == 2 else 1
            close(r["defect"], 0.0 if j < 4 else (0.005, 0.01, 0.02, 0.04)[j % 4])
        else:
            expected = (
                "aligned" if j < 4 else "boundary" if j < 6 else "reverse" if j < 8 else "defects"
            )
            sign = {"boundary": 0, "reverse": -1}.get(expected, 1)
        terms = 5 if expected == "incompatible" else 3
        audit = r["audit_shots"] if more else data["audit"]
        require(
            r["seed"] == start + i
            and r["eta"] == scale
            and r["family"] == expected
            and r["gain"] == sign * scale / 2
            and audit == terms * 512
            and abs(r["audit"]) <= 1 + scale
            and set(r["methods"]) == set(methods),
            "changed trial family, effect or audit",
        )
        for method, col in r["methods"].items():
            choices = ("hold", "approve")
            if method not in ("fixed", "paired", "specialist"):
                choices += ("conflict", "unchecked", "unresolved")
            require(
                type(col["training"]) is type(col["calls"]) is int and col["verdict"] in choices,
                "invalid circuit decision",
            )
            if not more:
                flag = col["test_without_approval_interval"]
                require(
                    type(flag) is bool
                    and (not flag or method in ("fixed", "specialist") and col["verdict"] == "approve"),
                    "unreported deployment mismatch",
                )
            if method == "fixed":
                require(
                    col["training"] == limits[scale] and terms < col["calls"] <= terms * 2,
                    "fixed budget differs",
                )
            require(
                circuit_bill(method, terms, col["training"], col["calls"], col.get("bill")),
                "inconsistent circuit jobs",
            )
        for g in ("all", expected, str(scale), f"{expected}-{scale}"):
            groups[g].append((r, audit))
    results = {}
    for name, items in groups.items():
        results[name] = {}
        for method in methods:
            cases = [(r["methods"][method], r, n) for r, n in items]
            results[name][method] = dict(
                trials=len(cases),
                shots=fmean(e["training"] for e, _, _ in cases),
                all_cost=fmean(e["training"] + n for e, _, n in cases),
                calls=fmean(e["calls"] for e, _, _ in cases),
                plus_calibration=fmean(e["training"] + n + 8 * e["calls"] for e, _, n in cases),
                approved=sum(e["verdict"] == "approve" for e, _, _ in cases),
                false_positive=sum(e["verdict"] == "approve" and r["gain"] <= 0 for e, r, _ in cases),
                missed=sum(e["verdict"] != "approve" and r["gain"] > 0 for e, r, _ in cases),
                unresolved=sum(e["verdict"] not in ("approve", "hold") for e, _, _ in cases),
                mismatch=sum(e.get("test_without_approval_interval", False) for e, _, _ in cases),
                selected_gain=fmean((e["verdict"] == "approve") * r["audit"] for e, r, _ in cases),
            )
    if more:
        delta = [
            r["methods"]["paired"]["training"] - r["methods"]["stratified"]["training"] for r in rows
        ]
        fallback = [
            i for i, r in enumerate(rows) if r["methods"]["paired"]["training"] > 48 + 4096 + 131072
        ]
        results["paired_differences"] = dict(
            cheaper=sum(d > 0 for d in delta),
            tied=delta.count(0),
            dearer=sum(d < 0 for d in delta),
            median=median(delta),
            fallbacks=[rows[i]["seed"] for i in fallback],
            fallback_share=sum(delta[i] for i in fallback) / sum(delta) if sum(delta) else None,
        )
    return results


def phoenix():
    doc = read("phoenix")
    pair, d = doc["pair"], doc["teleportation"]
    require(
        doc["format"] == "blackout.phoenix/1"
        and (d["training_source"], d["test_source"], pair["source"])
        == (
            "ibm_phoenix-dbkcb6gnceqs73aljkfg",
            "ibm_phoenix-dbkcg0t6p51s73cmc3vg",
            "ibm_phoenix-dbl92nl8mdtc73d5mqmg",
        ),
        "Phoenix provenance",
    )
    require(
        (d["training_shots"], d["audit_shots"], pair["archive"], pair["additional"])
        == (6144, 24576, 36864, 0)
        and d["alpha"] == 0.05,
        "archive accounting",
    )
    y = d["frame_from_xz"]
    require(
        y["matches_textbook"] and (y["training_shots"], y["test_shots"]) == (4096, 8192),
        "omitted Y rows",
    )
    close(y["test_y"] * 8192, 7771)
    groups = defaultdict(dict)
    radius = math.sqrt(math.log(19683 / 0.05) / 4096)
    for row in d["tests"]:
        task = row["task"]
        method = row["method"]
        require(method not in groups[task], "duplicate feedback method")
        groups[task][method] = row
        require(
            row["mix"] == ([1 / 3] * 3 if task == "balanced" else [0.1, 0.1, 0.8])
            and row["against"] == "frame"
            and row["rival_bits"] == 1,
            "different feedback workload",
        )
        require(
            0 <= row["accuracy"] <= 1 and row["oracle_frame"] <= row["oracle_readout"] <= 1,
            "feedback scores",
        )
        require(row["bits"] == (len(row["policy"]["actions"]) - 1).bit_length(), "message size")
        diff = row["accuracy"] - row["oracle_frame"]
        lo, hi = row["gain_interval"]
        close(lo, diff - radius)
        close(hi, diff + radius)
        require(
            row["decision"] == ("better" if lo > 0 else "worse" if hi < 0 else "unresolved"),
            "feedback bound",
        )
    require(set(groups) == {"balanced", "frequent_z"}, "feedback tasks")
    for group in groups.values():
        require(
            set(group)
            == {
                "constant_message",
                "one_frame",
                "one_readout",
                "one_hand",
                "two_frame",
                "two_hand",
                "two_readout",
            },
            "policy comparison",
        )
        for key in ("oracle_frame", "oracle_readout"):
            require(len({row[key] for row in group.values()}) == 1, "oracle changed")
        require(group["two_frame"]["policy"] == group["two_hand"]["policy"], "two-bit control")
        close(group["two_frame"]["accuracy"], group["two_hand"]["accuracy"])
    row = groups["balanced"]["one_readout"]
    require(
        row["policy"] == groups["balanced"]["one_hand"]["policy"] and row["decision"] == "better",
        "balanced code",
    )
    close(row["accuracy"], groups["balanced"]["one_hand"]["accuracy"])
    require(
        len(pair["quotes"]) == 6 and all(q["decision"] == "unresolved" for q in pair["quotes"]),
        "pair decisions",
    )
    require(
        [q["sufficient"] for q in pair["quotes"]] == [4043, 4468, 6887, 13215, 135686, None],
        "pair price grid",
    )
    # These are consistency checks of the published numerical grid. For
    # instrument witnesses regenerate the proofs on the private archives.
    for item, rate in zip(pair["quotes"], (0.0, 0.0001, 0.0005, 0.001, 0.002, 0.0025), strict=True):
        require(item["tv"] == rate and item["interval"][0] < 0 < item["interval"][1], "pair scenario")
        if rate < 0.0025:
            close(item["disagreement"], 0.01708021389109038 + rate)
        else:
            require(item["disagreement"] is None, "unpriced assumption")
    return dict(
        archived=67584,
        one_bit=row["accuracy"],
        best_frame=row["oracle_frame"],
        best_readout=row["oracle_readout"],
        gain=row["gain_interval"],
        unseen_y=y["test_y"],
    )


def process():
    data = read("process")
    roles = {
        "kingston": "ibm-kingston-dbh7rtpt9uhs73c9m0tg",
        "phoenix": "ibm-phoenix-dbkcbo9kdqps73926160",
    }
    require(
        data["format"] == "blackout.process-study/1" and set(data["jobs"]) == set(roles),
        "wrong tomography jobs",
    )
    families = {"axial-4", "pauli-4", "isotropic-4"} | {f"unital-{r}" for r in range(1, 5)}
    names = {f"{f}-{variant}" for f in families for variant in ("robust", "empirical")}
    groups = {}
    for device, source in roles.items():
        result = data["jobs"][device]
        require(
            result["source"] == source
            and result["train"] == ["X0", "Y0", "Z0"]
            and result["validation"] == ["X1", "Y1", "Z1"]
            and result["settings"] == 18
            and result["training_shots"] == result["audit_shots"] == 9216
            and result["historical_calibration"] is None
            and result["additional_calibration"] == result["additional"] == result["bias"] == 0
            and result["alpha"] == 0.05
            and set(result["models"]) == names,
            "changed probe roles, models or bill",
        )
        require(
            result["linear"]["training_mse"] == 0 and 0 < result["variance"] <= 1 / 1023,
            "test correction or classical baseline",
        )
        for item in [result["identity"], result["linear"], *result["models"].values()]:
            close(item["test_mse"] - result["variance"], item["adjusted_mse"])
            require(
                0 <= item["training_mse"] <= 4
                and 0 <= item["worst"] <= 2
                and item["worst"] ** 2 / 9 - TOL <= item["test_mse"] <= item["worst"] ** 2 + TOL,
                "inconsistent process loss",
            )
        summary = Counter()
        for name, entry in result["models"].items():
            max_branches = int(name.split("-")[1])
            require(
                type(entry["branches"]) is int
                and 1 <= entry["branches"] <= max_branches
                and 0 <= entry["training_gap"] <= 1e-8,
                "invalid reported branch limit or precision",
            )
            for base in ["identity", "linear"]:
                row = entry["vs_" + base]
                close(row["gain"], result[base]["test_mse"] - entry["test_mse"])
                lo, hi = row["interval"]
                a, b = row["box"]
                require(
                    a - TOL <= lo <= hi <= b + TOL and lo - TOL <= row["gain"] <= hi + TOL,
                    "inconsistent process interval",
                )
                verdict = "better" if lo > 0 else "worse" if hi < 0 else "unresolved"
                require(row["verdict"] == verdict, "inconsistent process decision")
                summary[base + "_" + verdict] += 1
                if verdict == "better" and a <= 0:
                    summary[base + "_added"] += 1
        errors = [result["models"][f"unital-{n}-empirical"]["training_mse"] for n in (1, 2, 3, 4)]
        require(
            all(a + TOL >= b for a, b in zip(errors[:-1], errors[1:], strict=True)),
            "larger branch budget lost empirical training quality",
        )
        groups[device] = dict(summary)
    return groups


def joint_dataset(adaptive):
    name = "adaptive" if adaptive else "limits"
    data = read(name)
    check = runpy.run_path(str(ROOT / "src/blackout/audit.py"))["check"]
    require(
        data["format"] == ("blackout.adaptive-study/1" if adaptive else "blackout.joint-study/1")
        and data["alpha"] == 0.0125
        and data["miss"] == 0.1
        and data["audit_shots"] == 4096,
        "wrong joint protocol",
    )
    if adaptive:
        info = check(data["plan"])
        require(
            info["test"] == "adaptive" and info["condition"] == "unrestricted", "unexpected rate oracle"
        )
        ask = data["plan"]
        require(
            ask["gain"] == 0.01
            and ask["miss"] == 0.1
            and ask["batch"]["alpha"] == 0.0125
            and ask["batch"]["tv"] == 0
            and info["joint_sufficient"] == 310506
            and dict(ask["comparison"]["question"]["terms"]) == {"X0 X1": 0.5, "Z0 Z1": -0.5},
            "changed adaptive cap",
        )
        cap = info["joint_sufficient"]
        methods = ("adaptive", "informed", "local")
        first = 966000
    else:
        rules = data["prices"]
        expect = [
            (0.2, 307, 37),
            (0.1, 1238, 75),
            (0.04, 7754, 190),
            (0.02, 31024, 381),
            (0.01, 124109, 763),
            (0.005, 496445, 1527),
        ]
        require(len(rules) == 10, "price table length")
        for row in rules:
            require(
                dict(row["comparison"]["question"]["terms"]) == {"X0 X1": 0.5, "Z0 Z1": -0.5}
                and row["batch"]["tv"] == 0
                and row["batch"]["alpha"] == 0.0125
                and row["miss"] == 0.1,
                "changed instrument comparison",
            )
        for row, (gap, local, joint) in zip(rules[:6], expect, strict=True):
            info = check(row)
            require(
                row["gain"] == row["disagreement"] == gap
                and info["nominal_fresh_joint_minimum"] == joint
                and info["nominal_fresh_local_minimum"] == local,
                "two-sided lower bound missing",
            )
        for row, r in zip(rules[6:], (0.01, 0.05, 0.2, 1.0), strict=True):
            report = check(row)
            require(
                report["test"] == "sequential" and row["gain"] == 0.01 and row["disagreement"] == r,
                "changed sequential row",
            )
        methods = ("fixed", "joint", "local_sequential")
        first = 636900
        cap = 763
    records = data["records"]
    require(len(records) == (256 if adaptive else 72), "joint rows missing")
    groups = defaultdict(list)
    for i, row in enumerate(records):
        if adaptive:
            rate = (0.01, 0.05, 0.25, 1.0)[i // 64]
            effect = 0.01 if i % 64 < 32 else 0.0
            group = str(rate)
        else:
            rate = 0.01 if i < 32 else 0.00677 if i < 64 else 0.05
            effect = 0.0 if 32 <= i < 64 else 0.01
            group = "positive" if i < 32 else "null" if i < 64 else "wrong_forecast"
            require(row["family"] == group, "changed stress test")
        require(
            row["seed"] == first + i
            and row["mismatch"] == rate
            and row["gain"] == effect
            and abs(row["audit"]) <= 1
            and (row["audit"] * 2048).is_integer()
            and set(row["methods"]) == set(methods),
            "joint source or audit",
        )
        for key, result in row["methods"].items():
            n, c = result["training"], result["calls"] - 2
            status = result["status"]
            require(
                type(n) is type(c) is int and type(result["test"]) is type(result["selected"]) is bool,
                "wrong joint data types",
            )
            if key in ("local", "local_sequential", "informed"):
                require(
                    status in ("approve", "hold", "unresolved")
                    and result["test"] == result["selected"] == (status == "approve")
                    and (status != "unresolved" or n == 976 * 1024),
                    "likelihood-ratio decision",
                )
            else:
                allowed = ("better", "worse", "unresolved", "conflict", "unchecked")
                if key == "adaptive":
                    allowed += ("below_target",)
                require(
                    status in allowed and result["selected"] == (status == "better"), "joint deployment"
                )
            if key == "fixed":
                require(n == 124109 and c == 2, "wrong product assignment")
            elif key == "joint":
                require(n == cap and c == 1, "joint hard cap")
            elif key == "adaptive":
                require(
                    0 < n <= cap and (n == cap or n % 512 == 0) and c == math.ceil(n / 512),
                    "incomplete joint prefixes",
                )
            elif key == "informed":
                require(n == c * 512 and 1 <= c <= 1952, "informed comparator charge")
            else:
                require(
                    n % 1024 == 0 and 1 <= n // 1024 <= 976 and n // 1024 <= c <= n // 512,
                    "local specialist",
                )
        groups[group].append(row)
        if adaptive or i < 64:
            groups["all"].append(row)
    summary = {}
    for group, rows in groups.items():
        result = {}
        for key in methods:
            cases = [(r["methods"][key], r) for r in rows]
            result[key] = dict(
                trials=len(cases),
                shots=fmean(m["training"] for m, _ in cases),
                all_cost=fmean(m["training"] + 4096 for m, _ in cases),
                plus_calibration=fmean(m["training"] + 4096 + 8 * m["calls"] for m, _ in cases),
                calls=fmean(m["calls"] for m, _ in cases),
                positive_shots=fmean(m["training"] for m, r in cases if r["gain"])
                if any(r["gain"] for r in rows)
                else None,
                cnots=fmean(m["training"] for m, _ in cases)
                if key in ("joint", "adaptive", "informed")
                else 0,
                positives=sum(m["selected"] and r["gain"] > 0 for m, r in cases),
                false=sum(m["selected"] and r["gain"] <= 0 for m, r in cases),
                withheld=sum(m["test"] and not m["selected"] for m, r in cases),
                missed=sum(not m["selected"] and r["gain"] > 0 for m, r in cases),
                no_decision=sum(
                    m["status"] in ("unresolved", "unchecked", "conflict") for m, _ in cases
                ),
                selected_gain=fmean(m["selected"] * r["audit"] for m, r in cases),
            )
        summary[group] = result
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="All group summaries")
    args = parser.parse_args()
    limits = reference()
    metrics = dict(forte=forte(), access=access(), decision=decisions("decision", limits))
    metrics["stratified"] = decisions("stratified", limits)
    metrics["phoenix"] = phoenix()
    metrics["process"] = process()
    metrics["joint"] = joint_dataset(False)
    metrics["adaptive"] = joint_dataset(True)
    if args.json:
        print(json.dumps(metrics, indent=2, allow_nan=False))
    else:
        print("Verified prices, hardware replay summaries and per-source resource decisions.")
        for study in metrics:
            if study in ("forte", "phoenix", "process"):
                continue
            for name, report in metrics[study]["all"].items():
                print(f"{study:12} {name:12} {report['all_cost']:10.1f} attempts including audit")


if __name__ == "__main__":
    main()
