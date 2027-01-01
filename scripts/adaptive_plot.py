"""Render a GitHub-safe SVG from the 256 independent CPU records."""

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render(data):
    rows = data["records"]
    if data["format"] != "blackout.adaptive-study/1" or len(rows) != 256:
        raise ValueError("Expected the full adaptive comparison")
    off, span = 166, 606
    ink, muted = "#eff6fc", "#aec2d3"
    colors = ["#67ead4", "#ffb286"]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="406" viewBox="0 0 920 406" role="img" aria-labelledby="title detail">',
        '<title id="title">The cheaper measurement changes with the disagreement rate</title>',
        '<desc id="detail">Mean attempts per source including 4,096 audit shots. Two-sided joint measurements use fewer copies than the local sequential test on the first three groups. The local test wins at full disagreement.</desc>',
        '<rect width="920" height="406" fill="#101a27"/>',
        f'<g font-family="Arial, Helvetica, sans-serif" fill="{ink}">',
        '<text x="27" y="40" font-size="24" font-weight="700">Mean attempts to test a circuit change</text>',
        f'<text x="892" y="39" text-anchor="end" font-size="16" fill="{muted}">256 CPU trials</text>',
        f'<text x="28" y="67" font-size="16" fill="{muted}">Each total includes 4,096 held-out shots. Neither test receives the disagreement rate.</text>',
        f'<text x="28" y="104" font-size="15" fill="{muted}">Disagreement</text>',
    ]
    for i, title in enumerate(("Joint, adaptive", "Local, sequential")):
        x = off + i * 201
        out.extend(
            [
                f'<rect x="{x}" y="92" width="19" height="11" fill="{colors[i]}"/>',
                f'<text x="{x + 28}" y="104" font-size="16">{title}</text>',
            ]
        )
    for k in range(6):
        x = off + span * k / 5
        label = "0" if not k else f"{25 * k}k"
        out.extend(
            [
                f'<path d="M{x:g} 120 V365" stroke="#314052" stroke-width="1"/>',
                f'<text x="{x:g}" y="389" font-size="15" fill="{muted}" text-anchor="middle">{label}</text>',
            ]
        )
    for i, rate in enumerate((0.01, 0.05, 0.25, 1.0)):
        group = [r for r in rows if r["mismatch"] == rate]
        if len(group) != 64 or sum(r["gain"] > 0 for r in group) != 32:
            raise ValueError("Unbalanced comparison")
        y = 151 + 61 * i
        out.append(f'<text x="28" y="{y + 6}" font-size="20" font-weight="700">{rate:.0%}</text>')
        for k, method in enumerate(("adaptive", "local")):
            mean = statistics.fmean(
                r["methods"][method]["training"] + data["audit_shots"] for r in group
            )
            w = span * mean / 125000
            top = y - 18 + 21 * k
            out.extend(
                [
                    f'<rect x="{off}" y="{top}" width="{w:.2f}" height="15" fill="{colors[k]}"/>',
                    f'<text x="{off + w + 9:.2f}" y="{top + 13}" font-size="16" fill="{colors[k]}" font-weight="700">{mean:,.0f}</text>',
                ]
            )
    return "\n".join(out + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "docs/adaptive.svg")
    args = p.parse_args()
    svg = render(json.loads((ROOT / "results/adaptive.json").read_text(encoding="utf8")))
    if args.out.exists():
        if args.out.read_text(encoding="utf8") != svg:
            raise ValueError(
                "The plot differs from the recorded trials. Inspect with a new --out path."
            )
    else:
        with args.out.open("x", encoding="utf8") as stream:
            stream.write(svg)
