"""Draw the inline Fez chart from a frozen demo summary. No fonts or network needed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def chart(data):
    if data["source"] != "fez-37-45-8dd900" or data["submitted"] != 0:
        raise ValueError("Expected the offline demo record")

    def x(v):
        return 316 + 4500 * v

    paper, ink, muted, accent = "#f5f5f5", "#2d3142", "#4f5d75", "#af391b"
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="298" viewBox="0 0 840 298" role="img" aria-labelledby="fez-title fez-caption">',
        '<title id="fez-title">One reserved measurement batch resolves the policy choice</title>',
        '<desc id="fez-caption">IBM Fez archive replay. Before XX, the lower bound is below the classical limit. After the extra batch, both endpoints are positive. The rival is held fixed.</desc>',
        f'<rect width="840" height="298" fill="{paper}"/>',
        f'<g font-family="Arial, Helvetica, sans-serif" fill="{ink}">',
        '<text x="28" y="38" font-size="23" font-weight="700">Gain over the classical policy</text>',
        f'<text x="812" y="37" text-anchor="end" fill="{muted}" font-size="17">IBM Fez · archive replay</text>',
        f'<text x="28" y="63" font-size="16" fill="{muted}">Bounds for the same rival, in percentage points</text>',
    ]
    for k in range(-2, 11, 2):
        u = x(k / 100)
        color = ink if not k else "#d5d9dd"
        width = 2 if not k else 1
        label = f"{k:+d}".replace("-", "−") if k else "0"
        lines.extend(
            [
                f'<path d="M{u:g} 86 V252" stroke="{color}" stroke-width="{width}"/>',
                f'<text x="{u:g}" y="277" font-size="16" text-anchor="middle" fill="{muted}">{label}</text>',
            ]
        )
    for y, field, description, shots, color, fill in [
        (144, "before", "YY and ZZ", data["historical"], muted, paper),
        (224, "after", "After adding XX", data["total_fez"], accent, accent),
    ]:
        lower, upper = data[field]
        if not -0.02 <= lower < upper <= 0.10:
            raise ValueError("Archived bounds changed")
        lines.extend(
            [
                f'<text x="28" y="{y - 8}" font-size="19" font-weight="700">{description}</text>',
                f'<text x="28" y="{y + 15}" font-size="16" fill="{muted}">{shots:,} shots</text>',
                f'<path d="M{x(lower):.3f} {y} H{x(upper):.3f}" fill="none" stroke="{color}" stroke-width="4"/>',
            ]
        )
        for v in [lower, upper]:
            u = x(v)
            text = f"{100 * v:+.2f}".replace("-", "−")
            lines.extend(
                [
                    f'<circle cx="{u:.3f}" cy="{y}" r="7" stroke-width="3" stroke="{color}" fill="{fill}"/>',
                    f'<rect x="{u - 30:.3f}" y="{y - 42}" width="60" height="24" fill="{paper}"/>',
                    f'<text x="{u:.3f}" y="{y - 24}" font-size="18" font-weight="700" text-anchor="middle" fill="{color}">{text}</text>',
                ]
            )
    return "\n".join([*lines, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("--out", type=Path, help="Write or compare a separate chart at this path")
    args = p.parse_args()
    image = chart(json.loads(args.summary.read_text()))
    chart_path = (
        args.out if args.out is not None else Path(__file__).resolve().parents[1] / "docs/demo.svg"
    )
    if args.out is None or chart_path.exists():
        if chart_path.read_text(encoding="utf8") != image:
            raise ValueError("Existing chart differs. Use a new --out.")
        print("Archived intervals match the chart")
    else:
        with chart_path.open("x", encoding="utf8") as f:
            f.write(image)
