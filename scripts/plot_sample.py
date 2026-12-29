"""Redraw the README chart from the paired measurements using only stdlib."""

import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1]
with (root / "examples/sample/measurements.csv").open() as f:
    rows = [r for r in csv.DictReader(f) if r["target"] == "stem"]
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 360" role="img">',
    "<title>Gradient sensitivity to rounding the stem input</title>",
    '<rect width="940" height="360" rx="15" fill="#f4f8fa"/>',
    '<g font-family="system-ui, sans-serif" fill="#133946">',
    '<text x="38" y="45" font-size="23" font-weight="650">Gradient change at the input layer</text>',
    '<text x="38" y="73" font-size="15">Synthetic MoE   ·   FP32 reference   ·   Seed 17</text>',
]


def text(x, y, value, size=14, color="#486473"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{value}</text>')


for i in range(6):
    y = 296 - i * 38
    svg.append(f'<path d="M85 {y} H672" stroke="#cedde1"/>')
    text(38, y + 5, f"{2 * i}%")
for step in range(8):
    text(82 + step * 83, 320, step)
text(295, 345, "FP32 updates")
text(729, 100, "Eight-step mean")
for i, (fmt, color) in enumerate([("e5m2", "#b64b17"), ("e4m3fn", "#3461c7"), ("bf16", "#03796c")]):
    series = sorted(
        (int(r["step"]), float(r["grad_rel_l2"]) * 100) for r in rows if r["format"] == fmt
    )
    assert [s for s, _ in series] == list(range(8))
    points = [(86 + step * 83, 296 - 19 * err) for step, err in series]
    coords = " ".join(f"{x},{y:.2f}" for x, y in points)
    svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3"/>')
    for x, y in points:
        svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="4" fill="{color}"/>')
    text(730, 138 + 65 * i, fmt.upper(), 15, color)
    text(730, 164 + 65 * i, f"{sum(e for _, e in series) / len(series):.3f}%", 23, color)
svg.append("</g></svg>")
(root / "docs/stem.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")
