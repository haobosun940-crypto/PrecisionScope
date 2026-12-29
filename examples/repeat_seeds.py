"""Repeat the fixed demo with independent seeds and report variation across runs."""

import argparse
import csv
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from precisionscope import load_report, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 123])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("runs/repeat"))
    parser.add_argument("--reference", choices=["bf16", "fp32"], default="bf16")
    args = parser.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("use at least two distinct seeds")
    if any(not 0 <= s < 2**31 for s in args.seeds):
        parser.error("seeds must be in [0, 2**31)")
    if not 1 <= args.steps <= 10000:
        parser.error("steps must be between 1 and 10000")
    if args.out.exists():
        parser.error("choose a new output directory")
    groups = defaultdict(dict)
    for seed in args.seeds:
        dest = args.out / f"seed-{seed}"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "precisionscope",
                "demo",
                "--seed",
                str(seed),
                "--steps",
                str(args.steps),
                "--out",
                str(dest),
                "--reference",
                args.reference,
            ],
            check=True,
        )
        data = load_report(dest / "report.json")
        for item in summarize(data["rows"]):
            key = (item["target"], item["format"])
            groups[key][seed] = item["mean_grad_rel_l2"]
    path = args.out / "across_seeds.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "target",
                "format",
                "reference",
                "observed_seeds",
                "mean_grad_rel_l2",
                "sample_sd",
                *(f"seed_{s}" for s in args.seeds),
            ]
        )
        for (name, fmt), group in sorted(groups.items()):
            values = [group.get(seed) for seed in args.seeds]
            valid = [x for x in values if x is not None]
            writer.writerow(
                [
                    name,
                    fmt,
                    args.reference,
                    len(valid),
                    statistics.fmean(valid) if valid else None,
                    statistics.stdev(valid) if len(valid) > 1 else None,
                    *values,
                ]
            )
    print(path)


if __name__ == "__main__":
    main()
