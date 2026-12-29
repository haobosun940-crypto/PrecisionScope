"""Portable data contract and deterministic, dependency-free report exports."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import fmean

METRICS = (
    "loss_ref",
    "loss",
    "loss_delta",
    "grad_rel_l2",
    "grad_cosine",
    "grad_diff_l2",
    "grad_ref_l2",
    "activation_rel_l2",
    "zeroed_fraction",
)
OPTIONAL = {"grad_rel_l2", "grad_cosine", "activation_rel_l2", "zeroed_fraction"}
COLUMNS = ("step", "target", "format", *METRICS, "calls", "ref_only", "test_only")
FORMATS = ("bf16", "e4m3fn", "e5m2")


def _checked(rows, meta):
    """Validate measurements before calculating rankings, exporting or displaying."""
    result, seen = [], set()
    if not isinstance(meta, dict):
        raise TypeError("meta must be a JSON object")
    rows = list(rows)
    if rows and isinstance(rows[0], dict):
        # A direct probe carries its protocol. Never silently relabel a BF16 baseline.
        meta = {
            **{k: rows[0][k] for k in ("reference", "seed", "scope", "scaling") if k in rows[0]},
            **meta,
        }
    meta = {
        "reference": "fp32",
        "scope": "single",
        "scaling": "tensor",
        "model": "custom",
        "seed": 0,
        **meta,
    }
    for key, valid in [
        ("reference", ("fp32", "bf16")),
        ("scope", ("single", "joint")),
        ("scaling", ("tensor", "row")),
    ]:
        if meta[key] not in valid:
            raise ValueError(f"invalid {key}: {meta[key]}")
    if not isinstance(meta["model"], str) or type(meta["seed"]) is not int:
        raise ValueError("model must be a string and seed must be an integer")
    for index, source in enumerate(rows):
        if not isinstance(source, dict):
            raise TypeError(f"row {index}: expected an object")
        for key in ("reference", "seed", "scope", "scaling"):
            if key in source and source[key] != meta[key]:
                raise ValueError(f"row {index}: inconsistent {key}. Use separate reports")
        row = {"step": 0, **source}
        missing = set(COLUMNS) - row.keys()
        if missing:
            raise ValueError(f"row {index}: missing {sorted(missing)}")
        if not isinstance(row["target"], str) or not row["target"].strip():
            raise ValueError(f"row {index}: target must be a nonempty name")
        if row["format"] not in FORMATS or row["format"] == meta["reference"]:
            raise ValueError(f"row {index}: invalid or redundant test format")
        for key in ("step", "calls"):
            if type(row[key]) is not int or row[key] < (key == "calls"):
                raise ValueError(f"row {index}: invalid {key}")
        identity = row["step"], row["target"], row["format"]
        if identity in seen:
            raise ValueError(f"duplicate measurement {identity}")
        seen.add(identity)
        for key in METRICS:
            value = row[key]
            if value is None and key in OPTIONAL:
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"row {index}: invalid {key}")
            if key.endswith("_l2") and value < 0:
                raise ValueError(f"row {index}: negative {key}")
            if key == "grad_cosine" and not -1.000001 <= value <= 1.000001:
                raise ValueError(f"row {index}: invalid cosine")
            if key == "zeroed_fraction" and not 0 <= value <= 1:
                raise ValueError(f"row {index}: invalid fraction")
        top, share = row.get("top_param"), row.get("top_share")
        if (top is not None or share is not None) and (
            not isinstance(top, str) or type(share) not in (float, int) or not 0 < share <= 1
        ):
            raise ValueError(f"row {index}: invalid top contributor")
        for key in ("ref_only", "test_only"):
            if not isinstance(row[key], list) or not all(isinstance(x, str) for x in row[key]):
                raise ValueError(f"row {index}: expected parameter names in {key}")
        result.append(row)
    if not result:
        raise ValueError("no measurements to report")
    steps = len({r["step"] for r in result})
    if type(meta.get("steps", steps)) is not int or meta.get("steps", steps) != steps:
        raise ValueError("meta.steps must equal the number of observed checkpoints")
    meta["steps"] = steps
    return {"schema_version": 1, "meta": meta, "rows": result}


def load_report(path):
    """Read a single report.json, rejecting duplicate observations and missing fields."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("unsupported report schema")
    if not isinstance(data.get("rows"), list) or not isinstance(data.get("meta"), dict):
        raise TypeError("report needs rows and meta")
    return _checked(data["rows"], data["meta"])


def summarize(rows):
    """Mean of valid per-step ratios, grouped by intervention and test format."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["target"], row["format"]].append(row)
    summary = []
    for (target, fmt), group in groups.items():
        ratios = [r["grad_rel_l2"] for r in group if r["grad_rel_l2"] is not None]
        angles = [r["grad_cosine"] for r in group if r["grad_cosine"] is not None]
        summary.append(
            {
                "target": target,
                "format": fmt,
                "observed_steps": len(group),
                "valid_grad_steps": len(ratios),
                "mean_grad_rel_l2": fmean(ratios) if ratios else None,
                "max_grad_rel_l2": max(ratios, default=None),
                "mean_abs_loss_delta": fmean(abs(r["loss_delta"]) for r in group),
                "min_grad_cosine": min(angles, default=None),
                "support_changed_steps": sum(bool(r["ref_only"] or r["test_only"]) for r in group),
            }
        )
    return sorted(
        summary,
        key=lambda x: (
            -(x["mean_grad_rel_l2"] if x["mean_grad_rel_l2"] is not None else -1),
            x["target"],
            x["format"],
        ),
    )


def _cell(value):
    if isinstance(value, list):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row in rows:
            writer.writerow([_cell(row.get(k)) for k in fields])


def save_report(rows, out_dir, *, meta=None, overwrite=False):
    """Write a self-contained report and two CSV tables. Return the JSON path.

    Every row without a step field belongs to step 0. Supply meta with the same
    reference, scope, scaling and seed used for the probe, or let rows supply these.
    """
    data = _checked(rows, {} if meta is None else meta)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    # Escape the HTML parser's script terminator even for user-defined layer names.
    escaped = payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    summary = summarize(data["rows"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = ("measurements.csv", "summary.csv", "report.html", "report.json")
    if not overwrite and any((out / f).exists() for f in files):
        raise FileExistsError(
            f"{out} contains a report. Choose another folder or set overwrite=True"
        )
    with tempfile.TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        (stage / "report.json").write_text(payload + "\n", encoding="utf-8")
        (stage / "report.html").write_text(
            template.replace("__REPORT_DATA__", escaped), encoding="utf-8"
        )
        _write_csv(stage / "measurements.csv", (*COLUMNS, "top_param", "top_share"), data["rows"])
        _write_csv(stage / "summary.csv", list(summary[0]), summary)
        for name in files:
            os.replace(stage / name, out / name)
    return out / "report.json"
