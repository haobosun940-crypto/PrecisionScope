"""Durable measurements for a caller-owned PyTorch training loop."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import torch

from .probe import probe
from .quantize import FORMATS
from .report import _checked, load_report, save_report


def _publish(path, value):
    """Publish one complete immutable file. A second writer cannot replace it."""
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    fd, tmp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(data + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _names(values):
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    values = list(dict.fromkeys(values))
    if not values or not all(isinstance(x, str) and x for x in values):
        raise ValueError("use a nonempty list of names or None")
    return values


def _steps(folder):
    steps = []
    for path in folder.glob("step-*.json"):
        number = path.stem[5:]
        if not number.isdecimal() or str(int(number)) != number:
            raise ValueError(f"unexpected trace filename: {path.name}")
        steps.append(int(number))
    return sorted(steps)


def _manifest(folder):
    data = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("trace_version") != 1:
        raise ValueError("unrecognized trace")
    if not isinstance(data.get("meta"), dict):
        raise TypeError("missing trace metadata")
    return data


def _read(folder):
    manifest = _manifest(folder)
    rows = []
    for step in _steps(folder):
        data = load_report(folder / f"step-{step}.json")
        if data["meta"] != {**manifest["meta"], "steps": 1}:
            raise ValueError(f"step {step} does not match trace metadata")
        if any(r["step"] != step for r in data["rows"]):
            raise ValueError(f"step {step} does not match its filename")
        rows.extend(data["rows"])
    meta = manifest["meta"].copy()
    if rows and "planned_updates" in meta:
        meta["updates"] = max(row["step"] for row in rows)
    return _checked(rows, meta)


def recover_trace(journal, out_dir, *, overwrite=False):
    """Export completed measurements without a model, optimizer or data loader."""
    data = _read(Path(journal))
    return save_report(data["rows"], out_dir, meta=data["meta"], overwrite=overwrite)


class TrainingTrace:
    """Record paired probes at selected optimizer steps, outside the training graph.

    Construct once per fixed validation batch. Call record(model, step) after
    completed optimizer updates, or at step 0 before training. No weights, raw
    activations, example inputs or optimizer states are written to the journal.
    Resuming assumes the caller has restored the corresponding training state.
    """

    def __init__(
        self,
        journal,
        loss_fn,
        *,
        model_name,
        batch_id,
        every=1,
        targets=None,
        formats=FORMATS,
        reference="fp32",
        scaling="tensor",
        scope="single",
        seed=0,
        memory="copy",
        grad_targets=None,
        max_modules=8,
        route_targets=None,
        resume=False,
        metadata=None,
    ):
        if type(every) is not int or every < 1:
            raise ValueError("every must be a positive integer")
        if not callable(loss_fn):
            raise TypeError("loss_fn must be callable")
        for value in (model_name, batch_id):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("provide a nonempty model_name and batch_id")
        from . import __version__

        self.journal = Path(journal)
        self.loss_fn = loss_fn
        self.every = every
        opts = {
            "targets": _names(targets),
            "formats": _names(formats),
            "reference": reference,
            "scaling": scaling,
            "scope": scope,
            "seed": seed,
            "memory": memory,
            "grad_targets": _names(grad_targets),
            "max_modules": max_modules,
            "route_targets": _names(route_targets),
        }
        if not opts["formats"] or any(f not in FORMATS for f in opts["formats"]):
            raise ValueError("invalid test formats")
        opts["formats"] = [f for f in opts["formats"] if f != reference]
        if not opts["formats"]:
            raise ValueError("choose a test format distinct from the reference")
        if reference not in ("fp32", "bf16") or scaling not in ("tensor", "row"):
            raise ValueError("invalid reference or scaling")
        if scope not in ("single", "joint") or memory not in ("copy", "shared"):
            raise ValueError("invalid scope or memory")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("invalid seed")
        if type(max_modules) is not int or not 1 <= max_modules <= 10000:
            raise ValueError("max_modules must be in [1, 10000]")
        self._options = opts
        meta = dict(
            model=model_name,
            batch_id=batch_id,
            every=every,
            torch=str(torch.__version__),
            precisionscope=__version__,
            **opts,
        )
        extras = {} if metadata is None else dict(metadata)
        if extras.keys() & (meta.keys() | {"steps"}):
            raise ValueError("metadata cannot override trace settings")
        self._meta = json.loads(json.dumps({**meta, **extras}, allow_nan=False))
        self._protocol = None
        self._last = -1
        if resume:
            saved = _manifest(self.journal)
            if saved.get("requested", saved["meta"]) != self._meta:
                raise ValueError("resume settings or batch_id differ from the recorded trace")
            self._protocol = saved["structure"]
            self._last = max(_steps(self.journal), default=-1)
        elif self.journal.exists() and any(self.journal.iterdir()):
            raise FileExistsError(
                f"{self.journal} is not empty. Use a new directory or resume=True"
            )

    @property
    def last_step(self):
        """Last successfully recorded step, or -1 before the first probe."""
        return self._last

    def record(self, model, step, *, force=False):
        """Return the number of rows recorded. An unscheduled step returns zero."""
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        if step <= self._last:
            raise ValueError(f"step must be greater than the last recorded step {self._last}")
        if not force and step % self.every:
            return 0
        structure = {
            "modules": [
                [key, type(mod).__qualname__, mod.training] for key, mod in model.named_modules()
            ],
            "parameters": [
                [name, list(p.shape), str(p.dtype), p.requires_grad]
                for name, p in model.named_parameters()
            ],
            "buffers": [[name, list(b.shape), str(b.dtype)] for name, b in model.named_buffers()],
        }
        if self._protocol is not None and structure != self._protocol:
            raise ValueError("model structure, training mode or trainable parameters changed")
        rows = probe(model, self.loss_fn, **self._options)
        if not rows:
            raise ValueError("no target ran on the fixed probe batch")
        # Tied weights can have several aliases. Use the probe's canonical names
        # for the exported denominator, and keep the request for resume checks.
        resolved = {**self._meta, "grad_targets": rows[0]["grad_targets"]}
        report = _checked([dict(row, step=step) for row in rows], resolved)
        if self._protocol is None:
            self.journal.mkdir(parents=True, exist_ok=True)
            _publish(
                self.journal / "manifest.json",
                {
                    "trace_version": 1,
                    "meta": resolved,
                    "requested": self._meta,
                    "structure": structure,
                },
            )
            self._protocol = structure
        _publish(self.journal / f"step-{step}.json", report)
        self._last = step
        return len(rows)

    def export(self, out_dir, *, overwrite=False):
        """Rebuild a report from immutable on-disk observations."""
        return recover_trace(self.journal, out_dir, overwrite=overwrite)
