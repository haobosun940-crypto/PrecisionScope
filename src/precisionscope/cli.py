"""Command-line interface. Only the bundled demo executes model code."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .report import FORMATS, load_report, save_report, summarize


def _parser():
    p = argparse.ArgumentParser(prog="precisionscope", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("demo", help="probe a fixed synthetic classification task on CPU")
    run.add_argument("--model", choices=("mlp", "moe"), default="moe")
    run.add_argument("--steps", type=int, default=8, help="observations before FP32 updates")
    run.add_argument("--seed", type=int, default=17)
    run.add_argument("--scaling", choices=("tensor", "row"), default="tensor")
    run.add_argument("--scope", choices=("single", "joint"), default="single")
    run.add_argument("--reference", choices=("fp32", "bf16"), default="fp32")
    run.add_argument("--formats", choices=FORMATS, nargs="+", default=list(FORMATS))
    run.add_argument("--targets", nargs="+", help="exact Linear names, default: all")
    run.add_argument("--list-targets", action="store_true", help="list module names and exit")
    report = sub.add_parser("report", help="regenerate HTML and tables from a report.json")
    report.add_argument("path", type=Path)
    for cmd in (run, report):
        cmd.add_argument(
            "--out",
            type=Path,
            default=Path("runs/demo") if cmd == run else None,
            required=cmd == report,
        )
        cmd.add_argument(
            "--overwrite", action="store_true", help="replace generated files in --out"
        )
    return p


def _demo(args):
    import torch

    from .models import make_task
    from .probe import probe

    if not 1 <= args.steps <= 10000:
        raise ValueError("steps must be between 1 and 10000")
    if not 0 <= args.seed < 2**31:
        raise ValueError("seed must be between 0 and 2147483647")
    torch.set_num_threads(1)
    model, loss_fn, train_loss = make_task(args.model, args.seed)
    if args.list_targets:
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                print(name)
        return None
    formats = list(dict.fromkeys(fmt for fmt in args.formats if fmt != args.reference))
    if not formats:
        raise ValueError("choose a test format distinct from the reference")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
    rows = []
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        measurements = probe(
            model,
            loss_fn,
            targets=args.targets,
            formats=formats,
            seed=args.seed,
            scope=args.scope,
            scaling=args.scaling,
            reference=args.reference,
        )
        rows.extend(dict(row, step=step) for row in measurements)
        if step + 1 < args.steps:
            train_loss(model, step).backward()
            optimizer.step()
    meta = {
        "model": args.model,
        "steps": args.steps,
        "seed": args.seed,
        "formats": formats,
        "scope": args.scope,
        "scaling": args.scaling,
        "reference": args.reference,
        "source": "Synthetic classification demo",
        "device": "cpu",
        "torch": str(torch.__version__),
        "precisionscope": __version__,
        "updates": args.steps - 1,
        "optimizer": "AdamW",
        "learning_rate": 0.01,
        "weight_decay": 0.01,
        "training_precision": "fp32",
    }
    return rows, meta


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "demo":
            result = _demo(args)
            if result is None:
                return 0
            rows, meta = result
        else:
            data = load_report(args.path)
            rows, meta = data["rows"], data["meta"]
        path = save_report(rows, args.out, meta=meta, overwrite=args.overwrite)
        print(f"{len(rows)} paired measurements  |  {meta['steps']} checkpoints")
        print("Mean relative gradient change (valid checkpoints only)")
        for group in summarize(rows)[:8]:
            mean = group["mean_grad_rel_l2"]
            value = f"{mean:.3%}" if mean is not None else "undefined"
            print(f"  {value:>10}  {group['format']:<7} {group['target']}")
        print(f"Report: {path.with_name('report.html').resolve()}")
    except (OSError, ImportError, RuntimeError, ValueError, TypeError, OverflowError) as exc:
        print(f"precisionscope: {exc}", file=sys.stderr)
        return 2
    return 0
