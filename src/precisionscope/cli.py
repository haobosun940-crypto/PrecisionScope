"""Paired activation rounding experiments and offline report recovery."""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

from . import __version__
from .report import FORMATS, load_report, save_report, summarize
from .trace import TrainingTrace, recover_trace


def _parser():
    p = argparse.ArgumentParser(prog="precisionscope", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("demo", help="probe a synthetic classification task on CPU")
    run.add_argument("--model", choices=("mlp", "moe", "moe-wide"), default="moe")
    run.add_argument(
        "--steps", type=int, default=8, help="candidate checkpoints (N-1 training updates)"
    )
    run.add_argument(
        "--every", type=int, default=1, help="sample every N updates and at the final step"
    )
    run.add_argument("--seed", type=int, default=17)
    run.add_argument("--scaling", choices=("tensor", "row"), default="tensor")
    run.add_argument("--scope", choices=("single", "joint"), default="single")
    run.add_argument("--reference", choices=("fp32", "bf16"), default="fp32")
    run.add_argument("--formats", choices=FORMATS, nargs="+", default=list(FORMATS))
    run.add_argument(
        "--targets", nargs="+", help="exact module names (six sites by default for moe-wide)"
    )
    run.add_argument("--memory", choices=("copy", "shared"), default="copy")
    run.add_argument(
        "--max-modules",
        type=int,
        default=8,
        help="retain the largest K module shares per observation",
    )
    run.add_argument(
        "--grad-targets", nargs="+", help="restrict gradient metrics to exact parameter names"
    )
    run.add_argument("--list-targets", action="store_true", help="list Linear names and exit")
    run.add_argument("--list-parameters", action="store_true", help="list parameter names and exit")
    report = sub.add_parser("report", help="regenerate HTML and tables from a report.json")
    trace = sub.add_parser(
        "recover", help="build a report from a complete or interrupted trace directory"
    )
    for cmd in (report, trace):
        cmd.add_argument("path", type=Path)
    for cmd in (run, report, trace):
        cmd.add_argument(
            "--out",
            type=Path,
            default=Path("runs/demo") if cmd == run else None,
            required=cmd != run,
        )
        cmd.add_argument(
            "--overwrite", action="store_true", help="replace generated report files in --out"
        )
    return p


def _demo(args):
    import torch

    from .models import WIDE_TARGETS, make_task

    if not 1 <= args.steps <= 10000:
        raise ValueError("steps must be between 1 and 10000")
    if not 0 <= args.seed < 2**31:
        raise ValueError("seed must be between 0 and 2147483647")
    torch.set_num_threads(1)
    model, loss_fn, train_loss = make_task(args.model, args.seed)
    if args.list_targets or args.list_parameters:
        items = model.named_parameters() if args.list_parameters else model.named_modules()
        for name, item in items:
            if args.list_parameters or isinstance(item, torch.nn.Linear):
                print(name)
        return None
    if not args.overwrite and any(
        (args.out / f).exists()
        for f in ("trace", "report.json", "report.html", "summary.csv", "measurements.csv")
    ):
        raise FileExistsError(
            f"{args.out} contains a run. Choose another folder or add --overwrite"
        )
    journal = args.out / "trace"
    if journal.exists():
        # An earlier journal may be the only copy of an interrupted run.
        journal = args.out / f"trace-{uuid.uuid4().hex[:12]}"
    wide = args.model == "moe-wide"
    lr = 0.001 if wide else 0.01
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    gates = [name for name, _ in model.named_modules() if name == "gate" or name.endswith(".gate")]
    trace = TrainingTrace(
        journal,
        loss_fn,
        model_name=args.model,
        batch_id=f"synthetic-64-seed-{args.seed + 2}",
        targets=args.targets or (WIDE_TARGETS if wide else None),
        formats=args.formats,
        seed=args.seed,
        scope=args.scope,
        scaling=args.scaling,
        reference=args.reference,
        every=args.every,
        memory=args.memory,
        grad_targets=args.grad_targets,
        max_modules=args.max_modules,
        route_targets=gates or None,
        metadata={
            "source": "Synthetic classification demo",
            "device": "cpu",
            "optimizer": "AdamW",
            "planned_updates": args.steps - 1,
            "learning_rate": lr,
            "weight_decay": 0.01,
            "parameters": sum(p.numel() for p in model.parameters()),
            "training_precision": "fp32",
        },
    )
    print(f"Trace: {journal.resolve()}", flush=True)
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        final = step + 1 == args.steps
        trace.record(model, step, force=final)
        if not final:
            train_loss(model, step).backward()
            optimizer.step()
    return trace.export(args.out, overwrite=args.overwrite)


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "demo":
            path = _demo(args)
            if path is None:
                return 0
        elif args.command == "recover":
            path = recover_trace(args.path, args.out, overwrite=args.overwrite)
        else:
            data = load_report(args.path)
            path = save_report(data["rows"], args.out, meta=data["meta"], overwrite=args.overwrite)
        data = load_report(path)
        rows, meta = data["rows"], data["meta"]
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
