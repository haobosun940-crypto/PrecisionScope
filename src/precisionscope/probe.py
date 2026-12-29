"""Paired, single-checkpoint activation sensitivity experiments."""

from __future__ import annotations

import copy
import math
import random
import sys
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .quantize import FORMATS, SCALINGS, fake_quantize


@contextmanager
def _replay_rng(seed: int, device: torch.device):
    """Replay the default generators, restoring the caller's streams even on errors."""
    python_state = random.getstate()
    # NumPy is optional. Only touch it if the application already imported it.
    np_rng = sys.modules.get("numpy.random")
    numpy_state = np_rng.get_state() if np_rng is not None else None
    devices = [device.index] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            if np_rng is not None:
                np_rng.seed(seed % 2**32)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        if np_rng is not None:
            np_rng.set_state(numpy_state)


@dataclass
class _ActivationStats:
    """Pool squared norms and element counts over all calls to the active hooks."""

    calls: int = 0
    energy: float = 0.0
    error: float = 0.0
    nonzero: int = 0
    zeroed: int = 0

    @torch.no_grad()
    def record(self, x: Tensor, y: Tensor) -> None:
        self.calls += 1
        original = x.double()
        self.energy += float(original.square().sum())
        self.error += float((y.double() - original).square().sum())
        self.nonzero += int(torch.count_nonzero(x))
        self.zeroed += int(torch.count_nonzero((x != 0) & (y == 0)))


@dataclass
class _Run:
    loss: float
    gradients: dict[str, Tensor]
    activations: _ActivationStats


def _run(model, loss_fn, names, fmt, scaling, seed, device) -> _Run:
    stats = _ActivationStats()

    def round_input(module, args, kwargs):
        if not args and "input" not in kwargs:
            raise TypeError("target requires a first positional tensor or an 'input' keyword")
        x = args[0] if args else kwargs["input"]
        y = fake_quantize(x, fmt, scaling=scaling)
        stats.record(x, y)
        if args:
            return (y, *args[1:]), kwargs
        return args, {**kwargs, "input": y}

    with _replay_rng(seed, device), torch.enable_grad(), torch.autocast(device.type, enabled=False):
        # A fresh instance keeps training-mode buffers, gradients and even
        # ordinary Python module attributes isolated between runs.
        candidate = copy.deepcopy(model)
        modules = _modules(candidate)
        params = {name: p for name, p in candidate.named_parameters() if p.requires_grad}
        handles = []
        try:
            for name in names:
                handles.append(
                    modules[name].register_forward_pre_hook(round_input, with_kwargs=True)
                )
            loss = loss_fn(candidate)
            if not isinstance(loss, Tensor) or loss.ndim != 0 or not loss.is_floating_point():
                raise TypeError("loss_fn must return a scalar floating-point tensor")
            if not torch.isfinite(loss):
                raise ValueError(f"non-finite loss in {fmt} pass")
            if not loss.requires_grad:
                raise ValueError("loss_fn must return a differentiable loss")
            grads = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True)
            used = {n: g.detach() for n, g in zip(params, grads) if g is not None}
            if not used:
                raise ValueError("loss is disconnected from the supplied model's parameters")
            if any(g.layout != torch.strided for g in used.values()):
                raise TypeError("sparse gradient tensors are unsupported")
            if any(not torch.isfinite(g).all() for g in used.values()):
                raise ValueError(f"non-finite gradient in {fmt} pass")
            return _Run(loss.item(), used, stats)
        finally:
            for handle in handles:
                handle.remove()


def _compare(ref: _Run, test: _Run, target: str, fmt: str) -> dict:
    # Union of connected parameter names. A branch with no gradient in one
    # pass contributes a zero vector on that side. Avoid concatenating a model.
    a, b = ref.gradients, test.gradients
    ref_sq = test_sq = diff_sq = dot = 0.0
    top_param, top_sq = None, 0.0
    for name in sorted(a.keys() | b.keys()):
        if name in a:
            x = a[name].double()
            nx = float(x.square().sum())
            ref_sq += nx
        if name in b:
            y = b[name].double()
            ny = float(y.square().sum())
            test_sq += ny
        if name in a and name in b:
            change = float((x - y).square().sum())
            dot += float((x * y).sum())
        else:
            change = nx if name in a else ny
        diff_sq += change
        if change > top_sq:
            top_param, top_sq = name, change
    cosine = dot / math.sqrt(ref_sq * test_sq) if ref_sq and test_sq else None
    stats = test.activations
    return {
        "target": target,
        "format": fmt,
        "loss_ref": ref.loss,
        "loss": test.loss,
        "loss_delta": test.loss - ref.loss,
        "grad_rel_l2": math.sqrt(diff_sq / ref_sq) if ref_sq else None,
        "grad_cosine": max(-1.0, min(1.0, cosine)) if cosine is not None else None,
        "grad_diff_l2": math.sqrt(diff_sq),
        "grad_ref_l2": math.sqrt(ref_sq),
        "activation_rel_l2": math.sqrt(stats.error / stats.energy) if stats.energy else None,
        "zeroed_fraction": stats.zeroed / stats.nonzero if stats.nonzero else None,
        "calls": stats.calls,
        "top_param": top_param,
        "top_share": top_sq / diff_sq if diff_sq else None,
        "ref_only": sorted(a.keys() - b.keys()),
        "test_only": sorted(b.keys() - a.keys()),
    }


def _modules(model):
    return {name or "<root>": module for name, module in model.named_modules()}


def _distinct(values, label):
    if isinstance(values, str):
        values = [values]
    result = list(dict.fromkeys(values))
    if not result or any(not isinstance(x, str) or not x for x in result):
        raise ValueError(f"{label} must contain at least one nonempty name")
    return result


def probe(
    model: nn.Module,
    loss_fn: Callable[[nn.Module], Tensor],
    *,
    targets: Iterable[str] | None = None,
    formats: Iterable[str] = FORMATS,
    scope: str = "single",
    scaling: str = "tensor",
    seed: int = 0,
    reference: str = "fp32",
) -> list[dict]:
    """Compare a scalar loss and all trainable gradients at fixed weights.

    The callback must use its supplied model and the same batch on every
    invocation. Each pass deep-copies the original model, including its
    train/eval flags, and replays the default RNG streams. Do not mutate
    external state or use untracked generators, custom hooks or checkpointing.
    Use a dense FP32 model on CPU or one CUDA device. No optimizer is run.

    By default every distinct nn.Linear is targeted (the root is '<root>').
    Exact names can also address custom modules. Their first positional input
    or 'input' keyword must be an FP32 tensor. 'single' rounds one module at
    a time; 'joint' rounds the selected group in a single run. A group with
    no calls in the test pass is skipped. With reference='bf16', the baseline
    rounds at the same sites in BF16, while activation error always compares
    the test quantizer's own incoming and outgoing values.

    Undefined ratios and cosine similarities are returned as None.
    """
    if not isinstance(model, nn.Module) or not callable(loss_fn):
        raise TypeError("provide a torch.nn.Module and a callable loss_fn")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("probe requires autograd; exit torch.inference_mode first")
    if scope not in ("single", "joint") or scaling not in SCALINGS:
        raise ValueError("scope must be single or joint and scaling must be tensor or row")
    if reference not in ("fp32", "bf16"):
        raise ValueError("reference must be fp32 or bf16")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer between 0 and 2**63 - 1")
    choices = _distinct(formats, "formats")
    if any(fmt not in FORMATS for fmt in choices):
        raise ValueError(f"test formats must be drawn from {FORMATS}")
    choices = [fmt for fmt in choices if fmt != reference]
    if not choices:
        raise ValueError("choose a test format distinct from the reference")
    modules = _modules(model)
    if targets is None:
        targets = [n for n, m in modules.items() if isinstance(m, nn.Linear)]
    names = _distinct(targets, "targets")
    missing = set(names) - modules.keys()
    if missing:
        raise ValueError(f"unknown targets: {', '.join(sorted(missing))}")
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("model must contain trainable parameters")
    tensors = [*model.parameters(), *model.buffers()]
    device = tensors[0].device
    if device.type not in ("cpu", "cuda") or any(t.device != device for t in tensors):
        raise ValueError("model must be on CPU or one CUDA device")
    if any(t.is_complex() or (t.is_floating_point() and t.dtype != torch.float32) for t in tensors):
        raise TypeError("floating parameters and buffers must be FP32")

    def run(group, fmt):
        return _run(model, loss_fn, group, fmt, scaling, seed, device)

    baseline = run([], "fp32") if reference == "fp32" else None
    groups = [[name] for name in names] if scope == "single" else [names]
    rows = []
    for group in groups:
        ref = baseline if baseline is not None else run(group, "bf16")
        for fmt in choices:
            test = run(group, fmt)
            if test.activations.calls:
                row = _compare(ref, test, " + ".join(group), fmt)
                row.update(reference=reference, seed=seed, scope=scope, scaling=scaling)
                rows.append(row)
            del test
        del ref
    return rows
