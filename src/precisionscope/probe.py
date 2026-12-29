"""Paired, single-checkpoint activation sensitivity experiments."""

from __future__ import annotations

import copy
import math
import random
import sys
from collections.abc import Callable, Iterable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils._python_dispatch import TorchDispatchMode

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


# Never materialize a flattened model or a full FP64 copy of a large tensor.
_CHUNK_ELEMENTS = 262144


def _chunks(x, y=None):
    """Pair matching strided views without flattening non-contiguous tensors."""
    if x.numel() <= _CHUNK_ELEMENTS:
        yield x, y
        return
    if x.is_contiguous() and (y is None or y.is_contiguous()):
        x = x.view(-1)
        y = y.view(-1) if y is not None else None
    axis = next(i for i, size in enumerate(x.shape) if size > 1)
    stride = max(1, _CHUNK_ELEMENTS // (x.numel() // x.shape[axis]))
    for start in range(0, x.shape[axis], stride):
        size = min(stride, x.shape[axis] - start)
        a = x.narrow(axis, start, size)
        b = y.narrow(axis, start, size) if y is not None else None
        yield from _chunks(a, b)


def _moments(x, y):
    """Reference, test, and change energies plus the dot product."""
    if x is None:
        energy, _, _, _ = _moments(y, None)
        return 0.0, energy, energy, 0.0
    sums = x.new_zeros(4, dtype=torch.float64)
    for a, b in _chunks(x, y):
        left = a.double()
        sums[0].add_(left.square().sum())
        if b is not None:
            right = b.double()
            sums[1].add_(right.square().sum())
            sums[2].add_((left - right).square_().sum())
            sums[3].add_((left * right).sum())
            del right
        del left
    result = sums.tolist()
    if not all(map(math.isfinite, result)):
        raise ValueError("non-finite gradient")
    if y is None:
        return result[0], 0.0, result[0], 0.0
    return tuple(result)


class _ReadOnlyWeights(TorchDispatchMode):
    """Block ordinary eager PyTorch writes to shared storage, including views.

    This is an accidental-write guard for trusted callbacks, not isolation
    from native extensions, direct storage access, NumPy aliases, or threads.
    """

    def __init__(self, model):
        super().__init__()
        self.storage = {p.untyped_storage().data_ptr() for p in model.parameters() if p.numel()}

    def _check(self, value):
        if isinstance(value, Tensor) and value.layout == torch.strided:
            if value.untyped_storage().data_ptr() in self.storage:
                raise RuntimeError("shared model weights are read-only; use memory='copy'")
        elif isinstance(value, (tuple, list)):
            for item in value:
                self._check(item)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func._schema.is_mutable:
            for i, arg in enumerate(func._schema.arguments):
                if arg.alias_info is not None and arg.alias_info.is_write:
                    self._check(args[i] if i < len(args) else kwargs.get(arg.name))
        return func(*args, **kwargs)


def _check_shared(model):
    hooks = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    if any(getattr(nn.modules.module, "_global" + hook, None) for hook in hooks):
        raise ValueError("shared mode does not support global module hooks")
    for mod in model.modules():
        if any(getattr(mod, hook, None) for hook in hooks):
            raise ValueError("shared mode does not support pre-existing module hooks")
        if isinstance(mod, (nn.Embedding, nn.EmbeddingBag)) and mod.max_norm is not None:
            raise ValueError("max_norm modifies weights in place; use memory='copy'")
    for p in model.parameters():
        if type(p) is not nn.Parameter or p.layout != torch.strided:
            raise TypeError("shared mode requires standard dense nn.Parameter weights")
        if p._backward_hooks or getattr(p, "_post_accumulate_grad_hooks", None):
            raise ValueError("shared mode does not support pre-existing parameter hooks")


def _clone(model, shared):
    if not shared:
        return copy.deepcopy(model)
    # One leaf per *object*, including when a weight occurs under several
    # module paths. Module state and buffers still pass through deepcopy.
    memo = {
        id(p): nn.Parameter(p.detach(), requires_grad=p.requires_grad) for p in model.parameters()
    }
    return copy.deepcopy(model, memo)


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
        totals = x.new_zeros(4, dtype=torch.float64)
        for a, b in _chunks(x, y):
            original = a.double()
            totals[0].add_(original.square().sum())
            totals[1].add_((b.double() - original).square_().sum())
            totals[2].add_(torch.count_nonzero(a))
            totals[3].add_(torch.count_nonzero((a != 0) & (b == 0)))
            del original
        energy, error, nonzero, zeroed = totals.tolist()
        self.energy += energy
        self.error += error
        self.nonzero += int(nonzero)
        self.zeroed += int(zeroed)


@dataclass
class _Run:
    loss: float
    gradients: dict[str, Tensor]
    activations: _ActivationStats
    routes: dict[str, list[tuple[int, Tensor]]]


def _capture_route(name, records):
    def capture(module, args, output):
        if (
            not isinstance(output, Tensor)
            or output.ndim != 2
            or output.size(1) < 2
            or not output.is_floating_point()
        ):
            raise ValueError(f"route target {name} must return floating [N, E] logits with E >= 2")
        scores = output.detach()
        if not torch.isfinite(scores).all():
            raise ValueError(f"non-finite route logits from {name}")
        selected = scores.topk(2, dim=-1).indices.sort(dim=-1).values
        records.append((scores.size(1), selected.cpu()))

    return capture


def _route_changes(ref, test):
    changes = {}
    for name, left in ref.items():
        right = test[name]
        if not left or len(left) != len(right):
            raise ValueError(f"route target {name}: missing or unmatched gate calls")
        changed = total = 0
        for (e1, a), (e2, b) in zip(left, right):
            if e1 != e2 or a.shape != b.shape:
                raise ValueError(f"route target {name}: gate output shapes differ between passes")
            changed += int((a != b).any(dim=-1).sum())
            total += a.shape[0]
        changes[name] = {"changed": changed, "total": total}
    return changes


def _run(
    model, loss_fn, names, fmt, scaling, seed, device, shared, grad_names, route_names
) -> _Run:
    stats = _ActivationStats()
    routes = {name: [] for name in route_names}

    def round_input(module, args, kwargs):
        if not args and "input" not in kwargs:
            raise TypeError("target requires a first positional tensor or an 'input' keyword")
        x = args[0] if args else kwargs["input"]
        y = fake_quantize(x, fmt, scaling=scaling)
        stats.record(x, y)
        if args:
            return (y, *args[1:]), kwargs
        return args, {**kwargs, "input": y}

    guard = _ReadOnlyWeights(model) if shared else nullcontext()
    with (
        _replay_rng(seed, device),
        torch.enable_grad(),
        torch.autocast(device.type, enabled=False),
        guard,
    ):
        candidate = _clone(model, shared)
        modules = _modules(candidate)
        params = {n: p for n, p in candidate.named_parameters() if n in grad_names}
        handles = []
        try:
            for name in names:
                handles.append(
                    modules[name].register_forward_pre_hook(round_input, with_kwargs=True)
                )
            for name in route_names:
                handles.append(
                    modules[name].register_forward_hook(_capture_route(name, routes[name]))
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
            if any(g.layout != torch.strided for g in used.values()):
                raise TypeError("sparse gradient tensors are unsupported")
            return _Run(loss.item(), used, stats, routes)
        finally:
            for handle in handles:
                handle.remove()


def _compare(ref: _Run, test: _Run, target: str, fmt: str, max_modules: int) -> dict:
    # Union of connected parameter names. Unused parameters on one side
    # supply a zero vector there, including when an entire expert is skipped.
    a, b = ref.gradients, test.gradients
    if not a and not b:
        raise ValueError("loss is disconnected from all selected parameters on both passes")
    ref_sq = test_sq = diff_sq = dot = 0.0
    top_param, top_sq = None, 0.0
    by_module = {}
    for name in sorted(a.keys() | b.keys()):
        nx, ny, change, product = _moments(a.get(name), b.get(name))
        ref_sq += nx
        test_sq += ny
        dot += product
        diff_sq += change
        if change > 0:
            parent = name.rpartition(".")[0] or "<root>"
            by_module[parent] = by_module.get(parent, 0.0) + change
        if change > top_sq:
            top_param, top_sq = name, change
    ranking = sorted(by_module.items(), key=lambda pair: (-pair[1], pair[0]))[:max_modules]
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
        "module_shares": {name: value / diff_sq for name, value in ranking},
        "route_changes": _route_changes(ref.routes, test.routes),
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
    memory: str = "copy",
    grad_targets: Iterable[str] | None = None,
    max_modules: int = 8,
    route_targets: Iterable[str] | None = None,
) -> list[dict]:
    """Compare a scalar loss and selected trainable gradients at fixed weights.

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

    memory="copy" isolates all model tensors. In memory="shared", new
    Parameter leaves share the original weight storage while buffers and
    module state are copied. Use only trusted, read-only eager models and
    callbacks, never in-place weight updates, custom hooks, native extensions,
    external storage writes or concurrent training. The write guard catches
    ordinary mutable PyTorch operators, not every possible source of mutation.

    grad_targets selects exact trainable parameter names, or all by default.
    Tied parameters count once under the first name from named_parameters().
    The top max_modules direct parents are ranked by their fraction of the
    total squared gradient change. Omitted shares are not renormalized.
    route_targets optionally records unordered top-2 assignment changes at
    named gates returning [N, E] logits. Calls and rows must correspond in
    order between passes. Undefined ratios and cosine similarities are None.
    """
    if not isinstance(model, nn.Module) or not callable(loss_fn):
        raise TypeError("provide a torch.nn.Module and a callable loss_fn")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("probe requires autograd; exit torch.inference_mode first")
    if memory not in ("copy", "shared"):
        raise ValueError("memory must be copy or shared")
    if type(max_modules) is not int or not 1 <= max_modules <= 10000:
        raise ValueError("max_modules must be an integer between 1 and 10000")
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
    route_names = [] if route_targets is None else _distinct(route_targets, "route_targets")
    missing = set(route_names) - modules.keys()
    if missing:
        raise ValueError(f"unknown route targets: {', '.join(sorted(missing))}")
    trainable = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    if not trainable:
        raise ValueError("model must contain trainable parameters")
    if grad_targets is not None:
        aliases = {
            n: trainable[id(p)]
            for n, p in model.named_parameters(remove_duplicate=False)
            if p.requires_grad
        }
        requested = _distinct(grad_targets, "grad_targets")
        missing = set(requested) - aliases.keys()
        if missing:
            raise ValueError(f"unknown or frozen grad_targets: {', '.join(sorted(missing))}")
        grad_targets = sorted({aliases[n] for n in requested})
    grad_names = set(trainable.values() if grad_targets is None else grad_targets)
    if memory == "shared":
        _check_shared(model)
    tensors = [*model.parameters(), *model.buffers()]
    device = tensors[0].device
    if device.type not in ("cpu", "cuda") or any(t.device != device for t in tensors):
        raise ValueError("model must be on CPU or one CUDA device")
    if any(t.is_complex() or (t.is_floating_point() and t.dtype != torch.float32) for t in tensors):
        raise TypeError("floating parameters and buffers must be FP32")

    def run(group, fmt):
        result = _run(
            model,
            loss_fn,
            group,
            fmt,
            scaling,
            seed,
            device,
            memory == "shared",
            grad_names,
            route_names,
        )
        if not result.gradients and grad_targets is None:
            raise ValueError("loss is disconnected from the supplied model's parameters")
        return result

    baseline = run([], "fp32") if reference == "fp32" else None
    groups = [[name] for name in names] if scope == "single" else [names]
    rows = []
    for group in groups:
        ref = baseline if baseline is not None else run(group, "bf16")
        for fmt in choices:
            test = run(group, fmt)
            if test.activations.calls:
                row = _compare(ref, test, " + ".join(group), fmt, max_modules)
                row.update(
                    reference=reference,
                    seed=seed,
                    scope=scope,
                    scaling=scaling,
                    grad_targets=grad_targets,
                    memory=memory,
                    max_modules=max_modules,
                )
                rows.append(row)
            del test
        del ref
    return rows
