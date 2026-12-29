"""Small CPU tasks for measuring paired activation perturbations during FP32 training."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

FEATURES = 16
WIDTH = 24
CLASSES = 4
BATCH = 64
WIDE_TARGETS = (
    "stem",
    "blocks.0.gate",
    "blocks.0.experts.0.up",
    "blocks.3.gate",
    "blocks.3.experts.2.down",
    "head",
)


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(FEATURES, WIDTH)
        self.hidden = nn.Linear(WIDTH, WIDTH)
        self.head = nn.Linear(WIDTH, CLASSES)

    def forward(self, x):
        return self.head(F.silu(self.hidden(F.silu(self.stem(x)))))


def _mix(h, scores, experts, *, activate_outputs=False):
    """Dispatch selected rows only, preserving gradients into the routing scores."""
    logits, selected = scores.topk(2, dim=-1)
    weights = logits.softmax(dim=-1)
    mixed = torch.zeros_like(h)
    for index, expert in enumerate(experts):
        sample, slot = torch.where(selected == index)
        if sample.numel():
            values = expert(h[sample])
            if activate_outputs:
                values = F.silu(values)
            mixed = mixed.index_add(0, sample, values * weights[sample, slot, None])
    return mixed


class TinyMoE(nn.Module):
    """Dispatch each example to two experts and learn their relative weights."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(FEATURES, WIDTH)
        self.gate = nn.Linear(WIDTH, 4)
        self.experts = nn.ModuleList(nn.Linear(WIDTH, WIDTH) for _ in range(4))
        self.head = nn.Linear(WIDTH, CLASSES)

    def forward(self, x):
        h = F.silu(self.stem(x))
        return self.head(_mix(h, self.gate(h), self.experts, activate_outputs=True))


class _Expert(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(width, 2 * width)
        self.down = nn.Linear(2 * width, width)

    def forward(self, x):
        return self.down(F.silu(self.up(x)))


class _MoEBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.gate = nn.Linear(width, 8)
        self.experts = nn.ModuleList(_Expert(width) for _ in range(8))

    def forward(self, x):
        h = self.norm(x)
        return x + 0.5 * _mix(h, self.gate(h), self.experts)


class WideMoE(nn.Module):
    """Four pre-norm residual blocks with two active FFNs per example per block."""

    def __init__(self):
        super().__init__()
        width = 128
        self.stem = nn.Linear(FEATURES, width)
        self.blocks = nn.ModuleList(_MoEBlock(width) for _ in range(4))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, CLASSES)

    def forward(self, x):
        h = F.silu(self.stem(x))
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h))


def make_task(kind: str, seed: int):
    """Return a model, fixed probe loss(model), and fresh train loss(model, step).

    A class is sampled uniformly and its center is perturbed with Gaussian noise.
    Separate generators keep the same data across model choices and call orders.
    """
    models = {"mlp": TinyMLP, "moe": TinyMoE, "moe-wide": WideMoE}
    if kind not in models:
        raise ValueError("kind must be 'mlp', 'moe' or 'moe-wide'")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("seed must be an integer in [0, 2**31)")

    # Only CPU initialization needs the default generator. Leave accelerator RNGs alone.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = models[kind]().float()

    centers = torch.randn(
        CLASSES,
        FEATURES,
        generator=torch.Generator().manual_seed(seed + 1),
        device="cpu",
        dtype=torch.float32,
    )

    def batch(batch_seed):
        rng = torch.Generator().manual_seed(batch_seed)
        labels = torch.randint(CLASSES, (BATCH,), generator=rng, device="cpu")
        noise = torch.randn(BATCH, FEATURES, generator=rng, device="cpu", dtype=torch.float32)
        return centers[labels] + noise, labels

    probe_x, probe_y = batch(seed + 2)

    def loss_fn(net):
        return F.cross_entropy(net(probe_x), probe_y)

    def train_loss_fn(net, step):
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        x, y = batch(seed + 3 + step)
        return F.cross_entropy(net(x), y)

    return model, loss_fn, train_loss_fn
