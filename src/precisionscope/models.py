"""Small CPU tasks for measuring paired activation perturbations during FP32 training."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

FEATURES = 16
WIDTH = 24
CLASSES = 4
BATCH = 64


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(FEATURES, WIDTH)
        self.hidden = nn.Linear(WIDTH, WIDTH)
        self.head = nn.Linear(WIDTH, CLASSES)

    def forward(self, x):
        return self.head(F.silu(self.hidden(F.silu(self.stem(x)))))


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
        logits, selected = self.gate(h).topk(2, dim=-1)
        weights = logits.softmax(dim=-1)
        mixed = torch.zeros_like(h)
        for index, expert in enumerate(self.experts):
            sample, slot = torch.where(selected == index)
            if sample.numel():
                values = F.silu(expert(h[sample]))
                mixed = mixed.index_add(0, sample, values * weights[sample, slot, None])
        return self.head(mixed)


def make_task(kind: str, seed: int):
    """Return a model, fixed probe loss(model), and fresh train loss(model, step).

    A class is sampled uniformly and its center is perturbed with Gaussian noise.
    Separate generators keep the same data across model choices and call orders.
    """
    models = {"mlp": TinyMLP, "moe": TinyMoE}
    if kind not in models:
        raise ValueError("kind must be 'mlp' or 'moe'")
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
