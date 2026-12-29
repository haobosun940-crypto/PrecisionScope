"""Isolate the first position and zero rounding in a fixed SmolLM2-135M batch.

Run with local weights, torch, transformers, tokenizers, safetensors, numpy and
ml_dtypes. No model downloads, training, or PrecisionScope internals are used.
Only the last MLP down projection's input is rounded. Computation remains FP32.
"""

import argparse
import json
import os
from pathlib import Path

import ml_dtypes as md
import numpy as np
import torch

# The same short text as pretrained_trace.py. Keep this cross-check standalone.
TEXT = (
    "In May the river rose above the bridge. A week later the water was low enough "
    "to reveal a row of stones under the eastern arch."
)
LAYERS = (0, 14, 29)
NAMES = [f"model.layers.{i}.mlp.down_proj" for i in LAYERS]
FP8 = {"e4m3fn": (md.float8_e4m3fn, 448), "e5m2": (md.float8_e5m2, 57344)}


def round_rows(x, fmt, restore):
    """Use an independent NumPy conversion with one scale per token."""
    bf16 = x.astype(md.bfloat16).astype(np.float32)
    if fmt == "bf16":
        return bf16
    dtype, limit = FP8[fmt]
    peak = np.abs(x).max(axis=-1, keepdims=True)
    unit = np.divide(x, peak, where=peak > 0, out=np.zeros_like(x))
    scaled = np.clip(unit * np.float32(limit), -limit, limit)
    rounded = scaled.astype(dtype).astype(np.float32) / np.float32(limit) * peak
    if restore == "first":
        rounded[0, 0] = bf16[0, 0]
    elif restore == "zeros":
        np.copyto(rounded, bf16, where=(rounded == 0) & (x != 0))
    return rounded


class Replace(torch.autograd.Function):
    """Return rounded values and use the identity derivative at this one site."""

    @staticmethod
    def forward(ctx, original, rounded):
        return rounded

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def run(model, ids, modules, fmt, restore=None):
    cache = {}

    def before(module, args):
        (x,) = args
        raw = x.detach().numpy().copy()
        q = round_rows(raw, fmt, restore)
        cache["raw"], cache["q"] = raw[0], q[0]
        return (Replace.apply(x, torch.from_numpy(q)),)

    def after(module, args, output):
        cache["output"] = output

    pre = modules[-1].register_forward_pre_hook(before)
    post = modules[-1].register_forward_hook(after)
    try:
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        weights = [module.weight for module in modules]
        *grads, downstream = torch.autograd.grad(loss, [*weights, cache.pop("output")])
    finally:
        post.remove()
        pre.remove()
    cache["loss"] = loss.item()
    cache["grads"] = [g.numpy().astype(float) for g in grads]
    cache["downstream"] = downstream.numpy()[0].astype(float)
    return cache


def energy(x):
    return np.square(x, dtype=np.float64).sum().item()


def compare(ref, test):
    if not np.array_equal(ref["raw"], test["raw"]):
        raise ValueError("input changed before the intervention")
    raw, q = test["raw"], test["q"]
    changes = [energy(g - r) for g, r in zip(test["grads"], ref["grads"], strict=True)]
    total = sum(changes)
    zeroed = int(np.count_nonzero((raw != 0) & (q == 0)))
    return {
        "loss": test["loss"],
        "loss_delta": test["loss"] - ref["loss"],
        "grad_rel_l2": (total / sum(map(energy, ref["grads"]))) ** 0.5,
        "module_shares": {
            name: value / total for name, value in zip(NAMES, changes, strict=True) if value
        },
        "activation_rel_l2": (energy(q.astype(float) - raw) / energy(raw)) ** 0.5,
        "zeroed_count": zeroed,
        "zeroed_fraction": zeroed / int(np.count_nonzero(raw)),
    }


def attribution(ref, test):
    """Split the last layer's weight gradient G = D.T @ X, with D = dL/dY.

    For changes from BF16 to FP8, dG = dD.T @ X_ref + D_test.T @ dX.
    Norms need not add. Projecting each position's change onto dG gives
    signed additive contributions, distinct from the intervention results.
    """
    x, q = ref["q"].astype(float), test["q"].astype(float)
    d, t = ref["downstream"], test["downstream"]
    delta = test["grads"][-1] - ref["grads"][-1]
    downstream = (t - d).T @ x
    direct = t.T @ (q - x)
    projections = ((t @ delta) * q - (d @ delta) * x).sum(axis=-1)
    return {
        "first_input_norm_bf16": energy(x[0]) ** 0.5,
        "first_downstream_change_l2": energy(t[0] - d[0]) ** 0.5,
        "first_projected_share": float(projections[0]) / energy(delta) if energy(delta) else None,
        "downstream_term_l2": energy(downstream) ** 0.5,
        "direct_term_l2": energy(direct) ** 0.5,
        "weight_change_l2": energy(delta) ** 0.5,
        "decomposition_residual_l2": energy(delta - downstream - direct) ** 0.5,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="local SmolLM2-135M safetensors and tokenizer")
    parser.add_argument("--out", type=Path, default=Path("runs/ablation"))
    args = parser.parse_args()
    path = args.out / "ablation.json"
    if path.exists():
        parser.error(f"{path} already exists. Choose a new --out directory.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import transformers
    from tokenizers import Tokenizer
    from transformers import LlamaForCausalLM

    torch.set_num_threads(2)
    torch.manual_seed(17)
    tokenizer = Tokenizer.from_file(str(args.weights / "tokenizer.json"))
    batch = tokenizer.encode(TEXT)
    ids = torch.tensor([batch.ids], dtype=torch.long)
    model = (
        LlamaForCausalLM.from_pretrained(
            args.weights, local_files_only=True, use_safetensors=True, attn_implementation="eager"
        )
        .float()
        .eval()
    )
    model.config.use_cache = False
    if model.config.num_hidden_layers != 30 or model.config.hidden_size != 576:
        parser.error("expected the 30-layer, 576-wide SmolLM2-135M architecture")
    modules = [model.model.layers[i].mlp.down_proj for i in LAYERS]
    model.requires_grad_(False)
    for module in modules:
        module.weight.requires_grad_(True)

    ref = run(model, ids, modules, "bf16")
    meta = {
        "model": "SmolLM2-135M",
        "step": 0,
        "seed": 17,
        "device": "cpu",
        "target": NAMES[-1],
        "grad_targets": [name + ".weight" for name in NAMES],
        "reference": "bf16",
        "scaling": "row",
        "batch_id": "river-v1",
        "probe_tokens": len(batch.ids),
        "first_token": batch.tokens[0],
        "first_label": batch.tokens[1],
        "loss_ref": ref["loss"],
        "original_nonzero": int(np.count_nonzero(ref["raw"])),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "ml_dtypes": md.__version__,
    }
    results = {}
    for fmt in FP8:
        test = run(model, ids, modules, fmt)
        full = compare(ref, test)
        first = compare(ref, run(model, ids, modules, fmt, "first"))
        zeros = None
        if full["zeroed_count"]:
            zeros = compare(ref, run(model, ids, modules, fmt, "zeros"))
        results[fmt] = {
            "full": full,
            "first_position_bf16": first,
            "zeros_bf16": zeros,
            "attribution": attribution(ref, test),
        }
        print(
            f"{fmt} relative gradient change: {full['grad_rel_l2']:.4%} "
            f"with first position restored: {first['grad_rel_l2']:.4%}"
        )
    payload = json.dumps({"meta": meta, "results": results}, indent=2, allow_nan=False)
    args.out.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    print(path)


if __name__ == "__main__":
    main()
