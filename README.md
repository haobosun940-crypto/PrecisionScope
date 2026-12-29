# PrecisionScope

[中文说明](README.zh-CN.md) · [Measurement protocol](docs/protocol.md) · [Mac viewer](macos/README.md) · [Sample data](examples/sample/summary.csv)

**Which layer changes the gradient most when you round its inputs?** PrecisionScope replays one PyTorch loss at fixed weights on a fixed batch. Round one layer at a time, or test a group together. Compare the gradient vector, the loss and the parameter contributing the most to the difference.

In the bundled synthetic mixture-of-experts (MoE) example, rounding the input to the first projection to E5M2 changed the loss by just **0.00111** on average in absolute terms. The mean relative change in the full gradient vector was **4.875%**. Looking at loss alone misses that difference.

![Relative gradient change at the stem over eight checkpoints, with BF16, E4M3FN and E5M2 compared against FP32](docs/stem.svg)

This is a local activation-rounding experiment. The model still computes with FP32 tensors. The probe does not measure native FP8 throughput, memory savings or long-run convergence.

## Run the CPU example

Use Python 3.10+ and PyTorch 2.4+ with CPU float8 cast support. The default example uses synthetic data and requires no downloads after installation.

```sh
git clone https://github.com/haobosun940-crypto/PrecisionScope.git
cd PrecisionScope
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
precisionscope demo --out runs/first
```

Open `runs/first/report.html` locally. Choose a layer to compare all three curves, change the metric, or expand the individual measurements. The same folder contains a portable `report.json`, one observation per row in `measurements.csv`, and per-target means in `summary.csv`. Choose a new output folder for each run. To replace a previous report explicitly, add `--overwrite`.

**Try it without Python.** Download [the sample HTML](https://github.com/haobosun940-crypto/PrecisionScope/releases/download/v0.1.0/PrecisionScope-sample.html) and open it offline. On macOS 14+, the [native viewer](https://github.com/haobosun940-crypto/PrecisionScope/releases/download/v0.1.0/PrecisionScope-0.1.0-macOS.zip) includes the same example and runs new probes with a local Python environment. The app is ad hoc signed and has not been notarized. You can also [build from source](macos/README.md).

## Change the question

```sh
# Compare FP8 with BF16 at the same sites. Scale individual rows.
precisionscope demo --reference bf16 --scaling row --out runs/bf16

# Round the input projection and router together.
precisionscope demo --scope joint --targets stem gate --out runs/joint

# Discover module names or rebuild an existing report without rerunning the model.
precisionscope demo --model mlp --list-targets
precisionscope report runs/first/report.json --out runs/rebuilt
```

The probe rounds the first activation tensor **entering** each target module. For `stem`, this is the model input. For `gate`, this is the hidden state entering the router. Training updates between checkpoints use the original FP32 model. A full sweep of the default example contains 7 targets × 3 formats × 8 checkpoints = 168 paired measurements.

## Probe your own PyTorch model

```python
import torch
from torch import nn
from precisionscope import probe, save_report

torch.manual_seed(17)
model = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 4)).eval()
x = torch.randn(64, 16)
y = torch.randint(4, (64,))

def loss(net):
    return nn.functional.cross_entropy(net(x), y)

rows = probe(model, loss, targets=["0", "2"], reference="bf16", scaling="row", seed=17)
save_report(rows, "runs/custom", meta={"model": "two projections"})
```

Pass the model given to the callback through the same fixed batch every time. Avoid drawing a new batch, calling `backward()` or advancing an optimizer in the callback. The probe uses a fresh copy of the model for each pass and needs enough memory for a model copy and gradient snapshots. Start with a small model and a few targets.

By default the probe visits each `nn.Linear` once per format. Reused modules are rounded at each call. Explicit names can also target compatible custom modules. To record multiple checkpoints, add `step` to each measurement and pass the combined rows to `save_report`. Keep different seeds, references and scaling strategies in separate reports.

## Check robustness and model integration

- [Repeat across seeds](examples/repeat_seeds.py) with `python examples/repeat_seeds.py`. This uses a **BF16** reference by default. In the [three runs](examples/across_seeds.csv), the mean E4M3FN gradient change at the first projection was 1.54%, 5.76% and 2.35% for seeds 17, 42 and 123. Each seed changes both initialization and synthetic data. The variation is a reason to repeat a probe on your own batches.
- [Run a tiny Llama](examples/transformer_local.py) with `python -m pip install 'transformers>=4.48,<6'` and `python examples/transformer_local.py`. This builds a one-block model from random weights and uses synthetic tokens offline. It probes the attention query and output projections and the feed-forward down projection.
- [Inspect the protocol](docs/protocol.md) for the scaling rule, gradient support, handling of undefined ratios, reproducibility limits and CPU checks.

## Development

Run `./scripts/check.sh` after installation. See [Contributing](CONTRIBUTING.md) for numerical test cases and reporting problems. Distributed wrappers, native low-precision training and sparse gradient tensors are outside this release. The included experiments were verified on CPU. CUDA has not been validated.

[MIT license](LICENSE)
