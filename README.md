# PrecisionScope

[中文说明](README.zh-CN.md) · [Get v0.2.0](https://github.com/haobosun940-crypto/PrecisionScope/releases/tag/v0.2.0) · [Methods](docs/protocol.md) · [Mac app](macos/README.md)

PrecisionScope tracks how rounding a PyTorch layer’s inputs changes gradients elsewhere in the model. Replay a fixed batch during training, inspect the modules that account for the change and see which samples switched experts in a top-2 router. Open the reports offline on any platform.

**A small change in loss can hide a large change in gradients.** On a 28-token passage from our [SmolLM2-135M experiment](docs/experiments.md), rounding one projection’s inputs to FP8 E4M3FN moved loss by just 0.00563. The gradient vector across three selected weights changed by 25.95% relative to the BF16 reference. Keeping just the first position in BF16 reduced that figure to 1.14%. The result depends on the passage, site and checkpoint.

| Explore without installing Python | What to inspect |
|---|---|
| [Four-block MoE · offline HTML](https://github.com/haobosun940-crypto/PrecisionScope/releases/download/v0.2.0/PrecisionScope-MoE.html) | Select `blocks.0.gate`, E4M3FN, step 12. The largest relative gradient change coincided with just two changed routing decisions out of 256. |
| [Pretrained language model · offline HTML](https://github.com/haobosun940-crypto/PrecisionScope/releases/download/v0.2.0/PrecisionScope-SmolLM2.html) | Compare the down projections in blocks 0, 14 and 29 before and during four updates. |
| [Native Mac app](https://github.com/haobosun940-crypto/PrecisionScope/releases/download/v0.2.0/PrecisionScope-0.2.0-macOS.zip) | Both reports are bundled. Choose **内置示例** to switch experiments. Requires macOS 14+. Ad hoc signed, unnotarized. [Build locally](macos/README.md). |

## Run the CPU demo

Use Python 3.10+ and PyTorch 2.4+ with CPU float8 cast support. After installation the demos require no network or weights.

```sh
git clone https://github.com/haobosun940-crypto/PrecisionScope.git
cd PrecisionScope
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
precisionscope demo --model moe-wide --steps 15 --every 2 --memory shared --out runs/wide
```

Open `runs/wide/report.html`. Select an intervention, change the chart metric and click a heatmap column. The chart shows the size of a gradient change. The heatmap shows how its squared norm is split across modules. A missing top-K entry has unknown share. Use the separate absolute and relative curves to check whether a shrinking reference norm is driving the ratio.

The example trains a synthetic classifier with 2,117,540 parameters. Four blocks dispatch each sample to two of eight experts. Six intervention sites × three formats × eight observations produce 144 paired measurements in the bundled run. The 15 candidate steps include initialization and 14 optimizer updates. The final step is always sampled by the demo.

```sh
precisionscope demo --model moe-wide --list-targets
precisionscope demo --model moe-wide --list-parameters
precisionscope demo --scope joint --targets stem gate --reference bf16 --scaling row --out runs/joint
precisionscope demo --grad-targets head.weight head.bias --out runs/head
precisionscope recover runs/wide/trace --out runs/recovered
precisionscope report runs/wide/report.json --out runs/rebuilt
```

Use a fresh folder for each experiment. With `--overwrite` existing report files are replaced and previous trace directories stay intact. The CLI prints the location of the new trace.

## Add measurements to a training loop

```python
import torch
from torch import nn
from precisionscope import TrainingTrace

torch.manual_seed(17)
model = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 4))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
x, y = torch.randn(64, 16), torch.randint(4, (64,))

def fixed_loss(net):
    return nn.functional.cross_entropy(net(x), y)

trace = TrainingTrace(
    "runs/custom/trace", fixed_loss, model_name="classifier", batch_id="heldout-v1",
    targets=["0", "2"], reference="bf16", scaling="row", seed=17, every=2,
)
trace.record(model, 0)
for step in range(1, 6):
    optimizer.zero_grad(set_to_none=True)
    train_x, train_y = torch.randn(64, 16), torch.randint(4, (64,))
    nn.functional.cross_entropy(model(train_x), train_y).backward()
    optimizer.step()
    trace.record(model, step, force=(step == 5))

trace.export("runs/custom")
```

This records steps 0, 2, 4 and 5. Use the callback’s supplied model and fixed inputs. Keep optimizer steps and data-loader advancement outside the callback. For a single checkpoint, use `rows = probe(model, fixed_loss, targets=["0"])` followed by `save_report(rows, "runs/single")`, importing both functions from `precisionscope`.

Each completed measurement step gets a separate JSON file. If training stops early, `precisionscope recover` builds a report from the saved observations. To keep recording, restore your own model, optimizer, random streams and data position, then reconstruct the same trace with `resume=True` and continue after `trace.last_step`. The journal stores measurements and structural metadata only.

## Choose a measurement budget

- `memory="copy"` is the default. Each pass deep-copies the model. For a trusted model whose forward pass leaves weights unchanged, `memory="shared"` shares parameter storage but gives each probe private gradient leaves and buffers. See [limitations](docs/protocol.md#memory-and-training-state).
- `grad_targets` restricts the gradient vector to exact parameter names. This changes the denominator. The report identifies the selected parameters. `targets` independently controls where activations are rounded.
- `max_modules` sets how many positive module shares to retain per observation. `route_targets` opts into top-2 comparisons for named gates returning aligned two-dimensional logits. The MoE demos configure them automatically.
- Rounding uses a straight-through derivative at the activation boundary. Computation uses FP32 tensors. The experiment cannot predict native FP8 speed or long-run convergence.

## Examples and verification

[Pretrained model and position ablation](docs/experiments.md) · [Tiny random Llama](examples/transformer_local.py) · [Repeat across seeds](examples/repeat_seeds.py) · [v0.1 sample](examples/sample/summary.csv)

Run `./scripts/check.sh` after installation. [Contributions](CONTRIBUTING.md) with small reproducible tests are welcome. Verified on CPU. CUDA is untested. Distributed wrappers and sparse gradient tensors are unsupported.

[MIT license](LICENSE)
