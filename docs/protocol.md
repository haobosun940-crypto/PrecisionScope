# What a measurement represents

A row compares one intervention and its reference at the same checkpoint and on the same batch. A change in a gradient can appear well outside the module whose input was rounded.

## The reference determines the comparison

- With `reference="fp32"`, the reference uses the original model. A single reference pass serves all targets at that checkpoint.
- With `reference="bf16"`, both sides round the inputs at the same sites. Each intervention gets a new BF16 reference. The FP8 run and the BF16 run may take different routes through an MoE.
- `single` runs the selected modules individually. `joint` applies all selected hooks in one pass per format. Nonlinear interactions make a joint score different from a sum of single scores.

The model keeps its training or evaluation mode. Each pass creates an isolated module instance and uses PyTorch autograd without applying an optimizer update. The default copies parameters. The opt-in shared mode reuses their storage. The scalar callback must use the supplied copy. Keep the batch, masks, objective and data offsets fixed. The probe replays the default Python, PyTorch CPU, selected CUDA and already loaded NumPy random streams. Custom generators, side effects in closures, nondeterministic kernels and data-dependent random draw order can break the pairing. Avoid checkpoint recomputation, external hooks, distributed wrappers, compilation and concurrent probes in one process.

## Rounding at module inputs

A forward pre-hook changes the first positional argument or the `input` keyword. The input must be a dense FP32 tensor. BF16 uses a cast and a return to FP32. For FP8, let M be the maximum finite value (448 for E4M3FN and 57,344 for E5M2). For each group of inputs, let a be the maximum absolute value. The operation is

```text
v = clamp((x / a) * M, -M, M)
q = (float32(cast_to_fp8(v)) / M) * a
```

An all-zero group returns zero. Tensor scaling uses one group per call. Row scaling uses one group per vector along the last axis. The straight-through estimator passes the incoming gradient through the rounding operation unchanged. Other parts of the computation see the rounded forward values, so parameter gradients can differ. No FP8 matrix multiplication or low-precision optimizer is involved.

## Read the metrics together

Let g and h be the reference and test gradients over the union of selected trainable parameter names receiving a gradient on at least one side. A disconnected parameter on one side contributes zeros on that side. A connected gradient whose values happen to be zero still counts as connected. Sums use double precision.

| Field | Definition |
|---|---|
| `loss_delta` | Test loss minus reference loss. The summary averages absolute changes. |
| `grad_diff_l2`, `grad_ref_l2` | Euclidean norms of h − g and g. |
| `grad_rel_l2` | ‖h − g‖₂ / ‖g‖₂. The summary takes a mean of valid per-checkpoint ratios. |
| `grad_cosine` | Dot product divided by the product of the two gradient norms. |
| `top_param`, `top_share` | Parameter with the largest squared gradient difference, and its share of the total squared difference. Ties use sorted parameter names. Both fields are null when the difference is zero. |
| `activation_rel_l2` | Norm of rounded minus incoming test activations divided by the norm of those incoming activations. The denominator is local to the test pass, including with a BF16 reference. |
| `zeroed_fraction` | Count of nonzero test inputs rounded to zero divided by the count of originally nonzero test inputs. |
| `calls` | Total hook invocations in the test pass. Repeated calls pool sums of squares and element counts. |
| `ref_only`, `test_only` | Parameter names connected to the loss on just one side. A changed route for one token can still leave these lists empty. |

Undefined ratios use JSON null and blank CSV cells. An unexecuted target produces no row. In joint mode the group is present if any hook ran. Counts of observed and valid checkpoints may therefore differ. Use JSON for exact names. Spreadsheet-sensitive prefixes in CSV string cells are escaped with an apostrophe.

## Follow the gradient through the model

The input that was rounded is recorded in `target`. The gradients measured are controlled independently by `grad_targets`. When that field is null all trainable parameters participate. With a list, every norm, cosine and contribution uses exactly that selection. Tied parameters count once under their first canonical name.

Each direct parent module receives the sum of the squared gradient differences of the parameters it owns. A parameter at the root belongs to `<root>`. The `module_shares` field divides those sums by the full selected squared difference and retains up to `max_modules` positive entries (default 8). Omitted entries can have positive mass. If the total difference is zero the dictionary is empty. Old reports may lack this field altogether. The heatmap sorts modules by their highest retained share across steps.

For `route_targets`, specify the exact names of gate modules returning aligned floating-point logits with shape [samples, experts]. The probe compares each row's two highest-scoring indices as an unordered pair. Reordering the same experts does not count. Each gate in `route_changes` reports changed and total row counts. Repeated calls must refer to the same ordered samples on both sides. The summary pools all counts, so the denominator counts sample–gate decisions, including repeated observations across checkpoints. It cannot be read as a count of distinct samples. This diagnostic fits the bundled top-2 models. Other dispatch rules need their own instrumentation.

## Recording and recovery

`TrainingTrace.record` runs synchronously at nonnegative step numbers divisible by `every` or when `force=True`. The CLI forces the final step. Invoke it from the training process between optimizer updates, using the same validation inputs and a stable, non-sensitive `batch_id`. The label identifies the batch but does not verify its contents. The trace checks the recorded model structure and training flags. Never change model mode, parameter selection or batch midway through a series.

The trace directory holds a manifest, structural metadata and one JSON file for each completed step. Use a local filesystem supporting hard links. Each file is written to a temporary name, flushed and linked into place without replacing existing observations. Recovery ignores incomplete temporary files and rejects malformed completed observations. Keep a single writer. The manifest can expose parameter names and user-supplied labels, so inspect it before sharing private work.

After a failure, export an offline report with `precisionscope recover PATH/trace --out runs/recovered`. An interrupted demo reports the most recent measured update alongside its planned update count. To append observations use `resume=True` with identical settings, including library versions, and restore training state separately. Do not replay already recorded steps. A restored trace cannot validate that the correct model weights, optimizer or data cursor were loaded.

## Reproduce the original sample

Run `precisionscope demo --model moe --seed 17 --steps 8 --out runs/sample`. The model has a 16-to-24 projection, a four-expert top-2 router, four 24-to-24 experts and a four-class head. A fresh synthetic batch of 64 is used for each FP32 AdamW update (learning rate and weight decay both 0.01). The fixed probe batch of 64 uses an independent random stream. Step 0 precedes all updates. Step 7 follows seven updates.

Run `python examples/repeat_seeds.py` for the separate BF16-reference experiment. It averages available ratios within each seed before computing the unweighted mean and sample standard deviation across valid seeds. With only three seeds, this describes observed variability. The experiment cannot separate initialization effects from dataset changes.

The checked-in data was generated on Apple silicon CPU with PyTorch 2.13.0 and Python 3.14.0. Small platform differences, especially near a router tie, can change results. For an exact local check of the arithmetic, see the single-linear-layer and switched-expert examples in [the probe tests](../tests/test_probe.py). Regenerate the chart from the bundled data with `python scripts/plot_sample.py`.

## Memory and training state

A single-site FP32-reference sweep with L targets and F formats takes 1 + L × F forward/backward passes per checkpoint. A BF16 reference takes L × (1 + F) passes where F excludes BF16. The default `copy` mode needs a model copy and room for gradients. Use `memory="shared"` for a trusted, read-only forward pass. It creates fresh parameter leaves sharing the original weight storage. It copies buffers and other module state. Pre-existing hooks, custom parameter types and embeddings with max-norm renormalization are rejected. A guard checks ordinary mutable PyTorch operations. Custom kernels, direct storage access and concurrent weight changes can still modify shared data. Keep training paused during measurement.

The engine reduces gradient norms and dot products in double-precision chunks of at most 262,144 elements. The forward and backward graphs and the selected gradient tensors still require memory. Restricting the selected parameter set reduces snapshot requirements at the cost of measuring a different quantity.

Models that cannot be deep-copied, multi-device models, sparse gradient tensors and Apple MPS are unsupported. The demos run on CPU. Check a small CPU case before moving to a larger model.
