# Contributing to PrecisionScope

A useful first contribution is a small case where two rounding strategies give
a surprising result. Show the input, the two measurements and a calculation a
reviewer can reproduce on CPU. Open an issue before proposing schema changes.

## Local checks

Install the package in a virtual environment with `python -m pip install -e .`.
Run `./scripts/check.sh`. It checks Python, a CLI report round trip and, on a
Mac with the Swift compiler, the native reader. For style checks, install
Ruff and run `ruff check src tests examples scripts` and
`ruff format --check src tests examples scripts`.

When changing a metric, add a hand-computable case and a zero-denominator case.
For sparse dispatch, cover a parameter touched on only one side. For a new
report field, check JSON, CSV, HTML and the Mac reader, including older files.
Document changes to the activation reference, reduction axis or backward rule.

## Sharing results

Use a fresh branch and keep a pull request focused on one change. Include a
short reproduction command and the checks you actually ran. Submit only code
and examples you have permission to share. Avoid uploading checkpoints, private
training traces or model identifiers. An anonymized shape and synthetic inputs
are usually enough. Contributions are distributed under the repository's MIT license.
