#!/bin/sh
# Run from a virtual environment with the project dependencies installed.
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
python3 -m unittest discover -s tests
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
python3 -m precisionscope demo --out "$scratch/demo" --steps 2 --reference bf16 --scaling row
python3 -m precisionscope report "$scratch/demo/report.json" --out "$scratch/regenerated"
cmp "$scratch/demo/report.json" "$scratch/regenerated/report.json"
if [ "$(uname)" = Darwin ] && command -v swiftc >/dev/null; then
    ./macos/check.sh
fi
