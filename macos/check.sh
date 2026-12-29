#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .build
work="$(mktemp -d .build/check.XXXXXX)"
trap 'rm -rf "$work"' EXIT
swiftc -parse-as-library Sources/Report.swift Sources/Trace.swift Tests/ReportCheck.swift -o "$work/check"
set -- ../examples/sample/report.json "$work"
if [[ -f ../examples/trace/report.json ]]; then set -- "$@" ../examples/trace/report.json; fi
"$work/check" "$@"
