#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .build
work="$(mktemp -d .build/check.XXXXXX)"
trap 'rm -rf "$work"' EXIT
swiftc -parse-as-library Sources/Report.swift Tests/ReportCheck.swift -o "$work/check"
"$work/check" ../examples/sample/report.json "$work"
