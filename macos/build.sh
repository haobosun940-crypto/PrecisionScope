#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .build dist
stage="$(mktemp -d .build/assemble.XXXXXX)"
trap 'rm -rf "$stage"' EXIT
name=PrecisionScope
app="$stage/$name.app"
resources="$app/Contents/Resources"
mkdir -p "$app/Contents/MacOS" "$resources/precisionscope"
cp Info.plist "$app/Contents/"
sample=../examples/trace/report.json
if [[ ! -f "$sample" ]]; then sample=../examples/sample/report.json; fi
cp "$sample" "$resources/report.json"
cp ../examples/trace/smollm2.json "$resources/smollm2.json"
cp ../src/precisionscope/*.py "$resources/precisionscope/"
for optional in ../src/precisionscope/*.html; do
    if [[ -f "$optional" ]]; then cp "$optional" "$resources/precisionscope/"; fi
done
if [[ -f ../LICENSE ]]; then cp ../LICENSE "$resources/"; fi
swift Icon.swift "$stage/Icon.iconset"
iconutil -c icns "$stage/Icon.iconset" -o "$resources/Icon.icns"
for arch in arm64 x86_64; do
    swiftc -parse-as-library -swift-version 5 -O -target "$arch-apple-macos14.0" \
        Sources/*.swift -o "$stage/$arch"
done
lipo -create "$stage/arm64" "$stage/x86_64" -output "$app/Contents/MacOS/$name"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
rm -rf "dist/$name.app"
mv "$app" dist/
echo "Built macos/dist/$name.app (universal, macOS 14+)"
