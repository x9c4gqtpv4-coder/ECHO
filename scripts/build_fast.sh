#!/bin/zsh
set -euo pipefail

project_dir="${0:A:h:h}"
output_dir="${1:-$project_dir/tools/fast_render/bin}"
output_dir="${output_dir:A}"
mkdir -p "$output_dir"
stage="$(mktemp -d "$output_dir/.native.XXXXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
cd "$project_dir"

# Keep the library identifiers relocatable. No developer paths in LC_ID_DYLIB.
xcrun clang -O3 -std=c11 -ffp-contract=off -mmacosx-version-min=14.0 \
    -dynamiclib -Wl,-install_name,@rpath/libecho_render.dylib \
    tools/fast_render.c tools/fast_edge.c -o "$stage/libecho_render.dylib"
xcrun swiftc -O -parse-as-library -emit-library -target "$(uname -m)-apple-macos14.0" \
    -Xlinker -install_name -Xlinker @rpath/libecho_vision.dylib \
    tools/vision_alpha.swift -o "$stage/libecho_vision.dylib"

for library in libecho_render.dylib libecho_vision.dylib; do
    mv -f "$stage/$library" "$output_dir/$library"
done
