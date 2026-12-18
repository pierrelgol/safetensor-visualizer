#!/bin/bash
# Builds SafetensorVisualizer.app: Zig core (dylib) + SwiftUI menu bar UI.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
APP="$ROOT/build/SafetensorVisualizer.app"
SWIFT_SOURCES="macos/App.swift macos/ModelStore.swift macos/Wrappers.swift macos/ContentView.swift macos/TreeView.swift"

if ! command -v zig >/dev/null 2>&1; then
    echo "error: zig not found in PATH. Install Zig >= 0.17 from https://ziglang.org/download/" >&2
    exit 1
fi
zig_version=$(zig version)
if ! awk -v v="$zig_version" 'BEGIN { split(v, a, "."); exit !(a[1] > 0 || (a[1] == 0 && a[2] >= 17)) }'; then
    echo "error: zig >= 0.17 is required (found $zig_version)." >&2
    exit 1
fi
for tool in xcrun swiftc codesign; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "error: '$tool' not found. Install the Xcode Command Line Tools: xcode-select --install" >&2
        exit 1
    fi
done

echo "==> Building Zig core (dylib + CLI)"
zig build -Doptimize=ReleaseSafe -Dtarget=aarch64-macos.14.0

echo "==> Assembling app bundle"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Frameworks" "$APP/Contents/Resources"
cp macos/Info.plist "$APP/Contents/Info.plist"
cp zig-out/lib/libsafetensor_core.dylib "$APP/Contents/Frameworks/"

SDK=$(xcrun --show-sdk-path)

echo "==> Compiling Swift UI"
# shellcheck disable=SC2086
swiftc -O -parse-as-library -swift-version 5 \
    -target arm64-apple-macos14.0 \
    -sdk "$SDK" \
    -import-objc-header macos/stv.h \
    $SWIFT_SOURCES \
    -o "$APP/Contents/MacOS/SafetensorVisualizer" \
    -framework SwiftUI -framework AppKit -framework Foundation \
    -L "$APP/Contents/Frameworks" -lsafetensor_core \
    -Xlinker -rpath -Xlinker @executable_path/../Frameworks

echo "==> Ad-hoc code signing"
codesign --force --deep --sign - "$APP" 2>/dev/null || true

echo "==> Done: $APP"
echo "    Run:          open \"$APP\""
echo "    Test window:  STV_TEST_WINDOW=1 STV_TEST_URL=https://huggingface.co/org/model STV_TEST_SCREENSHOT=/tmp/shot.png \"$APP/Contents/MacOS/SafetensorVisualizer\""
echo "    Test popover: STV_TEST_POPOVER=1 STV_TEST_URL=https://huggingface.co/org/model STV_TEST_SCREENSHOT=/tmp/shot.png \"$APP/Contents/MacOS/SafetensorVisualizer\""
