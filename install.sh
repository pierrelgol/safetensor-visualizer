#!/bin/bash
# Installs the latest SafetensorVisualizer release from GitHub (macOS arm64).
set -euo pipefail

REPO=pierrelgol/safetensor-visualizer
ASSET=SafetensorVisualizer-macos-arm64.zip
APP=SafetensorVisualizer.app

if [ "$(uname -m)" != "arm64" ]; then
    echo "error: this installer supports Apple Silicon (arm64) Macs only; found $(uname -m)." >&2
    exit 1
fi

for tool in curl unzip xattr codesign; do
    command -v "$tool" >/dev/null 2>&1 || { echo "error: required tool '$tool' not found." >&2; exit 1; }
done

echo "==> Fetching latest release of $REPO"
release_json=$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest")
tag=$(printf '%s' "$release_json" | grep '"tag_name"' | head -n1 | sed -E 's/.*"tag_name":[[:space:]]*"([^"]+)".*/\1/' || true)
url=$(printf '%s' "$release_json" | grep '"browser_download_url"' | grep -F "$ASSET" | head -n1 | sed -E 's/.*"browser_download_url":[[:space:]]*"([^"]+)".*/\1/' || true)

if [ -z "$tag" ] || [ -z "$url" ]; then
    echo "error: no latest release with asset $ASSET found for $REPO." >&2
    echo "       (has a v* tag been pushed and the Release workflow completed?)" >&2
    exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "==> Downloading $ASSET ($tag)"
curl -fsSL "$url" -o "$tmp/$ASSET"
unzip -q "$tmp/$ASSET" -d "$tmp"

echo "==> Clearing quarantine and ad-hoc signing"
xattr -dr com.apple.quarantine "$tmp/$APP" 2>/dev/null || true
codesign --force --deep --sign - "$tmp/$APP"

if [ -d "/Applications/$APP" ]; then
    # Read the confirmation from the terminal, not stdin: under "curl | bash"
    # stdin is the script pipe, so a plain read would hit EOF and abort.
    answer=""
    if { true < /dev/tty; } 2>/dev/null; then
        read -r -p "==> /Applications/$APP already exists. Overwrite? [y/N] " answer < /dev/tty || true
    fi
    case "$answer" in
        [yY]|[yY][eE][sS])
            # Quit a running instance before replacing its bundle.
            osascript -e 'if application "SafetensorVisualizer" is running then tell application "SafetensorVisualizer" to quit' 2>/dev/null || true
            sleep 1
            rm -rf "/Applications/$APP"
            ;;
        *)
            echo "Aborted: /Applications/$APP already exists." >&2
            echo "Re-run in a terminal and answer y to overwrite, or remove it manually." >&2
            exit 1
            ;;
    esac
fi

echo "==> Installing to /Applications"
cp -R "$tmp/$APP" /Applications/

echo ""
echo "Success: SafetensorVisualizer $tag installed."
echo "Launch:  open /Applications/$APP"
echo "Quit:    right-click the menu bar icon and choose Quit (or press Cmd-Q)."
