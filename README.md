<p align="center"><img src="assets/logo.png" width="140" alt="Safetensor Visualizer logo"></p>

<h1 align="center">Safetensor Visualizer</h1>

<p align="center">See the tensor structure of any Hugging Face model without downloading it.</p>

<p align="center">
  <a href="https://github.com/pierrelgol/safetensor-visualizer/actions/workflows/ci.yml"><img src="https://github.com/pierrelgol/safetensor-visualizer/actions/workflows/ci.yml/badge.svg" alt="CI"></a> <a href="https://github.com/pierrelgol/safetensor-visualizer/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a> <a href="https://github.com/pierrelgol/safetensor-visualizer"><img src="https://img.shields.io/badge/platform-macOS%2014%2B%20arm64-lightgrey" alt="macOS 14+ arm64"></a>
</p>

A macOS menu bar app that visualizes the tensor structure of any public
Hugging Face model. Paste a link and get a tree of tensors (name, shape ·
dtype, parameter count) colored by role, with repeated structures collapsed
into `×N` badges. It fetches **only the safetensors headers** of each shard
via HTTP Range requests — a 61 GB model costs kilobytes, not gigabytes.

## Screenshots

<img src="docs/screenshot-window.png" width="49%" alt="full window view"> <img src="docs/screenshot-popover.png" width="49%" alt="menu bar popover">

<p align="center"><sub>full window view · menu bar popover</sub></p>

## Features

- **Range-request header fetching** — only each shard's safetensors header is downloaded (a 256 KiB probe), never the tensor data.
- **`×N` replica collapse** — repeated structures (`layers.0…47`, `experts.0…127`) fold into a single row with a count badge.
- **Role coloring** — embed (purple), attention (blue), MLP (green), norm (amber), head (pink), with an in-app legend.
- **Search** — filter tensors and step through matches with Tab / Shift-Tab.
- **Collapse and copy** — click a row to collapse or expand it; right-click copies its tensor path.
- **Pin a model** — a pinned model loads automatically on launch.
- **Summary bar** — total params, tensors, shards, bytes, and dtypes.
- **CLI harness** — `stv <url> [-o out.json]` exposes the same core for scripting.

## Install

Requires macOS 14+ on Apple Silicon.

**One-liner:**

```sh
curl -fsSL https://raw.githubusercontent.com/pierrelgol/safetensor-visualizer/main/install.sh | bash
```

**Manual:** download `SafetensorVisualizer-macos-arm64.zip` from the [latest release](https://github.com/pierrelgol/safetensor-visualizer/releases/latest), unzip, and open the app.

**From source** (requires Zig 0.17+ and the macOS Command Line Tools):

```sh
./macos/build_app.sh
open build/SafetensorVisualizer.app
```

## Usage

Click the menu bar icon, paste a link such as
`https://huggingface.co/Qwen/Qwen3-30B-A3B`, and press **Visualize**. Click a
row to collapse or expand it, right-click to copy its path, type in the search
field to filter (Tab / Shift-Tab step through matches), and use the pin button
to load the model on launch. The collapse menu folds the tree to a fixed depth.
Left-click the menu bar icon to toggle the popover; right-click it for the
Quit menu (Cmd-Q also quits).

```
Qwen3-30B-A3B  30.53B params · 18867 tensors · 16 shards · BF16
├── lm_head  311.2M · 151936×2048
└── model
    ├── embed_tokens  311.2M · 151936×2048
    ├── layers ×48  29.91B
    │   ├── input_layernorm / post_attention_layernorm
    │   ├── self_attn  906.0M ── q_proj / k_proj / v_proj / o_proj
    │   └── mlp  29.0B ── experts ×128 ── gate_proj / up_proj / down_proj
    └── norm
```

## CLI

```sh
zig build run -- https://huggingface.co/org/model -o graph.json
# or, after zig build:
./zig-out/bin/stv <url> [-o out.json]
```

## How it works

- The Zig core (`src/`) parses the pasted link, lists repo files through the Hugging Face API, and picks the `.safetensors` shards.
- Only each shard's header is fetched, via HTTP Range requests (256 KiB probe, 16 parallel workers on one connection pool).
- The core builds the tensor-name tree, collapses repeated numeric structures by structural signature, classifies nodes by role, and serializes the result to JSON.
- JSON crosses a tiny C ABI (`stv_visualize` / `stv_last_error` / `stv_free_string`) into the SwiftUI front end (`macos/`), which renders the tree.
- HTTP and TLS are provided by [dusty](https://github.com/lalinsky/dusty) and `ztls`.

## Development

```sh
zig build        # CLI + dylib
zig build test   # unit tests
zig fmt          # format
```

Screenshot automation is driven by environment variables (launch arguments
would make macOS treat the run as "open file" and suppress windows):
`STV_TEST_WINDOW=1` shows a regular window, `STV_TEST_POPOVER=1` the popover,
`STV_TEST_URL` loads a model on appear, `STV_TEST_SCREENSHOT` captures and exits.
`STV_TEST_CLICKS=1` logs the icon's screen frame and every click routed to it
(to /tmp/stv-clicks.log) for synthetic-event testing, and `STV_TEST_CMDQ=1`
routes a synthetic Cmd+Q through the main menu.

`macos/Wrappers.swift` exists because the Command Line Tools SDK ships no
Swift macro plugins, so plain `swiftc` cannot expand `@State`; its typealiases
resolve to the original property wrappers.

```
src/                  macos/
  core.zig         C ABI exports           App.swift          status item + popover
  hf.zig           HF URL + API            ModelStore.swift   view model, dylib bridge
  safetensors.zig  range headers           ContentView.swift  header, input, summary bar
  graph.zig        tree + collapse         TreeView.swift     tree list, copy path
  main.zig         CLI harness             Wrappers.swift     State/StateObject aliases
  tests.zig        unit tests              stv.h              C header for the dylib
                                           build_app.sh       one-command app build
```

## License

MIT — see [LICENSE](https://github.com/pierrelgol/safetensor-visualizer/blob/main/LICENSE).
