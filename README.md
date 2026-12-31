# FocalRAW

Fast, local-first, **AI-native** desktop photo & RAW editor written in pure Rust (`eframe`/`egui` + `rayon` + `rawler` + `ort`).  
No Python runtime. No cloud upload. No telemetry. **Japanese & English (`JA / EN`) built in.**

<p align="center">
  <a href="https://github.com/mattari377h/focalraw/releases/tag/v1.2.5"><strong>⬇ Download v1.2.5 (Windows / Linux / macOS 11.0+ ARM64 & Intel)</strong></a>
  &nbsp;·&nbsp;
  <a href="https://youtu.be/fOkiqr7mIUI">Watch Launch Video</a>
  &nbsp;·&nbsp;
  <a href="#features">Features</a>
  &nbsp;·&nbsp;
  <a href="#os-別ダウンロード導入手順--download-by-os">Install</a>
  &nbsp;·&nbsp;
  <a href="https://github.com/mattari377h/focalraw/issues/new?template=bug_report.yml">Bug Report</a>
</p>

![FocalRAW Split-Wipe Before/After on 90.5MP CC0 Mt. Fuji](docs/hero_split_fuji.png)

## OS 別ダウンロード・導入手順 / Download by OS

[**GitHub Releases (`v1.2.5` Pre-release)**](https://github.com/mattari377h/focalraw/releases/tag/v1.2.5) — **GitHub ログイン不要・単層アーカイブで展開してすぐ使えます。**

| OS | CPU | Download File | Size | Status |
| --- | --- | --- | ---: | --- |
| **Windows 10 / 11** | `x86_64` | [`FocalRAW-v1.2.5-windows-x86_64.zip`](https://github.com/mattari377h/focalraw/releases/download/v1.2.5/FocalRAW-v1.2.5-windows-x86_64.zip) | 18.3 MB | PE32+ x86-64 + `S2` `.ico` (CI verified) |
| **Linux** (X11 / OpenGL) | `x86_64` | [`FocalRAW-v1.2.5-linux-x86_64.tar.gz`](https://github.com/mattari377h/focalraw/releases/download/v1.2.5/FocalRAW-v1.2.5-linux-x86_64.tar.gz) | 22.6 MB | `--version` OK + `.desktop` / `S2` `.png` |
| **macOS 11.0+** (Apple Silicon) | `arm64` | [`FocalRAW-v1.2.5-macos-arm64.zip`](https://github.com/mattari377h/focalraw/releases/download/v1.2.5/FocalRAW-v1.2.5-macos-arm64.zip) | 17.7 MB | `minos=11.0`, ORT `1.19.2`, `--version` OK (GUI untested) |
| **macOS 11.0+** (Intel) | `x86_64` | [`FocalRAW-v1.2.5-macos-x86_64.zip`](https://github.com/mattari377h/focalraw/releases/download/v1.2.5/FocalRAW-v1.2.5-macos-x86_64.zip) | 20.3 MB | `x86_64`, `minos=11.0`, ORT `1.19.2`, Rosetta `--version` OK (GUI untested) |

> Checksums: [`SHA256SUMS.txt`](https://github.com/mattari377h/focalraw/releases/download/v1.2.5/SHA256SUMS.txt) · 32-bit `x86` is not supported.  
> **Feedback / Bug Reports:** [Bug Report Form (device / specs / steps)](https://github.com/mattari377h/focalraw/issues/new?template=bug_report.yml) · [Feature Request](https://github.com/mattari377h/focalraw/issues/new?template=feature_request.yml)

<details>
<summary><strong>Windows 導入手順</strong></summary>

1. `FocalRAW-v1.2.5-windows-x86_64.zip` を展開。
2. **`focalraw.exe`** をダブルクリック（単一バイナリ・追加 DLL / Python 不要、`Yu Gothic` / `Meiryo` 自動読込）。
3. 設定・学習プロファイル・AI モデルは `%USERPROFILE%\.image_editor_data\` に保存されます。
</details>

<details>
<summary><strong>Linux 導入手順</strong></summary>

1. 展開して実行（実行権限 `+x` 保持済み、`FocalRAW.desktop` 同梱）：
   ```bash
   tar -xzf FocalRAW-v1.2.5-linux-x86_64.tar.gz
   ./FocalRAW-linux-x86_64/focalraw
   ```
2. ソースビルドする場合：
   ```bash
   sudo apt-get install -y libgtk-3-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev libxkbcommon-dev libssl-dev libwayland-dev
   cargo test --release && cargo build --release
   ```
</details>

<details>
<summary><strong>macOS 導入手順（Apple Silicon 11.0+ / Intel 11.0+）</strong></summary>

1. ご利用の Mac に合わせて `arm64`（M1〜M4、macOS 11.0+ Big Sur 以降）または `x86_64`（Intel、macOS 11.0+ Big Sur 以降）を展開し、`FocalRAW.app` を取り出します（公式 `libonnxruntime.1.19.2.dylib` 同梱・Homebrew 不要）。
2. ad-hoc 署名（Apple 未公証）のため、初回のみ検疫属性を外して起動します：
   ```bash
   xattr -dr com.apple.quarantine FocalRAW.app
   open FocalRAW.app
   ```
</details>

## AI Cutout & Selection Demo

Live GUI recording (`ISNet 1024` / `De-halo` / `CLIPSeg` text select / `SegFormer-B2` sky & grass / `MobileSAM` click select / `Refine Mask` / `JA ↔ EN` toggle):

![FocalRAW AI Cutout & Selection Live Demo](docs/cutout_demo.gif)

*Current model research comparison (`ISNet 1024` vs `v4+GF` vs `BiRefNet-lite` + disagreement map across `ECSSD` / `Oxford-Pet` / `DIS5K`):*

![Model Comparison and Disagreement Heatmap](docs/model_compare_preview.jpg)

## Features

- **Fast RAW & Photo Editing**: Pure-Rust `rawler 0.8.0` (**738 cameras**, `.CR3`, `.NEF`, `.ARW`, `.RAF`, `.ORF`, `.RW2`, `.PEF`, `.DNG`, etc.), 12 adjustments, 1-click presets, 5-channel tone curve, WB eyedropper + loupe, Split-Wipe (`S`), layers & 6 blend modes, crop/rotate/flip/resize, brush/eraser/healing/text.
- **Fast Non-Destructive Culling / Selection (`C`)**: Selected (`選択`, `P`/`↑`), Rejected (`非採用`, `X`/`↓`/`Del`), and Unselected (`非選択`, `U`/`Bksp`) with zero file moves or copies. **Per-folder independent 3-state selection**: switching virtual folders (`1`–`9` or full-row click) keeps all parent photos visible with each folder's own colors, while **Edit Mode (`② 現像`) automatically shows only `Selected` photos** in the active scope. **Multi-column Grid View (`G`)** (`選`/`非`/`−` badges, resize slider, `Shift`/`Ctrl+Click` bulk rating & `フォルダ ▼` assignment), **2–4 Photo Side-by-Side Compare Mode (`V`)** with synchronized zoom/pan, **`dhash64` Burst Grouping** (`厳/中/緩`, `★最鮮鋭` badge & 1-click burst compare), sharpness indicator (`鮮`), `0600` UTF-8 path-list export, progressive `<=64 KB` EXIF header scan (`DateTimeOriginal` + `OffsetTime*` wall-clock display & `UTC [mtime]` labeling), `96 MiB` fast-RAW read guard, 2-thread priority prefetch cache, and atomic `0600` catalog (`culling_catalog.json` + `.bak` + corrupt-file overwrite lock).
- **Local Cull AI Learner (`cull_ai.rs`)**: Pure-Rust L2-regularized logistic learner over 10 interpretable quality features (sharpness, center sharpness, brightness, contrast, saturation, highlight/shadow clip, warmth, edge density, exposure balance) + `dhash64` helper. Click **`AI学習` / `Train AI`** to store SHA-256-hashed labels (`~/.image_editor_data/cull_ai_profile.json`, zero raw paths saved, `0600` atomic backup & corrupt lock), inspect honest leave-one-out accuracy (`>=3` Selected & `>=3` Rejected required), view `AI %` badges, and optionally pre-sort **unselected-only** photos.
- **Offline AI Cutout & Editing (`ort`, zero Python)**:
  - **5 cutout modes**: `Auto`, `BiRefNet-lite HQ`, `ISNet 1024 (Fast HQ)`, `FocalRAW v4`, `Fast K-Means` (zero-model fallback).
  - **Selection & Cleanup**: `SegFormer-B2` class select, `CLIPSeg` text select, `MobileSAM` multi-click select (with strict-prefix `low_res_masks` reuse & positive-point-preserving island cleanup), Guided Filter edge refine, RGB edge de-halo, `LaMa` object removal.
  - **Optional models**: Place ONNX files in `$FOCALRAW_MODELS_DIR`, `<exe_dir>/models/`, or `~/.image_editor_data/models/`. Without models, FocalRAW launches immediately and uses `fast_kmeans`.
- **Personal Edit Style Learning (`style_ai v3`)**: Learns your editable sliders and tone curve distribution per scene locally (`~/.image_editor_data/user_profiles/`, `0600` atomic backup & corrupt-file protection), supports recency weighting, adaptive Ridge, scene maturity readout, style export/import, batch auto-edit, and privacy-preserving `(ai_proposed, human_final)` delta logging (`style_eval`).
- **Opt-in Update Notifier (`updater.rs`)**: Checks GitHub Releases **only when clicked** (single redirect-free HTTPS GET, strict semver anti-rollback & URL allowlist; never auto-downloads or executes binaries).
- **Export & Project Formats**: JPEG (quality `50–100`), PNG (`8/16-bit`), TIFF (`8/16-bit` container from 8-bit base), WebP, **Adobe XMP sidecar (`.xmp`, `crs:*` + lossless `focalraw:*` round-trip)**, lossless metadata sidecar (`.json`), and self-contained multi-layer project files (**`.focalraw`**, PNG+mask lossless).
- **AI-Native Local Bridge & MCP (`focalraw --mcp`)**: Strictly `127.0.0.1` loopback with `0600` bearer token so humans and AI agents share the exact same live canvas. Run `focalraw --mcp` for a pure-Rust stdio MCP server (17 tools, zero Python/Node).
- **License-Audited Model Registry (`model_manager`)**: Flags `BiRefNet-lite` (MIT), `ISNet` (Apache-2.0 open weights), `MobileSAM` (Apache-2.0), `CLIPSeg` (MIT), and `FocalRAW v4` (MIT) as permissive; `SegFormer-B2` (NVIDIA non-commercial weights) and `LaMa` (ambiguous) are marked **user-supplied only / non-auto-download**.
- **Bilingual UI (`JA / EN`)**: Instant toggle in the top bar, `--lang ja|en`, persistent preference.

## Keyboard Shortcuts

Customizable in-app via **`キー設定` / `Keys`** (persisted atomically at `~/.image_editor_data/keymap.json` with conflict detection, 1-click swap, and up to 3 bindings per action; corrupt files are backed up and protected).

| Key | Action |
| --- | --- |
| `Ctrl+O` / `Ctrl+E` | Open file / Export |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `S` / `\` / `J` | Split-Wipe / Full Before-After / Clipping zebra |
| `Ctrl+Shift+C` / `Ctrl+Shift+V` | Copy / Paste adjustments |
| `F` / `R` | Focus mode / Reset active layer |
| `0` / `1` / `[` / `]` | Zoom Fit / 100% / Brush size |
| `C` | Toggle Culling / Selection mode |
| `P` / `↑`, `X` / `↓` / `Del`, `U` / `Bksp` | *(Cull)* Pick / Reject / Unrated |
| `←` / `→`, `A` / `D`, `Space` | *(Cull)* Previous / Next photo |
| `N` / `Z` / `1`–`9` / `Enter` / `Esc` | *(Cull)* Auto-advance / 100% zoom / Virtual folder toggle / Edit photo / Exit |

<details>
<summary><strong>Technical Details / 詳細ベンチマーク・Bridge・制限事項</strong></summary>

### Measured Performance (Linux x86_64, 16-core CPU, X11/OpenGL `glow`, Release)
| Workload | Legacy Python (`1400px`) | `FocalRAW` (`1400px`) | Notes |
| --- | ---: | ---: | --- |
| `Eibsee_Alps_CC0.jpg` (`4608×3456`) Decode | `181.2 ms` | **`108.6 ms`** | `1.7×` faster |
| `Eibsee_Alps_CC0.jpg` Full FX (`1400×1050`) | `411.7 ms` | **`27.7 ms`** | **`14.9×` faster** |
| `Nikon_D700_CC0.NEF` (`4256×2832`) Decode | `136.5 ms` | **`50.1 ms`** | `2.7×` faster |
| `Mount_Fuji_sunset_CC0.jpg` (**90.5 MP**) | — | **`390.5 ms` dec / `8.1 ms` FX / `2.70 s` export** | `JPG MAE = 0.51 / P99 = 2` |

### Neural Cutout Benchmarks (Original Resolution, 1,000-resample paired bootstrap 95% CI)
- **`DIS5K-TE1` (`n=120`, fine structures; note `ISNet` was pretrained on `DIS5K-TR`)**:
  - `isnet_1024_true`: IoU `0.9228 [0.9070, 0.9366]`, BF1 `0.9326 [0.9193, 0.9437]`, MAE `0.0071 [0.0062, 0.0081]`.
  - `v4_gf`: IoU `0.8610`, BF1 `0.8560`, MAE `0.0210`.
- **`ECSSD` (`n=50`) & `Oxford-IIIT Pet` (`n=36`, `trimap==3` ignore; note `v4` was trained on `ECSSD/Pet` train splits)**:
  - `ECSSD`: `v4_gf` IoU `0.8649` vs `isnet_1024_true` `0.8320` (`ΔIoU +0.0330 [+0.0054, +0.0670]`).
  - `Oxford-Pet`: `v4_gf` IoU `0.9236` vs `isnet_1024_true` `0.8830` (`ΔIoU +0.0406 [+0.0071, +0.0815]`).
- **Rust vs Python ORT parity (`n=4`)**: `BiRefNet-lite` Mean IoU `0.9990` / BF1 `0.9986` (`11.95–14.96 s` warm CPU); `ISNet 1024` `2.78–2.81 s` warm CPU.
- **Note**: Both `ISNet` and `v4` perform strongest on their own training domains. We are evaluating image-level early-exit cascading to `BiRefNet-lite` for general robustness.

### AI-Native Control Bridge (`bridge.rs`)
Binds strictly to `127.0.0.1` (ephemeral port, `0600` bearer token at `~/.image_editor_data/agent_bridge.json`, constant-time auth, 256 KB body cap):  
`state`, `open`, `set_adjustments`, `preset`, `reset`, `auto_levels`, `auto_edit`, `learn_style`, `style_status`, `export_style`, `import_style`, `batch_auto_edit`, `set_lang`, `wb`, `set_raw_mode`, `auto_cutout`, `cutout_models`, `select_class`, `select_text`, `sam_click`, `sam_reset`, `refine_mask`, `decontaminate_edges`, `inpaint_mask`, `crop`, `rotate`, `flip`, `resize`, `add_text`, `layer_*`, `undo`, `redo`, `compare`, `clipping`, `split`, `tab`, `zoom`, `screenshot`, `export`, `quit`.

### Known Limitations
- **RAW proprietary variants**: Unimplemented compressed formats (e.g., Nikon Z 8 `HE`/`HE*` 8-bit) fall back to full-resolution embedded JPEG (`8256×5504`) with a status-bar notice.
- **License notice**: FocalRAW source is MIT; `rawler` is LGPL-2.1. macOS `arm64` & `x86_64` builds bundle unmodified Microsoft ONNX Runtime `1.19.2` (MIT, `minos=11.0`).
- **OS GUI verification**: Verified on real Linux X11 (`glow`) and Windows 11 Build `26300`. macOS ARM64 (`11.0+`) & Intel (`11.0+`) builds are verified via CI (`otool -L`, `lipo -info`, `LC_BUILD_VERSION minos`, `--version`); physical Mac GUI testing is pending.
</details>

## Build from Source
```bash
cargo test --release
cargo build --release
./launch.sh --user default /path/to/photos/
```

## License
[MIT](LICENSE)
