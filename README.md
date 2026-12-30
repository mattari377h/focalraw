# FocalRAW (formerly `miru-photo-rs`)

Fast, local-first, **AI-native** desktop photo & RAW editor written in pure Rust (`eframe`/`egui` + `rayon` + `image` + `rawler` + `ab_glyph` + `ort`).

- Single native binary (**~55 MB Linux / ~42 MB Windows x86_64**, statically linked ONNX Runtime, telemetry disabled, zero Python / Conda runtime needed)
- **Supported OS / 対応OS**: Linux (`x86_64`), Windows 11 (`x86_64`), macOS (`arm64` / `x86_64` CI — see table below)
- **Flat matte dark UI** (`#15171b` / `#1a1d22` / `#232730` / `#e8b84a` amber accent)
- **Fused parallel pixel pipeline** with resolution-scaled blur/sharpness for preview == full-res export parity
- **AI-Native Loopback Bridge** (`127.0.0.1` + `0600` bearer token) so humans and AI agents edit the exact same live canvas
- **Bilingual UI (`JA / EN`)**: Instant top-bar language toggle, `--lang ja|en` CLI flag, persistent preference, and `set_lang` bridge action for Japanese & English users

![FocalRAW Split-Wipe Before/After on 90.5MP CC0 Mt. Fuji](docs/hero_split_fuji.png)

## Supported OS / 対応OS
**One-click downloads (no GitHub login required)**: [**GitHub Releases (`v1.2.0`)**](https://github.com/mattari377h/focalraw/releases/tag/v1.2.0)

| OS | Architecture | Release File | Status | Real-Device Verification | CJK Font |
| --- | --- | --- | --- | --- | --- |
| **Windows** 11 (OpenGL `glow`) | `x86_64` | `FocalRAW-v1.2.0-windows-x86_64.zip` | **Available** (`v1.2.0` pre-release) | Verified (Build `26300`, `42 MB`) | Yu Gothic / Meiryo |
| **Linux** (X11 / OpenGL `glow`) | `x86_64` | `FocalRAW-v1.2.0-linux-x86_64.tar.gz` | **Available** (`v1.2.0` pre-release) | Verified (full AI suite, 90.5 MP RAW/JPEG) | Noto CJK |
| **macOS** 13.4+ (Apple Silicon) | `arm64` | `FocalRAW-v1.2.0-macos-arm64.zip` | **Available** (`v1.2.0` pre-release; Codemagic `mac_mini_m2` verified `53ac90c`) | Untested on physical Mac GUI (`otool -L` / `--version` OK) | Hiragino Sans / PingFang |
| **macOS** 13.4+ (Intel) | `x86_64` | `FocalRAW-v1.2.0-macos-x86_64.zip` | **Available** (`v1.2.0` pre-release; full-feature w/ bundled ORT `1.23.2`, `e641e75`) | Rosetta 2 `--version` OK; physical Intel Mac GUI untested | Hiragino Sans / PingFang |

> **Note**: Each Release file is a **single-layer** archive ready to unpack and run (zero double-zip). Linux `.tar.gz` preserves executable permissions and includes `FocalRAW.desktop`. macOS `.app` bundles will be ad-hoc signed (`codesign --sign -`, **not** Apple-notarized).

## Download & Run (by OS) / OS別 導入手順

### Windows (`x86_64`)
1. Download `FocalRAW-v1.2.0-windows-x86_64.zip` from [**Releases**](https://github.com/mattari377h/focalraw/releases/tag/v1.2.0).
2. Extract the folder and double-click **`focalraw.exe`** (keep any bundled `*.dll` files in the same folder).
3. Config/profiles/models live in `%USERPROFILE%\.image_editor_data\`; UI uses `Yu Gothic` / `Meiryo` automatically.

### Linux (`x86_64`)
1. Download `FocalRAW-v1.2.0-linux-x86_64.tar.gz` from [**Releases**](https://github.com/mattari377h/focalraw/releases/tag/v1.2.0).
2. Extract and run (executable bit is already preserved; `FocalRAW.desktop` is included):
   ```bash
   tar -xzf FocalRAW-v1.2.0-linux-x86_64.tar.gz
   ./FocalRAW-v1.2.0-linux-x86_64/focalraw
   ```
3. Optional source build:
   ```bash
   sudo apt-get install -y libgtk-3-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev libxkbcommon-dev libssl-dev libwayland-dev
   cargo test --release && cargo build --release
   ```

### macOS 13.4+ (`arm64` Apple Silicon / `x86_64` Intel)
- **Apple Silicon (`arm64`)**: Download `FocalRAW-v1.2.0-macos-arm64.zip` (~16.6 MB, single-layer `FocalRAW.app`) from [**Releases**](https://github.com/mattari377h/focalraw/releases/tag/v1.2.0).
- **Intel (`x86_64`)**: Download `FocalRAW-v1.2.0-macos-x86_64.zip` (~19.3 MB, single-layer `FocalRAW.app` with bundled official Microsoft ONNX Runtime `1.23.2` — full AI cutout features included, zero Homebrew needed).
- Clear quarantine once (ad-hoc signed, not Apple-notarized), then open:
   ```bash
   xattr -dr com.apple.quarantine FocalRAW.app
   open FocalRAW.app
   ```
3. Optional source build: `cargo build --release --bin focalraw`.

## Features
- **Adjustments (12 sliders + direct numeric input + double-click reset)**: Exposure (EV), Brightness, Contrast, Saturation, Shadows, Highlights, Temperature (K), Tint, Sharpness, Blur, Vignette, Grayscale
- **1-Click Presets**: Original, Cinema Warm, Cool Sky, Mono Contrast, Film Fade, Portrait Soft
- **5-Channel Tone Curve**: `RGB` / `Red` / `Green` / `Blue` / `Luminosity` with live histogram backdrop
- **Exact White Balance**: Click-to-neutralize eyedropper with fixed `120×120` amber crosshair magnifier + Auto WB
- **Compare Views**: Interactive **Split-Wipe (`S`)** with draggable divider + full Before/After (`\`)
- **Layers & Masks**: Add, Delete, Duplicate, Move Up/Down, Visibility, Opacity, 6 Blend Modes (`Normal`, `Multiply`, `Screen`, `Overlay`, `Darken`, `Lighten`), Merge Down, Flatten, Mask Display & White/Black Paint
- **Tools & Transform**: Offline Auto Subject Cutout, Crop (Free / `16:9` / `3:2` / `4:3` / `1:1`), Rotate, Flip, Resize (Lanczos3), Rect/Ellipse Selection (`mask`/`delete`/`fill`), Brush, Eraser, Healing Brush, Color Picker, CJK Text Layers
- **RAW & Export**: Pure-Rust **`rawler 0.8.0`** (**738 cameras**, **29+ extensions**: `.CR3`, `.NEF`, `.ARW`, `.RAF`, `.ORF`, `.RW2`, `.PEF`, `.DNG`, `.SRW`, `.3FR`, `.IIQ`, etc.) with PPG Bayer & X-Trans demosaic, Fuji SuperCCD rotation, Bradford D65 color matrices, `catch_unwind` crash resilience, and highest-res embedded-JPEG fallback (incl. `.CR3` ISOBMFF & `.RAF`). JPEG quality slider (`60..=100`, default `95`), PNG/TIFF/WebP support, drag-and-drop open, persistent prefs (`~/.image_editor_data/miru_rs_prefs.json`, `0600`).

## Neural Subject Cutout (`neural_cutout.rs`, Pure Rust `ort`)
- **Zero Python runtime**: Runs ONNX models directly inside `focalraw` (`ort 2.0.0-rc.15`, telemetry explicitly disabled, CPU threads capped `1..=8`, zero runtime network downloads).
- **5 selectable engines** (Tools tab dropdown or Bridge `auto_cutout` `{"mode": "auto"|"birefnet_hq"|"isnet_fast"|"focalraw_v4"|"fast_kmeans"}`):
  1. `auto`: Picks `BiRefNet-lite HQ` → `ISNet 1024 (Fast HQ)` → `FocalRAW v4` → `Fast K-Means` based on installed models.
  2. `birefnet_hq`: `BiRefNet-lite` (`1024×1024`, ImageNet norm, auto sigmoid).
  3. `isnet_fast`: `ISNet-general-use` (`1024×1024`, direct high-res inference — skips `MobileSAM` + refiner + GF; structurally faster than `v4`/`v5` pipelines).
  4. `focalraw_v4`: Legacy custom refiner pipeline (`ISNet` + `MobileSAM` encoder + `focalraw_decoder_v4.onnx` + pure-Rust `fast_guided_filter`).
  5. `fast_kmeans`: Zero-model border-color K-Means fallback (`~42–113 ms`).
- **Measured `DIS5K-TE1` fine-structure benchmark (`n=120`, original extracted resolution capped `max_side=1024`, `BF1(2px)`, marginal 1,000-resample bootstrap 95% CI — note: `ISNet` itself was pretrained on `DIS5K-TR`; `DIS5K-TE1` is the unseen holdout split)**:
  - `isnet_fast` (`1024×1024`): IoU **`0.9216 [0.9055, 0.9356]`**, BF1 **`0.9326 [0.9192, 0.9439]`**, MAE **`0.0080 [0.0071, 0.0090]`** (`2.78–2.81 s` warm CPU, `n=3` post-cold; `py_iou=0.9980–0.9996` vs Python ORT).
  - `focalraw_v4` (`256×256 + GF`): IoU `0.8610 [0.8274, 0.8917]`, BF1 `0.8560 [0.8330, 0.8796]`, MAE `0.0210 [0.0185, 0.0238]` (`3.89–4.98 s` warm CPU).
  - Experimental `v5_gn` (`512×512`, `GroupNorm + accum=4`, single seed `377`, kept offline): IoU `0.9224 [0.9071, 0.9354]`, BF1 `0.9317 [0.9186, 0.9428]`, MAE `0.0091 [0.0080, 0.0101]` raw (`0.9129 / 0.9233 / 0.0135` with `GF r=4`). Not shipped because it requires `ISNet + MobileSAM` upstream without surpassing `isnet_fast` on this single-seed run.
- **Portable model discovery**: `$FOCALRAW_MODELS_DIR` → `<exe_dir>/models/` → `~/.image_editor_data/models/`. Missing models automatically fall back to `fast_kmeans` without crashing (verified).
- **Measured parity vs Python ORT (`n=4` test images: `camera_lens`, `bird_feathers`, `train_wires`, `portrait_hair`, Linux x86_64 CPU)**:
  - `birefnet_hq` vs Python `BiRefNet-lite`: **Mean IoU `0.9990`, BF1(2px) `0.9986`**, `MAE 0.0004–0.0014` (`11.95–14.96 s` warm; Bridge `EXEC_TIMEOUT=60s`).
  - `focalraw_v4` vs Python `BiRefNet-lite`: `IoU 0.9027–0.9955`, `BF1 0.6884–0.9889` (`3.89–4.98 s` warm).
  - `fast_kmeans` vs Python `BiRefNet-lite`: `IoU 0.0982–0.9069`, `BF1 0.0049–0.5057` (`42–113 ms`).
- **Added Bridge actions**: `cutout_models` (reports all 7 AI model flags incl. `isnet_fast`), `select_class` (`SegFormer-B2` ADE20K classes with Guided Filter edge snapping + small-island cleanup), `select_text` (`CLIPSeg` open-vocabulary English prompt with pure-Rust BPE tokenizer, Guided Filter + gentle smoothstep anti-halo + island cleanup), `sam_click` (`MobileSAM` interactive click points with strict-prefix `low_res_masks` reuse, `argmax(iou_predictions)`, Guided Filter & positive-point-preserving island cleanup), `sam_reset`, `refine_mask` (interactive edge shift, softness, Guided Filter & island cleanup), `decontaminate_edges` (edge color de-halo leaving opaque interior bit-exact), `inpaint_mask` (`LaMa` object removal), `export_style`, `import_style`, `batch_auto_edit`.
- **Verified offline AI suite (Linux x86_64 CPU, `n=1` smoke test per scene)**:
  - `SegFormer-B2`: `sky` (`64.3%`, `1.18 s` cold), `grass` (`40.6%`, `785 ms`).
  - `CLIPSeg`: `"bird"` (`18.9%`, `1.28 s`).
  - `MobileSAM`: click 1 (`IoU=0.939`, `1.09 s` cold), click 2 cached (`42.4 ms`, `25.8×` faster).
  - `LaMa`: `15.9 s` cold, unmasked corner `MAE=0.000` (bit-exact seam preservation).
  - `Style I/O`: export/import `5` entries round-trip verified; `Batch Auto-Edit`: `5` images exported with `0` errors.
  - `fast_guided_filter`: automatically downsamples images exceeding `2400×1600` (~3.8 MP) to bound peak RAM on 90 MP photos.

## Personal Edit Style (`style_ai.rs` v3)
- **Scene-aware learning & tone curve FT (`style_ai.rs` v3)**:
  - **Auto-record on Export / `"この編集を学習"` / `learn_style` bridge action**: Saves a deterministic **40-dim** feature vector (16-bin luminance histogram, 7 percentiles `p05..p95`, 3-zone spatial luminance, 7 color-band ratios, saturation/std/dark/bright), detected scene class (8 categories via `classify_scene`), 8 **editable** slider values, and rendered `after_pcts` atomically into `~/.image_editor_data/user_profiles/<user>.json` (`0700` dir / `0600` file, username sanitized against path traversal, capped at 200 entries).
  - **3-tier prediction (`auto_edit`)**:
    1. **`>= 5` feature pairs**: Scene-weighted Ridge regression (`< 1 ms`, zero external ML runtime) predicting **editable sliders** plus a monotonic 5-point editable `tone_curves.rgb` curve synthesized from target `p05..p95`.
    2. **`1–4` legacy/partial entries**: Simple history mean (backward compatible with legacy JSON profiles).
    3. **`0` entries**: `compute_auto_levels` fallback.
  - **Synthetic benchmark (`style_ai` unit test, not real human edit pairs)**: `p05..p95` MAE `auto_levels=0.1912 / mean=0.1491 → v3=0.0078`, `temp_MAE 14.0 → 0.0`.
  - **Bridge actions**: `learn_style`, `style_status`, `auto_edit` (plus `style_learned` metadata on `export`).

## Measured Performance (Linux x86_64, 16-core CPU, X11/OpenGL `glow`, Release)
| Workload | Legacy Python (`1400px`) | `FocalRAW` (`1400px`) | Notes |
| --- | ---: | ---: | --- |
| `Eibsee_Alps_CC0.jpg` (`4608×3456`) Decode | `181.2 ms` | **`108.6 ms`** | `1.7×` faster |
| `Eibsee_Alps_CC0.jpg` Full FX (`1400×1050`) | `411.7 ms` | **`27.7 ms`** | **`14.9×` faster** |
| `Nikon_D700_CC0.NEF` (`4256×2832`) Decode | `136.5 ms` | **`50.1 ms`** | `2.7×` faster |
| `Mount_Fuji_sunset_CC0.jpg` (**90.5 MP**, `11650×7767`) | — | **`390.5 ms` dec / `8.1 ms` FX / `2.70 s` export** | `JPG MAE = 0.51 / P99 = 2` |

Preview-vs-Export parity verified across 18 real-photo cases (`DSC_7100.JPG` PNG `MAE 0.00–0.58 / P99 ≤ 2`, JPG `MAE 0.66–1.08 / P99 ≤ 4`; high-frequency outdoor landscape `4032×3024` `vivid combo PNG MAE = 1.60`).

## Keyboard Shortcuts
| Key | Action |
| --- | --- |
| `Ctrl+O` / `Ctrl+E` | Open file / Export |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `S` / `\` / `J` | Split-Wipe compare / Full Before-After / Highlight & Shadow clipping zebra |
| `Ctrl+Shift+C` / `Ctrl+Shift+V` | Copy / Paste adjustments |
| `F` | Focus mode (hide side panels) |
| `R` | Reset active layer adjustments (undoable) |
| `0` / `1` | Zoom Fit / 100% |
| `[` / `]` | Decrease / Increase brush size |
| Double-click label | Reset individual slider |

## Build from Source (All OSes)
```bash
cargo test --release
cargo build --release
./launch.sh --user default /path/to/photos/
```

## AI-Native Control Bridge (`bridge.rs`)
Binds strictly to `127.0.0.1` (random ephemeral port) and writes a `0600` bearer token file to `~/.image_editor_data/agent_bridge.json` (automatically removed on clean exit). Supports constant-time auth, 256 KB body cap, and strict action allowlist:

`state`, `open`, `set_adjustments`, `preset`, `reset`, `auto_levels`, `auto_edit`, `learn_style`, `style_status`, `export_style`, `import_style`, `batch_auto_edit`, `set_lang`, `wb`, `set_raw_mode`, `auto_cutout`, `cutout_models`, `select_class`, `select_text`, `sam_click`, `sam_reset`, `refine_mask`, `decontaminate_edges`, `inpaint_mask`, `crop`, `rotate`, `flip`, `resize`, `add_text`, `layer_*`, `undo`, `redo`, `compare`, `clipping`, `split`, `tab`, `zoom`, `screenshot`, `export`, `quit`.

## Known Limitations
- **RAW proprietary compression**: `rawler 0.8.0` supports 738+ cameras including Canon `.CR3`, Nikon Z6/Z7/Z8/Z9, Sony α7 IV/R V, Fujifilm X-T3–T5/X100VI compressed `.RAF`, OM-1, and Panasonic S5/GH6. Proprietary compressed variants not yet decoded (e.g. Nikon Z 8 `HE`/`HE*` 8-bit) automatically fall back to the full-resolution embedded camera JPEG (`8256×5504`) with an explicit status-bar notice.
- **LGPL-2.1 notice**: `FocalRAW` source is MIT; the `rawler` dependency is licensed under LGPL-2.1.
- **Auto subject cutout**: Requires optional ONNX model files (`birefnet_lite.onnx`, or `isnet-general-use.onnx` + `mobile_sam_encoder.onnx` + `focalraw_decoder_v4.onnx`) placed in `$FOCALRAW_MODELS_DIR`, `<exe_dir>/models/`, or `~/.image_editor_data/models/`. Without models, `auto_cutout` falls back to fast K-Means border-color matting (`~42–113 ms`), which excels on clean/product backgrounds but has softer edges on complex scenes. Native-resolution `fast_guided_filter` in `focalraw_v4` can use substantial RAM on very large (e.g. 90 MP) images.
- **High-frequency `1:1` sharpening**: Preview uses a `1400 px` working buffer (`MAE 1.06–1.60` on dense pine needles vs full-res export).
- **Display server / OS**: Real-device GUI verified on Linux X11 + OpenGL (`glow`) and Windows 11 (Build `26300`, OpenGL `glow`). Physical macOS GUI launch is untested (see Supported OS table above).

## License
[MIT](LICENSE)
