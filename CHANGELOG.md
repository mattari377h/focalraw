# Changelog

## v1.2.4 — 2026-12-31
### Fixed & Verified
- **Unambiguous EXIF Timezone & `mtime` Timestamp Display (`culling.rs` / `culler.rs` / `app.rs`)**:
  - Added `format_timestamp_label`, `parse_exif_datetime_header_with_offset`, and `fast_capture_timestamp_with_offset` (keeping existing public APIs backward-compatible).
  - EXIF timestamps with `OffsetTime*` now display camera wall-clock time plus `±HH:MM [EXIF]` (e.g., `2026-12-30 10:00 +09:00 [EXIF]`), naive EXIF displays `[EXIF]`, and file `mtime` fallbacks explicitly display `UTC [mtime]`.
  - Chronological sorting stays UTC-normalized; added `(UTC)` tooltip clarification on the `Here` / `ここ` start-filter button.
- **Full Functional Re-Verification**: Verified `fmt --check`, `clippy -D warnings`, `miru-core --lib` `34/34`, `miru-app` `10/10`, and live GUI smoke checks (culling, grid, pure-Rust AI learner, `dHash64` burst grouping, 3-up sync compare `250%`, `キー設定` modal, `0600` persistence, and loopback bearer auth `401`/`401`/`200`).

## v1.2.3 — 2026-12-31
### Added & Hardened
- **2–4 Photo Side-by-Side Compare Mode (`V`) & `dhash64` Burst Grouping**:
  - Added synchronized-zoom/pan Compare Mode (`V`, remappable; `2`/`3`/`4` panes, drag/wheel pans and zooms all panes in lockstep, `Z` toggles Fit↔250%, per-pane sharpness `★鮮`, AI `%`, and 1-click Pick/Reject/Unrated/Edit).
  - Added pure-Rust `group_similar_by_dhash` union-find clustering (`厳(8) / 中(12) / 緩(16)` toggle inside Grid View), framing similar burst shots with `★最鮮鋭` sharpest-frame badge and 1-click `この連写を並列比較`.
- **Culling Grid View (`G`), Multi-Select & Local Cull AI Learner (`cull_ai.rs`)**:
  - Added zoomable multi-column **Grid View (`G`, remappable)** with card-size slider (`120–320px`), `Shift`/`Ctrl+Click` range/multi-select, bulk Pick/Reject/Unrated/Virtual Folder actions, sharpness badge (`鮮`), virtual folder count badge, and double-click jump to Loupe view.
  - Added pure-Rust **`cull_ai.rs`** (10 interpretable focus/exposure features + `dhash64` helper + adaptive L2 logistic learner with leave-one-out accuracy and `>=3` per class maturity guard). **`AI選別を学習` / `Train AI`** persists SHA-256-hashed labels atomically (`0600` + `.bak`/`.corrupt.bak` lock) to `~/.image_editor_data/cull_ai_profile.json` without storing raw paths or images; **`AI仮選別`** pre-sorts unrated photos only (`>=72%` / `<=28%`).
  - Replaced missing-glyph `✎` rename button with `改` (`Ed`).
- **User-Remappable Keyboard Shortcuts (`keymap.rs`)**:
  - In-app **`キー設定` / `Keys`** modal covering 26 actions across `Global`, `Culling`, and `Editor` scopes (up to 3 bindings per action, Ctrl/Shift/Alt support, dynamic button labels reflecting active keys, conflict detection + 1-click Swap, per-action & full reset).
  - Atomic `0600` persistence at `~/.image_editor_data/keymap.json` with `.bak` and `.corrupt.bak` overwrite lock (merges newly added actions automatically).
- **Fast Non-Destructive Culling / Selection Mode (`C`)**:
  - Pick (`P`/`↑`), Reject (`X`/`↓`/`Del`), Unrated (`U`/`Bksp`), navigation (`←`/`→`/`A`/`D`/`Space`), auto-advance (`N`), 100% zoom (`Z`), virtual folders (`1`–`9`) with atomic `0600` UTF-8 path-list export, and `Enter` jump directly into the editor — without moving or copying original images.
  - Progressive `<=64 KB` EXIF header scan (`DateTimeOriginal`/`DateTimeDigitized`/`DateTime`) with `OffsetTimeOriginal`/`OffsetTimeDigitized`/`OffsetTime` (`0x9011`/`0x9012`/`0x9010`) UTC offset normalization, sorting (`Name`, `ChronoAsc`, `ChronoDesc`), and start-date filtering.
  - Safety guards: atomic `0600` `culling_catalog.json` with `.bak` and `.corrupt.bak` overwrite lock (`load_failed_corrupt`), `96 MiB` RAW fast-read cap (`decode_fast_preview`), and shared failed-path set across prefetch workers to prevent decode retry loops.

## v1.2.2 — 2026-12-30
- **macOS 11.0+ Apple Silicon (`arm64`) Support**: Aligned Apple Silicon build to official Microsoft ORT `1.19.2` (`minos=11.0`, dynamic `@rpath` bundle), matching Intel Mac (`macOS 11.0+`).
- **CI / Packaging Fix**: Applied `cargo fmt` fixes (`xmp.rs`, `project.rs`, `mcp.rs`, `app.rs`, `style_eval.rs`) and switched `build.yml` `Info.plist` version strings to read `Cargo.toml` dynamically.
- **Docs**: Updated `README.md` download table and install notes for `v1.2.2` (`macOS 11.0+` on both `arm64` and `x86_64`).

## v1.2.1 — 2026-12-30
### Added & Improved
- **Original App Icon (`S2`)**: Split-wipe `F` icon (`2048px 2×AA`) wired across runtime window (`ViewportBuilder::with_icon`), Linux (`.desktop` + `focalraw.png`), Windows (`focalraw.ico`), and macOS (`FocalRAW.icns` + `CFBundleIconFile`).
- **macOS 11.0+ Intel Support**: Switched Intel Mac build from ORT `1.23.2` (`minos=13.4`) to official Microsoft ORT `1.19.2` (`minos=11.0`, `API 19`), verified on native `macos-26-intel`.
- **Pure-Rust MCP Server (`focalraw --mcp`)**: Built-in stdio JSON-RPC 2.0 MCP server exposing 17 tools over the `127.0.0.1` loopback `0600` bearer-authenticated bridge (zero Python/Node required).
- **Adobe XMP Sidecar, 16-bit Containers & Portable Project Format**:
  - `.xmp` export/import (`crs:*` tags for Lightroom/ACR/darktable + lossless `focalraw:*` round-trip, 1 MB cap).
  - `16-bit TIFF` / `16-bit PNG` container export (scaled from 8-bit internal layer buffer) and `WebP` / `.json` sidecar export.
  - Self-contained `.focalraw` multi-layer lossless project save/load (PNG+mask base64, `128 MB / 16384px / 64-layer` caps, atomic `.tmp` rename).
- **License-Audited Model Registry (`model_manager`)**: Pure-Rust FIPS 180-4 SHA-256 verification and explicit commercial-use flags (`SegFormer-B2` NVIDIA non-commercial & `LaMa` ambiguous marked user-supplied only / non-auto-download).
- **Style Evaluation Harness (`style_eval`)**: Opt-in local `0600` JSONL `(ai_proposed, human_final)` delta logger for measuring manual edit reduction without storing paths or images.

## v1.2.0 — 2026-12-24
### Changed & Added
- **Multi-Brand Pure-Rust RAW Upgrade (`rawloader 0.37` → `rawler 0.8.0`)**: Expanded camera database from **507 → 738 cameras** and supported extensions from **9 → 31** (`.CR3`, `.NEF`, `.NRW`, `.ARW`, `.RAF`, `.ORF`, `.RW2`, `.RWL`, `.PEF`, `.DNG`, `.SRW`, `.3FR`, `.FFF`, `.IIQ`, `.MRW`, `.X3F`, etc.).
- **Higher-Quality RAW Demosaic & Color**: Uses `rawler`'s PPG Bayer demosaic, X-Trans demosaic, Fuji SuperCCD rotation, active/default sensor crops, and Bradford D65 color matrices (`Nikon D700 raw_srgb` `MAE 19.9 → 12.1`; `Nikon Z 6 14bit` now natively develops at `6048×4024`).
- **Crash-Resilient Fallback**: Wrapped all `rawler` decoding and preview calls in `std::panic::catch_unwind`; selects the highest-resolution embedded preview across TIFF scanning and `rawler` (`.CR3` ISOBMFF, `.RAF`). Unsupported variants (e.g. Nikon Z 8 `HE`) cleanly fall back to full-res embedded JPEG (`8256×5504`) with an explicit UI notice.
- **Verified 9-Camera CC0 RAW Matrix**: Tested `canon_r6.cr3`, `fuji_xt4.raf`, `sony_a7m4.arw`, `om_om1.orf`, `pana_s5.rw2`, `pentax_k3m3.pef`, `nikon_z8_he.nef`, `nikon_d700.nef`, and `nikon_z6.nef` — **9/9 PASS** (`8/9` native `rawler`, `1/9` full-res embedded JPEG fallback).

## v1.1.0 — 2026-12-24
### Added & Improved
- **Highlight/Shadow Clipping Zebra Warning (`J`)**: Live red (`>=252`) / blue (`<=3`) clipping overlay (preview-only, never modifies exports).
- **Zoom-to-Cursor**: Scroll wheel zooms cleanly around the exact pixel under the mouse pointer.
- **Copy/Paste Adjustments (`Ctrl+Shift+C` / `Ctrl+Shift+V`) & Batch Export (`一括書出`)**: Copy active adjustments and export all loaded images with current settings and JPEG quality.
- **Cross-Platform Portability**: `#[cfg(unix)]` guards on `OpenOptionsExt::mode(0o600)` so non-Unix targets compile cleanly.
- **CLI Flags**: Added `--version` / `-V` and `--help` / `-h`.
- **Static Quality & Tests**: Zero warnings under `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check`, added `miru-app` auth/bridge unit tests, and enforced both in GitHub Actions CI.

## v1.0.0 — 2026-12-24
Initial public release of **Miru Photo Editor (Rust / `miru-photo-rs`)**.

### Added
- **Fused Parallel Pipeline (`miru-core`)**: Single-pass `rayon` float32 + LUT engine for Exposure (EV), Brightness, Contrast, Saturation, Shadows, Highlights, Temperature (K), Tint, Sharpness (resolution-scaled unsharp mask), Blur (resolution-scaled separable Gaussian), Vignette, Grayscale, Exact Neutral WB Gains, and 5-channel sequential Tone Curves (`RGB -> Luminosity -> R/G/B`).
- **RAW & High-Resolution Decoding**: Fast embedded camera JPEG + EXIF orientation extractor for Nikon/Canon/Sony RAW files, plus pure-Rust `rawloader` Bayer demosaic with row-normalized `cam->XYZ->sRGB` D65 3×3 color matrix, sensor crop, and graceful embedded-JPEG fallback (with explicit UI decode note when fallback triggers). Tested up to **90.5 MP** (`11650×7767`).
- **Layers, Masks & Editing Tools**: Add/Delete/Duplicate/Reorder/Merge Down/Flatten, Opacity, 6 blend modes (`Normal`, `Multiply`, `Screen`, `Overlay`, `Darken`, `Lighten`), Mask display & painting, offline K-Means subject cutout, Crop (with aspect ratio presets `Free`/`16:9`/`3:2`/`4:3`/`1:1`), Rotate, Flip, Resize (Lanczos3), Rect/Ellipse Selection (`mask`/`delete`/`fill`), Brush, Eraser, Healing Brush, Color Picker, and CJK Text Layers (`ab_glyph`).
- **Desktop UX (`miru-app`)**: Flat matte dark `egui`/`eframe` (`glow` + X11) UI with single amber accent (`#e8b84a`), interactive **Before/After Split-Wipe (`S`)** and full toggle (`\`), 6 1-click Film/Color Presets, double-click slider reset, drag-and-drop file/folder open, configurable JPEG export quality (`60..=100`, default `95`), persistent user preferences (`0o600`), fixed `120×120` WB magnifier with crosshair, and live histogram.
- **AI-Native Loopback Bridge (`bridge.rs`)**: `127.0.0.1`-only HTTP+JSON server with 192-bit bearer token (`0o600`), constant-time comparison, 256 KB body limit, strict action allowlist, and live Qt/Python `photo_ctl.py` compatibility.
- **Tests & CI**: Unit tests, real-photo Preview-vs-Export parity audits, CC0 D700/Z6/Alps/90.5MP Mt. Fuji audits, and GitHub Actions CI workflow.
