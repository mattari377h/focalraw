use crate::bridge::{AgentBridge, BridgeRequest};
use crate::culler::{DirScanHandle, FastPreviewCache, PreviewHit, ScanEvent};
use crate::i18n::Lang;
use crate::keymap::{KeyAction, KeyCombo, KeyConflict, KeyScope, Keymap};
use crate::updater::{
    check_latest_release, is_safe_release_url, UpdateCheckOutcome, RELEASES_PAGE_URL,
};
use crate::widgets::{
    apply_flat_dark_theme, draw_checkerboard, load_japanese_fonts, tone_curve_widget, ACCENT,
    BG_BASE, BG_PANEL, BG_WIDGET, BORDER, TEXT, TEXT_MUTED,
};
use egui::{
    Color32, ColorImage, Key, Pos2, Rect, RichText, Sense, Stroke, TextureHandle, TextureOptions,
    Vec2,
};
use image::RgbaImage;
use miru_core::cull_ai::{
    dhash64_rgba, extract_features_rgba, group_similar_by_dhash, hash_path_key, CullAiProfile,
    CullFeatures, MIN_SAMPLES_PER_CLASS,
};
use miru_core::culling::{
    cmp_order, compute_nav_target, compute_post_rate_target, fast_capture_timestamp_with_offset,
    format_timestamp, format_timestamp_label, matches_status_filter, parse_start_filter,
    passes_start_filter, CullCatalog, CullFilter, CullStatus, SortOrder,
};
use miru_core::export::export_document_with_quality;
use miru_core::model::{Adjustments, BlendMode, CurveChannel, Document, Layer, RawMode};
use miru_core::neural_cutout::{
    clear_sam_mask_cache, decontaminate_edges, discover_models, refine_mask_guided,
    run_clipseg_text, run_cutout, run_lama_inpaint, run_sam_click, run_segformer_class, CutoutMode,
    ModelInventory, SegClass,
};
use miru_core::pipeline::{
    composite_document, composite_original, compute_auto_levels, compute_exact_wb,
    find_auto_wb_point, Histogram,
};
use miru_core::presets::ColorPreset;
use miru_core::raw::{decode_image_with_note, decode_thumbnail, is_supported_image};
use miru_core::style_ai::{
    export_profile_json, import_profile_json, predict_user_style_lang, profile_summary,
    record_user_style_lang,
};
use miru_core::tools::{
    apply_brush_dab, apply_healing_brush, apply_mask_dab, apply_selection_action, crop_doc,
    delete_active_layer, duplicate_active_layer, flatten_doc, flip_doc, merge_down_active_layer,
    move_active_layer_down, move_active_layer_up, render_text_layer, resize_doc, rotate_doc,
};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTool {
    None,
    Dropper,
    ColorPicker,
    Healing,
    Brush,
    Eraser,
    MaskPaintWhite,
    MaskPaintBlack,
    Crop,
    RectSelect,
    EllipseSelect,
    SamSelect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RightTab {
    Basic,
    ToneCurve,
    Tools,
}

struct ThumbItem {
    path: PathBuf,
    name: String,
    texture: Option<TextureHandle>,
    capture_ts: i64,
    ts_is_exif: bool,
    ts_offset_secs: Option<i64>,
    cull_features: Option<CullFeatures>,
    dhash: Option<u64>,
}

pub struct MiruPhotoApp {
    username: String,
    lang: Lang,
    doc: Document,
    raw_mode: RawMode,
    cutout_mode: CutoutMode,
    seg_class: SegClass,
    clip_prompt: String,
    sam_points: Vec<(f32, f32, i32)>,
    mask_shift: f32,
    mask_softness: f32,
    mask_clean_islands: bool,
    model_inventory: ModelInventory,
    show_original: bool,
    display_mask: bool,
    focus_mode: bool,
    active_tab: RightTab,
    active_tool: ActiveTool,
    curve_channel: CurveChannel,
    curve_drag_idx: Option<usize>,

    // Browser
    items: Vec<ThumbItem>,
    favorites: HashSet<PathBuf>,
    only_favorites: bool,
    thumb_tx: Sender<(PathBuf, RgbaImage)>,
    thumb_rx: Receiver<(PathBuf, RgbaImage)>,

    // Rendering / caches
    canvas_tex: Option<TextureHandle>,
    orig_tex: Option<TextureHandle>,
    canvas_tex_rev: u64,
    canvas_tex_orig: bool,
    canvas_tex_mask: bool,
    show_clipping: bool,
    canvas_tex_clip: bool,
    split_mode: bool,
    split_pos: f32,
    dragging_split: bool,
    clipboard_adj: Option<Adjustments>,
    last_preview_rgba: Option<RgbaImage>,
    histogram: Option<Histogram>,
    last_render_ms: f32,
    decode_note: Option<String>,
    jpeg_quality: u8,
    crop_aspect: Option<f32>, // None=free, Some(w/h)
    active_preset: ColorPreset,

    // Canvas interaction
    zoom: f32,
    pan: Vec2,
    user_zoomed: bool,
    drag_start_px: Option<[f32; 2]>,
    drag_cur_px: Option<[f32; 2]>,
    healing_source: Option<[f32; 2]>,
    hover_img_px: Option<[f32; 2]>,
    magnifier_tex: Option<TextureHandle>,
    magnifier_key: (i32, i32, u64),
    slider_undo_pushed: bool,

    // Tool options
    brush_size: f32,
    brush_color: [u8; 4],
    select_action: &'static str, // mask | delete | fill
    text_input: String,
    text_size: f32,
    resize_w: u32,
    resize_h: u32,

    // Status & AI Bridge
    status_msg: String,
    bridge: Option<AgentBridge>,
    pending_shot_reply: Option<(mpsc::Sender<(u16, Value)>, PathBuf)>,

    // Opt-in Update Notifier (never auto-runs on startup, never downloads binaries)
    update_rx: Option<Receiver<UpdateCheckOutcome>>,
    update_checking: bool,
    update_available: Option<(String, String)>,

    // Culling (Pick / Reject + non-destructive virtual folders + fast prefetch + Grid + AI learner)
    cull_catalog: CullCatalog,
    cull_mode: bool,
    cull_grid_mode: bool,
    cull_compare_mode: bool,
    cull_compare_paths: Vec<PathBuf>,
    cull_compare_sync_zoom: f32,
    cull_compare_pan: Vec2,
    cull_burst_group_on: bool,
    cull_burst_hamming: u32,
    cull_grid_size: f32,
    cull_selected: HashSet<PathBuf>,
    cull_select_anchor: Option<PathBuf>,
    cull_ai: CullAiProfile,
    cull_ai_show_scores: bool,
    cull_filter: CullFilter,
    active_folder_id: Option<String>,
    cull_foreign_paths: HashSet<PathBuf>,
    cull_active_path: Option<PathBuf>,
    cull_cache: FastPreviewCache,
    cull_zoom_100: bool,
    cull_dirty_at: Option<Instant>,
    cull_new_folder_name: String,
    cull_editing_folder_id: Option<String>,
    cull_editing_folder_name: String,
    cull_confirm_delete_folder: Option<String>,
    cull_start_input: String,
    cull_start_ts: Option<i64>,
    dir_scan: Option<DirScanHandle>,

    // User-remappable keybindings (~/.image_editor_data/keymap.json)
    keymap: Keymap,
    keymap_open: bool,
    keymap_capturing: Option<(KeyAction, usize)>,
    keymap_pending_conflict: Option<(KeyAction, usize, KeyCombo, KeyConflict)>,
    keymap_msg: Option<String>,
}

impl MiruPhotoApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        username: String,
        startup_paths: Vec<PathBuf>,
        lang_override: Option<String>,
    ) -> Self {
        load_japanese_fonts(&cc.egui_ctx);
        apply_flat_dark_theme(&cc.egui_ctx);

        let (thumb_tx, thumb_rx) = mpsc::channel();
        let bridge = match AgentBridge::start(cc.egui_ctx.clone()) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("AgentBridge failed: {e}");
                None
            }
        };
        let bridge_info = bridge
            .as_ref()
            .map(|b| format!("AI Bridge: 127.0.0.1:{}", b.port))
            .unwrap_or_else(|| "AI Bridge: off".into());

        let (saved_favs, saved_raw, saved_q, saved_lang) = load_prefs();
        let (cull_catalog, cull_warn) = CullCatalog::load_default();
        let (cull_ai, cull_ai_warn) = CullAiProfile::load_default();
        let (keymap, km_warn) = Keymap::load_default();
        let cull_cache = FastPreviewCache::new(cc.egui_ctx.clone());
        let lang = lang_override
            .as_deref()
            .map(Lang::from_code)
            .unwrap_or(saved_lang);
        let warns: Vec<String> = [cull_warn, cull_ai_warn, km_warn]
            .into_iter()
            .flatten()
            .collect();
        let init_status = if !warns.is_empty() {
            format!("⚠ {}  |  {bridge_info}", warns.join(" / "))
        } else {
            format!(
                "準備完了  |  {bridge_info}  |  {}: 選別  {}: 集中  {}: 分割比較  {}: 比較",
                keymap.primary_label(KeyAction::ToggleCull),
                keymap.primary_label(KeyAction::EditFocusToggle),
                keymap.primary_label(KeyAction::EditSplitToggle),
                keymap.primary_label(KeyAction::EditCompareOriginal),
            )
        };
        let mut app = Self {
            username,
            lang,
            doc: Document::default(),
            raw_mode: saved_raw,
            cutout_mode: CutoutMode::Auto,
            seg_class: SegClass::Sky,
            clip_prompt: "sky".into(),
            sam_points: Vec::new(),
            mask_shift: 0.0,
            mask_softness: 1.0,
            mask_clean_islands: true,
            model_inventory: discover_models(),
            show_original: false,
            display_mask: false,
            focus_mode: false,
            active_tab: RightTab::Basic,
            active_tool: ActiveTool::None,
            curve_channel: CurveChannel::Rgb,
            curve_drag_idx: None,

            items: Vec::new(),
            favorites: saved_favs,
            only_favorites: false,
            thumb_tx,
            thumb_rx,

            canvas_tex: None,
            orig_tex: None,
            canvas_tex_rev: 0,
            canvas_tex_orig: false,
            canvas_tex_mask: false,
            show_clipping: false,
            canvas_tex_clip: false,
            split_mode: false,
            split_pos: 0.5,
            dragging_split: false,
            clipboard_adj: None,
            last_preview_rgba: None,
            histogram: None,
            last_render_ms: 0.0,
            decode_note: None,
            jpeg_quality: saved_q,
            crop_aspect: None,
            active_preset: ColorPreset::Original,

            zoom: 1.0,
            pan: Vec2::ZERO,
            user_zoomed: false,
            drag_start_px: None,
            drag_cur_px: None,
            healing_source: None,
            hover_img_px: None,
            magnifier_tex: None,
            magnifier_key: (-1, -1, 0),
            slider_undo_pushed: false,

            brush_size: 22.0,
            brush_color: [232, 184, 74, 255],
            select_action: "mask",
            text_input: "FocalRAW".into(),
            text_size: 96.0,
            resize_w: 1920,
            resize_h: 1280,

            status_msg: init_status,
            bridge,
            pending_shot_reply: None,
            update_rx: None,
            update_checking: false,
            update_available: None,
            cull_catalog,
            cull_mode: false,
            cull_grid_mode: false,
            cull_compare_mode: false,
            cull_compare_paths: Vec::new(),
            cull_compare_sync_zoom: 1.0,
            cull_compare_pan: Vec2::ZERO,
            cull_burst_group_on: false,
            cull_burst_hamming: 12,
            cull_grid_size: 196.0,
            cull_selected: HashSet::new(),
            cull_select_anchor: None,
            cull_ai,
            cull_ai_show_scores: true,
            cull_filter: CullFilter::All,
            active_folder_id: None,
            cull_foreign_paths: HashSet::new(),
            cull_active_path: None,
            cull_cache,
            cull_zoom_100: false,
            cull_dirty_at: None,
            cull_new_folder_name: String::new(),
            cull_editing_folder_id: None,
            cull_editing_folder_name: String::new(),
            cull_confirm_delete_folder: None,
            cull_start_input: String::new(),
            cull_start_ts: None,
            dir_scan: None,
            keymap,
            keymap_open: false,
            keymap_capturing: None,
            keymap_pending_conflict: None,
            keymap_msg: None,
        };

        // Load CLI startup paths immediately
        let mut files = Vec::new();
        for p in startup_paths {
            if p.is_dir() {
                files.extend(collect_images_in_dir(&p));
            } else if p.is_file() && is_supported_image(&p) {
                files.push(p);
            }
        }
        if !files.is_empty() {
            app.add_paths(files.clone(), &cc.egui_ctx);
            if files.len() > 1 {
                app.cull_mode = true;
                app.cull_active_path = app.visible_cull_paths().first().cloned();
                if let Some(ref first) = app.cull_active_path.clone() {
                    let vis = app.visible_cull_paths();
                    let _ = app.cull_cache.request(&cc.egui_ctx, &vis, first);
                }
            } else {
                app.cull_active_path = Some(files[0].clone());
                app.load_image_path(&files[0]);
            }
        }
        app
    }

    fn add_paths(&mut self, paths: Vec<PathBuf>, ctx: &egui::Context) {
        let entries: Vec<(PathBuf, i64, bool, Option<i64>)> = paths
            .into_iter()
            .map(|p| {
                let (ts, is_exif, off) = fast_capture_timestamp_with_offset(&p);
                (p, ts, is_exif, off)
            })
            .collect();
        self.add_paths_with_ts(entries, ctx);
    }

    fn add_paths_with_ts(
        &mut self,
        entries: Vec<(PathBuf, i64, bool, Option<i64>)>,
        ctx: &egui::Context,
    ) {
        let mut new_paths = Vec::new();
        for (p, capture_ts, ts_is_exif, ts_offset_secs) in entries {
            if self.items.iter().any(|it| it.path == p) {
                continue;
            }
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            self.items.push(ThumbItem {
                path: p.clone(),
                name,
                texture: None,
                capture_ts,
                ts_is_exif,
                ts_offset_secs,
                cull_features: None,
                dhash: None,
            });
            new_paths.push(p);
        }
        if !new_paths.is_empty() {
            self.resort_items();
            let tx = self.thumb_tx.clone();
            let ctx_c = ctx.clone();
            thread::spawn(move || {
                for p in new_paths {
                    if let Ok(img) = decode_thumbnail(&p, 128) {
                        let _ = tx.send((p, img.to_rgba8()));
                        ctx_c.request_repaint();
                    }
                }
            });
        }
    }

    fn resort_items(&mut self) {
        let order = self.cull_catalog.sort_order;
        self.items
            .sort_by(|a, b| cmp_order(order, &a.name, a.capture_ts, &b.name, b.capture_ts));
    }

    fn recompute_start_ts(&mut self) {
        let end_of_day = self.cull_catalog.sort_order == SortOrder::ChronoDesc;
        self.cull_start_ts = parse_start_filter(&self.cull_start_input, end_of_day);
    }

    fn start_progressive_folder(&mut self, dir: PathBuf, ctx: &egui::Context) {
        self.items.clear();
        self.cull_foreign_paths.clear();
        self.active_folder_id = None;
        self.cull_filter = CullFilter::All;
        self.cull_active_path = None;
        self.cull_compare_mode = false;
        self.cull_selected.clear();
        self.cull_select_anchor = None;
        self.cull_mode = true;
        self.dir_scan = Some(DirScanHandle::start(
            dir.clone(),
            self.cull_catalog.sort_order,
            ctx.clone(),
        ));
        self.status_msg = format!(
            "{}: {} ({})",
            self.lang.t("順次読込開始", "Streaming folder"),
            dir.display(),
            self.cull_catalog.sort_order.label(self.lang == Lang::En)
        );
    }

    fn drain_dir_scan(&mut self, ctx: &egui::Context) {
        let mut batches = Vec::new();
        let mut done_val = None;
        let mut total_val = None;
        let mut finished = false;
        if let Some(ref mut scan) = self.dir_scan {
            while let Ok(ev) = scan.rx.try_recv() {
                match ev {
                    ScanEvent::Batch {
                        entries,
                        done,
                        total,
                    } => {
                        done_val = Some(done);
                        total_val = Some(total);
                        batches.push(entries);
                    }
                    ScanEvent::Finished { total } => {
                        total_val = Some(total);
                        done_val = Some(total);
                        finished = true;
                    }
                }
            }
            if let Some(d) = done_val {
                scan.done = d;
            }
            if let Some(t) = total_val {
                scan.total = t;
            }
            if finished {
                scan.finished = true;
            }
        }
        let mut added_any = false;
        for b in batches {
            let tuples = b
                .into_iter()
                .map(|e| (e.path, e.ts_secs, e.is_exif, e.tz_offset_secs))
                .collect();
            self.add_paths_with_ts(tuples, ctx);
            added_any = true;
        }
        if added_any {
            let vis = self.visible_cull_paths();
            if self.cull_active_path.is_none() {
                if let Some(first) = vis.first().cloned() {
                    self.cull_active_path = Some(first.clone());
                    let _ = self.cull_cache.request(ctx, &vis, &first);
                    if !self.cull_mode && self.doc.layers.is_empty() {
                        if let Some(pick) = self.visible_edit_paths().first().cloned() {
                            self.load_image_path(&pick);
                        }
                    }
                }
            } else if let Some(cur) = self.cull_active_path.clone() {
                self.cull_cache.set_window(&vis, &cur);
            }
        }
        if finished {
            let count = self.items.len();
            self.status_msg = format!(
                "{}: {count} {}",
                self.lang.t("読込完了", "Loaded"),
                self.lang.t("枚", "photos")
            );
            self.dir_scan = None;
        }
    }

    fn mark_cull_dirty(&mut self) {
        self.cull_dirty_at = Some(Instant::now());
    }

    fn flush_cull_catalog(&mut self, force: bool) {
        let should_save = match self.cull_dirty_at {
            Some(t) => force || t.elapsed().as_millis() >= 300,
            None => false,
        };
        if should_save {
            self.cull_dirty_at = None;
            if let Err(e) = self.cull_catalog.save_default() {
                self.status_msg = format!(
                    "{}: {e}",
                    self.lang
                        .t("選別カタログ保存エラー", "Cull catalog save error")
                );
            }
        }
    }

    fn active_status_of(&self, path: &Path) -> CullStatus {
        match self.active_folder_id {
            Some(ref fid) => self.cull_catalog.folder_status_of(fid, path),
            None => self.cull_catalog.status_of(path),
        }
    }

    fn set_active_status(&mut self, path: &Path, status: CullStatus) -> bool {
        match self.active_folder_id.clone() {
            Some(fid) => self.cull_catalog.set_folder_status(&fid, path, status),
            None => self.cull_catalog.set_status(path, status),
        }
    }

    fn active_counts(&self) -> miru_core::culling::CullCounts {
        match self.active_folder_id {
            Some(ref fid) => self
                .cull_catalog
                .folder_counts_for(fid, self.items.iter().map(|it| it.path.as_path())),
            None => self
                .cull_catalog
                .counts_for(self.items.iter().map(|it| it.path.as_path())),
        }
    }

    fn visible_cull_paths(&self) -> Vec<PathBuf> {
        let order = self.cull_catalog.sort_order;
        let start_ts = self.cull_start_ts;
        if let CullFilter::Folder(ref fid) = self.cull_filter {
            return self
                .cull_catalog
                .folder(fid)
                .map(|f| {
                    f.paths
                        .iter()
                        .filter(|p| !self.only_favorites || self.favorites.contains(*p))
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();
        }
        self.items
            .iter()
            .filter(|it| {
                (!self.only_favorites || self.favorites.contains(&it.path))
                    && passes_start_filter(it.capture_ts, order, start_ts)
                    && matches_status_filter(&self.cull_filter, self.active_status_of(&it.path))
            })
            .map(|it| it.path.clone())
            .collect()
    }

    fn visible_edit_paths(&self) -> Vec<PathBuf> {
        let order = self.cull_catalog.sort_order;
        let start_ts = self.cull_start_ts;
        self.items
            .iter()
            .filter(|it| {
                (!self.only_favorites || self.favorites.contains(&it.path))
                    && passes_start_filter(it.capture_ts, order, start_ts)
                    && self.active_status_of(&it.path) == CullStatus::Pick
            })
            .map(|it| it.path.clone())
            .collect()
    }

    fn enter_edit_mode(&mut self, preferred: Option<PathBuf>) {
        let was_unselected = preferred
            .as_ref()
            .is_some_and(|p| self.active_status_of(p) != CullStatus::Pick);
        self.cull_compare_mode = false;
        self.cull_mode = false;
        self.sync_edit_selection(preferred);
        if was_unselected {
            self.status_msg = self
                .lang
                .t(
                    "編集モードは「選択」の写真のみ表示",
                    "Edit mode shows Selected photos only",
                )
                .into();
        }
    }

    fn sync_edit_selection(&mut self, preferred: Option<PathBuf>) {
        let edit_vis = self.visible_edit_paths();
        let target = preferred
            .filter(|p| edit_vis.iter().any(|v| v == p))
            .or_else(|| {
                self.doc
                    .source_path
                    .as_ref()
                    .map(PathBuf::from)
                    .filter(|p| edit_vis.iter().any(|v| v == p))
            })
            .or_else(|| edit_vis.first().cloned());
        if let Some(p) = target {
            self.cull_active_path = Some(p.clone());
            let already_loaded = self.doc.source_path.as_deref() == Some(p.to_str().unwrap_or(""));
            if !already_loaded || self.doc.layers.is_empty() {
                self.load_image_path(&p);
            }
        } else {
            self.doc = Document::default();
            self.canvas_tex = None;
            self.orig_tex = None;
            self.cull_active_path = None;
        }
    }

    fn switch_cull_to(&mut self, path: PathBuf, ctx: &egui::Context) {
        let changed = self.cull_active_path.as_ref() != Some(&path);
        self.cull_active_path = Some(path.clone());
        if changed {
            self.cull_zoom_100 = false;
        }
        let vis = self.visible_cull_paths();
        let hit = self.cull_cache.request(ctx, &vis, &path);
        if changed {
            if let PreviewHit::Gpu(_, ms) = hit {
                self.cull_cache.record_gpu_hit(ms);
            }
        }
    }

    fn nav_cull(&mut self, delta: isize, ctx: &egui::Context) {
        let vis = self.visible_cull_paths();
        let Some(cur) = self
            .cull_active_path
            .clone()
            .or_else(|| vis.first().cloned())
        else {
            return;
        };
        if let Some(target) = compute_nav_target(&vis, &cur, delta) {
            self.switch_cull_to(target, ctx);
        }
    }

    fn apply_cull_status(&mut self, status: CullStatus, ctx: &egui::Context) {
        let cur = self
            .cull_active_path
            .clone()
            .or_else(|| self.doc.source_path.as_ref().map(PathBuf::from));
        let Some(cur) = cur else {
            return;
        };
        let vis = self.visible_cull_paths();
        let will_leave = !matches_status_filter(&self.cull_filter, status);
        let at_last = vis.last().is_some_and(|p| p == &cur);
        let next_target =
            compute_post_rate_target(&vis, &cur, will_leave, self.cull_catalog.auto_advance);

        self.set_active_status(&cur, status);
        self.mark_cull_dirty();

        let en = self.lang == Lang::En;
        let fname = cur.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let tail = if self.cull_mode && self.cull_catalog.auto_advance && at_last && !will_leave {
            if en {
                " (end)"
            } else {
                "（末尾）"
            }
        } else {
            ""
        };
        self.status_msg = format!("[{}] {fname}{tail}", status.label(en));

        if self.cull_mode {
            if let Some(t) = next_target {
                self.switch_cull_to(t, ctx);
            } else {
                self.cull_active_path = None;
            }
        }
    }

    fn clear_cull_foreign_paths(&mut self) {
        if !self.cull_foreign_paths.is_empty() {
            let foreign = std::mem::take(&mut self.cull_foreign_paths);
            self.items.retain(|it| !foreign.contains(&it.path));
            self.cull_selected.retain(|p| !foreign.contains(p));
        }
    }

    fn parent_folder_label(&self) -> Option<String> {
        self.items
            .iter()
            .find(|it| !self.cull_foreign_paths.contains(&it.path))
            .and_then(|it| it.path.parent())
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .map(|s| s.to_string())
    }

    fn close_virtual_folder(&mut self, ctx: &egui::Context) {
        let prev_active = self.cull_active_path.clone();
        self.active_folder_id = None;
        self.cull_filter = CullFilter::All;
        self.clear_cull_foreign_paths();
        if self.cull_mode {
            let vis = self.visible_cull_paths();
            if let Some(prev) = prev_active {
                if vis.iter().any(|p| p == &prev) {
                    self.switch_cull_to(prev, ctx);
                } else if let Some(first) = vis.first().cloned() {
                    self.switch_cull_to(first, ctx);
                } else {
                    self.cull_active_path = None;
                }
            } else {
                self.cull_active_path = vis.first().cloned();
            }
        } else {
            self.sync_edit_selection(prev_active);
        }
        self.status_msg = self.parent_folder_label().unwrap_or_default();
    }

    fn open_virtual_folder(&mut self, folder_id: &str, ctx: &egui::Context) {
        let Some(folder) = self.cull_catalog.folder(folder_id).cloned() else {
            return;
        };
        if self.active_folder_id.as_deref() == Some(folder_id) {
            self.close_virtual_folder(ctx);
            return;
        }
        let prev_active = self.cull_active_path.clone();
        self.clear_cull_foreign_paths();
        // Option A: activate this folder's independent 3-state selection
        // (選択 / 非選択 / 非採用) across all parent-folder photos in Cull mode;
        // Edit mode always displays only Selected (選択) photos in the active scope.
        self.active_folder_id = Some(folder_id.to_string());
        self.cull_filter = CullFilter::All;
        if self.cull_mode {
            let vis = self.visible_cull_paths();
            if let Some(cur) = prev_active
                .filter(|p| vis.iter().any(|v| v == p))
                .or_else(|| vis.first().cloned())
            {
                self.switch_cull_to(cur, ctx);
            }
        } else {
            self.sync_edit_selection(prev_active);
        }
        self.status_msg = format!("[{}] ({})", folder.name, folder.paths.len());
    }

    fn toggle_cull_folder_slot(&mut self, slot_0idx: usize, ctx: &egui::Context) {
        let Some(folder_id) = self
            .cull_catalog
            .folders
            .get(slot_0idx)
            .map(|f| f.id.clone())
        else {
            return;
        };
        self.open_virtual_folder(&folder_id, ctx);
    }

    fn enter_or_exit_cull_mode(&mut self, ctx: &egui::Context) {
        self.cull_mode = !self.cull_mode;
        if self.cull_mode {
            let vis = self.visible_cull_paths();
            let target = self
                .cull_active_path
                .clone()
                .filter(|p| vis.iter().any(|v| v == p))
                .or_else(|| {
                    self.doc
                        .source_path
                        .as_ref()
                        .map(PathBuf::from)
                        .filter(|p| vis.iter().any(|v| v == p))
                })
                .or_else(|| vis.first().cloned());
            if let Some(t) = target {
                self.switch_cull_to(t, ctx);
            }
            self.status_msg = self
                .lang
                .t(
                    "選別モード",
                    "Cull Mode: P/↑=Pick  X/↓=Reject  U=Unrated  ←/→=Nav  N=Auto-Next  1-9=Folder  Enter=Edit",
                )
                .into();
        }
    }

    fn load_image_path(&mut self, path: &Path) {
        if path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("focalraw"))
        {
            match miru_core::project::load_project(path) {
                Ok(doc) => {
                    self.doc = doc;
                    self.resize_w = self.doc.base_size.0;
                    self.resize_h = self.doc.base_size.1;
                    self.user_zoomed = false;
                    self.pan = Vec2::ZERO;
                    self.canvas_tex_rev = 0;
                    self.orig_tex = None;
                    self.active_preset = ColorPreset::Original;
                    self.sam_points.clear();
                    clear_sam_mask_cache();
                    self.decode_note = None;
                    self.status_msg = format!(
                        "プロジェクト読込完了: {} ({}レイヤー, {}×{})",
                        path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
                        self.doc.layers.len(),
                        self.doc.base_size.0,
                        self.doc.base_size.1,
                    );
                }
                Err(e) => {
                    self.status_msg = format!("プロジェクト読込エラー: {e}");
                }
            }
            return;
        }
        let t0 = Instant::now();
        match decode_image_with_note(path, self.raw_mode) {
            Ok(decoded) => {
                let dt = t0.elapsed().as_secs_f32() * 1000.0;
                self.doc = Document::from_dynamic(
                    decoded.image,
                    Some(path.to_string_lossy().into_owned()),
                );
                self.resize_w = self.doc.base_size.0;
                self.resize_h = self.doc.base_size.1;
                self.user_zoomed = false;
                self.pan = Vec2::ZERO;
                self.canvas_tex_rev = 0;
                self.orig_tex = None;
                self.active_preset = ColorPreset::Original;
                self.sam_points.clear();
                clear_sam_mask_cache();
                self.decode_note = decoded.note.clone();
                self.last_render_ms = dt;
                let note_suffix = decoded
                    .note
                    .as_deref()
                    .map(|n| format!("  ⚠ {n}"))
                    .unwrap_or_default();
                self.status_msg = format!(
                    "読込完了: {} ({}×{}, {:.1} ms, {}){note_suffix}",
                    path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
                    self.doc.base_size.0,
                    self.doc.base_size.1,
                    dt,
                    self.raw_mode.label(self.lang == Lang::En)
                );
            }
            Err(e) => {
                self.status_msg = format!("読込エラー: {e}");
            }
        }
    }

    fn save_prefs_now(&self) {
        save_prefs(&self.favorites, self.raw_mode, self.jpeg_quality, self.lang);
    }

    fn default_export_name(&self) -> String {
        if let Some(ref p) = self.doc.source_path {
            let stem = Path::new(p)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("export");
            format!("{stem}_edited.jpg")
        } else {
            "export_edited.jpg".into()
        }
    }

    fn apply_preset(&mut self, preset: ColorPreset) {
        if self.doc.layers.is_empty() {
            return;
        }
        self.doc.push_undo();
        if let Some(l) = self.doc.active_layer_mut() {
            l.adjustments = preset.build_adjustments();
            l.bump_dirty();
        }
        self.active_preset = preset;
        self.doc.invalidate_composite();
        self.status_msg = format!(
            "{}: {}",
            self.lang.t("プリセット適用", "Preset"),
            preset.label(self.lang == Lang::En)
        );
    }

    fn ensure_canvas_texture(&mut self, ctx: &egui::Context) {
        if self.doc.layers.is_empty() {
            return;
        }
        if self.split_mode && self.orig_tex.is_none() {
            if let Some(orig) = composite_original(&self.doc, true) {
                let (w, h) = orig.dimensions();
                let ci =
                    ColorImage::from_rgba_unmultiplied([w as usize, h as usize], orig.as_raw());
                self.orig_tex = Some(ctx.load_texture("canvas_orig", ci, TextureOptions::LINEAR));
            }
        }
        if self.canvas_tex.is_some()
            && self.canvas_tex_rev == self.doc.composite_rev
            && self.canvas_tex_orig == self.show_original
            && self.canvas_tex_mask == self.display_mask
            && self.canvas_tex_clip == self.show_clipping
        {
            return;
        }
        let t0 = Instant::now();
        let img_opt = if self.show_original {
            composite_original(&self.doc, true)
        } else {
            composite_document(&mut self.doc, true, self.display_mask)
        };
        if let Some(rgba) = img_opt {
            let dt = t0.elapsed().as_secs_f32() * 1000.0;
            self.last_render_ms = dt;
            self.histogram = Some(Histogram::from_rgba(&rgba));
            let display_rgba = if self.show_clipping && !self.show_original {
                let mut z = rgba.clone();
                for px in z.pixels_mut() {
                    if px[0] >= 252 || px[1] >= 252 || px[2] >= 252 {
                        px.0 = [255, 52, 52, 255];
                    } else if px[0] <= 3 && px[1] <= 3 && px[2] <= 3 {
                        px.0 = [52, 120, 255, 255];
                    }
                }
                z
            } else {
                rgba.clone()
            };
            let (w, h) = display_rgba.dimensions();
            let ci =
                ColorImage::from_rgba_unmultiplied([w as usize, h as usize], display_rgba.as_raw());
            if let Some(ref mut tex) = self.canvas_tex {
                tex.set(ci, TextureOptions::LINEAR);
            } else {
                self.canvas_tex = Some(ctx.load_texture("canvas_main", ci, TextureOptions::LINEAR));
            }
            if !self.show_original && self.split_mode {
                if let Some(orig) = composite_original(&self.doc, true) {
                    let (ow, oh) = orig.dimensions();
                    let oci = ColorImage::from_rgba_unmultiplied(
                        [ow as usize, oh as usize],
                        orig.as_raw(),
                    );
                    if let Some(ref mut ot) = self.orig_tex {
                        ot.set(oci, TextureOptions::LINEAR);
                    } else {
                        self.orig_tex =
                            Some(ctx.load_texture("canvas_orig", oci, TextureOptions::LINEAR));
                    }
                }
            }
            self.last_preview_rgba = Some(rgba);
            self.canvas_tex_rev = self.doc.composite_rev;
            self.canvas_tex_orig = self.show_original;
            self.canvas_tex_mask = self.display_mask;
            self.canvas_tex_clip = self.show_clipping;
        }
    }

    fn mark_active_dirty(&mut self) {
        if let Some(l) = self.doc.active_layer_mut() {
            l.bump_dirty();
        }
        self.doc.invalidate_composite();
    }

    fn apply_wb_at(&mut self, x: i32, y: i32) -> Result<Value, String> {
        let Some(layer) = self.doc.active_layer_ref() else {
            return Err("no active layer".into());
        };
        let src = layer.preview_image.clone();
        let Some(res) = compute_exact_wb(&src, x, y, 4) else {
            return Err("sampled region too dark".into());
        };
        self.doc.push_undo();
        if let Some(layer) = self.doc.active_layer_mut() {
            layer.adjustments.wb_gains = Some(res.gains);
            layer.adjustments.temperature = res.temp_eq;
            layer.adjustments.tint = res.tint_eq;
            layer.bump_dirty();
        }
        self.doc.invalidate_composite();
        self.status_msg = format!(
            "WB補正: ({x},{y}) RGB={:?} → gains={:?}",
            res.sampled_rgb, res.gains
        );
        Ok(json!({
            "ok": true,
            "point": [x, y],
            "wb": res
        }))
    }

    fn build_state_json(&self) -> Value {
        let counts = self
            .cull_catalog
            .counts_for(self.items.iter().map(|it| it.path.as_path()));
        let layers: Vec<Value> = self
            .doc
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                json!({
                    "index": i,
                    "name": l.name,
                    "visible": l.visible,
                    "opacity": (l.opacity * 1000.0).round() / 1000.0,
                    "blend_mode": l.blend_mode.as_api_str(),
                    "has_mask": l.mask.is_some(),
                })
            })
            .collect();
        let adj = self
            .doc
            .active_layer_ref()
            .map(|l| serde_json::to_value(&l.adjustments).unwrap_or(json!({})))
            .unwrap_or(json!({}));
        let (pw, ph) = self.doc.preview_size();
        json!({
            "ok": true,
            "engine": "rust-rayon-egui",
            "image_path": self.doc.source_path,
            "base_image_size": [self.doc.base_size.0, self.doc.base_size.1],
            "preview_size": [pw, ph],
            "last_render_ms": (self.last_render_ms * 10.0).round() / 10.0,
            "active_layer_index": self.doc.active_layer,
            "layers": layers,
            "adjustments": adj,
            "raw_mode": self.raw_mode.as_api_str(),
            "decode_note": self.decode_note,
            "jpeg_quality": self.jpeg_quality,
            "active_preset": self.active_preset.id(),
            "show_original": self.show_original,
            "show_clipping": self.show_clipping,
            "split_mode": self.split_mode,
            "split_pos": (self.split_pos * 1000.0).round() / 1000.0,
            "active_tab": match self.active_tab { RightTab::Basic => 0, RightTab::ToneCurve => 1, RightTab::Tools => 2 },
            "undo_depth": self.doc.undo_stack.len(),
            "redo_depth": self.doc.redo_stack.len(),
            "lang": self.lang.code(),
            "cull_mode": self.cull_mode,
            "cull_filter": self.cull_filter.as_api_str(),
            "cull_auto_advance": self.cull_catalog.auto_advance,
            "cull_counts": {
                "total": counts.total,
                "unrated": counts.unrated,
                "pick": counts.pick,
                "reject": counts.reject,
            },
            "cull_folders": self.cull_catalog.folders.len(),
        })
    }

    fn poll_bridge(&mut self, ctx: &egui::Context) {
        // Check screenshot events first
        if self.pending_shot_reply.is_some() {
            let shot = ctx.input(|i| {
                i.events.iter().find_map(|ev| {
                    if let egui::Event::Screenshot { image, .. } = ev {
                        Some(image.clone())
                    } else {
                        None
                    }
                })
            });
            if let Some(ci) = shot {
                if let Some((reply, out_path)) = self.pending_shot_reply.take() {
                    let [w, h] = ci.size;
                    let mut buf = Vec::with_capacity(w * h * 4);
                    for px in &ci.pixels {
                        buf.extend_from_slice(&px.to_srgba_unmultiplied());
                    }
                    let res = (|| -> Result<u64, String> {
                        if let Some(par) = out_path.parent() {
                            fs::create_dir_all(par).map_err(|e| e.to_string())?;
                        }
                        let rgba = RgbaImage::from_raw(w as u32, h as u32, buf)
                            .ok_or_else(|| "bad screenshot buffer".to_string())?;
                        rgba.save(&out_path).map_err(|e| e.to_string())?;
                        Ok(fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0))
                    })();
                    match res {
                        Ok(bytes) => {
                            let _ = reply.send((200, json!({"ok": true, "path": out_path.to_string_lossy(), "size": bytes})));
                        }
                        Err(e) => {
                            let _ = reply.send((500, json!({"ok": false, "error": e})));
                        }
                    }
                }
            }
        }

        let mut reqs = Vec::new();
        if let Some(ref b) = self.bridge {
            while let Ok(r) = b.rx.try_recv() {
                reqs.push(r);
            }
        }
        for req in reqs {
            self.handle_bridge_req(req, ctx);
        }
    }

    fn handle_bridge_req(&mut self, req: BridgeRequest, ctx: &egui::Context) {
        if req.path == "/state" {
            let _ = req.reply.send((200, self.build_state_json()));
            return;
        }
        if req.path == "/screenshot" {
            let out_path = default_shot_path();
            self.pending_shot_reply = Some((req.reply, out_path));
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
            ctx.request_repaint();
            return;
        }
        let action = req
            .payload
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let (st, body) = match action {
            "state" => (200, self.build_state_json()),
            "screenshot" => {
                let out_path = req
                    .payload
                    .get("path")
                    .and_then(|v| v.as_str())
                    .map(PathBuf::from)
                    .unwrap_or_else(default_shot_path);
                if out_path.to_string_lossy().contains('\0') {
                    (400, json!({"ok": false, "error": "invalid path"}))
                } else {
                    self.pending_shot_reply = Some((req.reply, out_path));
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
                    ctx.request_repaint();
                    return;
                }
            }
            "open" => {
                let Some(p_str) = req.payload.get("path").and_then(|v| v.as_str()) else {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "missing path"})));
                    return;
                };
                if p_str.contains('\0') {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "null byte in path"})));
                    return;
                }
                let p = PathBuf::from(p_str);
                if !p.exists() {
                    (404, json!({"ok": false, "error": "path not found"}))
                } else if p.is_dir() {
                    let files = collect_images_in_dir(&p);
                    if files.is_empty() {
                        (400, json!({"ok": false, "error": "no supported images"}))
                    } else {
                        self.add_paths(files.clone(), ctx);
                        self.load_image_path(&files[0]);
                        (
                            200,
                            json!({"ok": true, "loaded": files[0].to_string_lossy(), "count": files.len(), "base_image_size": [self.doc.base_size.0, self.doc.base_size.1]}),
                        )
                    }
                } else {
                    self.add_paths(vec![p.clone()], ctx);
                    self.load_image_path(&p);
                    (
                        200,
                        json!({"ok": true, "loaded": p.to_string_lossy(), "base_image_size": [self.doc.base_size.0, self.doc.base_size.1]}),
                    )
                }
            }
            "set_adjustments" => {
                if self.doc.layers.is_empty() {
                    (400, json!({"ok": false, "error": "no active layer"}))
                } else {
                    self.doc.push_undo();
                    let mut bad = None;
                    let mut applied = serde_json::Map::new();
                    if let Some(obj) = req.payload.as_object() {
                        if let Some(l) = self.doc.active_layer_mut() {
                            let a = &mut l.adjustments;
                            for (k, v) in obj {
                                if k == "action" {
                                    continue;
                                }
                                match k.as_str() {
                                    "exposure" => {
                                        if let Some(f) = v.as_f64() {
                                            a.exposure = (f as f32).clamp(-3.0, 3.0);
                                            applied.insert(k.clone(), json!(a.exposure));
                                        }
                                    }
                                    "brightness" => {
                                        if let Some(f) = v.as_f64() {
                                            a.brightness = (f as f32).clamp(0.0, 2.0);
                                            applied.insert(k.clone(), json!(a.brightness));
                                        }
                                    }
                                    "contrast" => {
                                        if let Some(f) = v.as_f64() {
                                            a.contrast = (f as f32).clamp(0.0, 2.0);
                                            applied.insert(k.clone(), json!(a.contrast));
                                        }
                                    }
                                    "saturation" => {
                                        if let Some(f) = v.as_f64() {
                                            a.saturation = (f as f32).clamp(0.0, 2.0);
                                            applied.insert(k.clone(), json!(a.saturation));
                                        }
                                    }
                                    "sharpness" => {
                                        if let Some(f) = v.as_f64() {
                                            a.sharpness = (f as f32).clamp(0.0, 3.0);
                                            applied.insert(k.clone(), json!(a.sharpness));
                                        }
                                    }
                                    "blur" => {
                                        if let Some(f) = v.as_f64() {
                                            a.blur = (f as f32).clamp(0.0, 15.0);
                                            applied.insert(k.clone(), json!(a.blur));
                                        }
                                    }
                                    "shadows" => {
                                        if let Some(f) = v.as_f64() {
                                            a.shadows = (f.round() as i32).clamp(-100, 100);
                                            applied.insert(k.clone(), json!(a.shadows));
                                        }
                                    }
                                    "highlights" => {
                                        if let Some(f) = v.as_f64() {
                                            a.highlights = (f.round() as i32).clamp(-100, 100);
                                            applied.insert(k.clone(), json!(a.highlights));
                                        }
                                    }
                                    "temperature" => {
                                        if let Some(f) = v.as_f64() {
                                            a.temperature = (f.round() as i32).clamp(-100, 100);
                                            a.wb_gains = None;
                                            applied.insert(k.clone(), json!(a.temperature));
                                        }
                                    }
                                    "kelvin" => {
                                        if let Some(f) = v.as_f64() {
                                            let k_val = (f.round() as i32).clamp(3000, 10000);
                                            a.temperature = kelvin_to_temp(k_val);
                                            a.wb_gains = None;
                                            applied.insert(
                                                k.clone(),
                                                json!(temp_to_kelvin(a.temperature)),
                                            );
                                        }
                                    }
                                    "tint" => {
                                        if let Some(f) = v.as_f64() {
                                            a.tint = (f.round() as i32).clamp(-100, 100);
                                            a.wb_gains = None;
                                            applied.insert(k.clone(), json!(a.tint));
                                        }
                                    }
                                    "vignette" => {
                                        if let Some(f) = v.as_f64() {
                                            a.vignette = (f.round() as i32).clamp(-100, 100);
                                            applied.insert(k.clone(), json!(a.vignette));
                                        }
                                    }
                                    "grayscale" => {
                                        if let Some(b) = v.as_bool() {
                                            a.grayscale = b;
                                            applied.insert(k.clone(), json!(a.grayscale));
                                        }
                                    }
                                    other => {
                                        bad = Some(other.to_string());
                                        break;
                                    }
                                }
                            }
                            l.bump_dirty();
                        }
                    }
                    if let Some(bad_k) = bad {
                        (
                            400,
                            json!({"ok": false, "error": format!("unknown adjustment key: {bad_k}")}),
                        )
                    } else {
                        self.doc.invalidate_composite();
                        (200, json!({"ok": true, "applied": applied}))
                    }
                }
            }
            "reset" => {
                if self.doc.active_layer_ref().is_some() {
                    self.doc.push_undo();
                    if let Some(l) = self.doc.active_layer_mut() {
                        l.adjustments = Adjustments::default();
                        l.bump_dirty();
                    }
                    self.doc.invalidate_composite();
                }
                (200, json!({"ok": true}))
            }
            "auto_levels" => {
                if let Some(l) = self.doc.active_layer_ref() {
                    let (br, co, sh, hi) = compute_auto_levels(&l.preview_image);
                    self.doc.push_undo();
                    if let Some(l) = self.doc.active_layer_mut() {
                        l.adjustments.brightness = br;
                        l.adjustments.contrast = co;
                        l.adjustments.shadows = sh;
                        l.adjustments.highlights = hi;
                        l.bump_dirty();
                    }
                    self.doc.invalidate_composite();
                    (200, self.build_state_json())
                } else {
                    (400, json!({"ok": false, "error": "no active layer"}))
                }
            }
            "auto_edit" => {
                if let Some(l) = self.doc.active_layer_ref() {
                    let (adj, msg) = predict_user_style_lang(
                        &self.username,
                        &l.preview_image,
                        self.lang == Lang::En,
                    );
                    self.doc.push_undo();
                    if let Some(l) = self.doc.active_layer_mut() {
                        l.adjustments = adj;
                        l.bump_dirty();
                    }
                    self.doc.invalidate_composite();
                    self.status_msg = msg.clone();
                    let mut st = self.build_state_json();
                    st["style_message"] = json!(msg);
                    (200, st)
                } else {
                    (400, json!({"ok": false, "error": "no active layer"}))
                }
            }
            "learn_style" => {
                if let Some(l) = self.doc.active_layer_ref() {
                    let force = req
                        .payload
                        .get("force")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    if l.adjustments.is_noop() && !force {
                        (400, json!({"ok": false, "error": "adjustment is noop"}))
                    } else {
                        match record_user_style_lang(
                            &self.username,
                            &l.preview_image,
                            self.last_preview_rgba.as_ref(),
                            &l.adjustments,
                            self.lang == Lang::En,
                        ) {
                            Ok((total, feat_n, msg)) => {
                                self.status_msg = msg.clone();
                                (
                                    200,
                                    json!({"ok": true, "total": total, "features": feat_n, "message": msg}),
                                )
                            }
                            Err(e) => (500, json!({"ok": false, "error": e})),
                        }
                    }
                } else {
                    (400, json!({"ok": false, "error": "no active layer"}))
                }
            }
            "style_status" => {
                let (total, feat_n, mode) = profile_summary(&self.username);
                (
                    200,
                    json!({"ok": true, "user": self.username, "total": total, "features": feat_n, "mode": mode}),
                )
            }
            "set_lang" => {
                if let Some(code) = req.payload.get("lang").and_then(|v| v.as_str()) {
                    self.lang = Lang::from_code(code);
                    self.save_prefs_now();
                    self.status_msg = self
                        .lang
                        .t("表示言語: 日本語", "UI Language: English")
                        .into();
                    (200, json!({"ok": true, "lang": self.lang.code()}))
                } else {
                    (400, json!({"ok": false, "error": "missing lang (ja|en)"}))
                }
            }
            "wb" => {
                let auto = req
                    .payload
                    .get("auto")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let pt = if auto {
                    self.doc
                        .active_layer_ref()
                        .and_then(|l| find_auto_wb_point(&l.preview_image))
                } else {
                    match (
                        req.payload.get("x").and_then(|v| v.as_i64()),
                        req.payload.get("y").and_then(|v| v.as_i64()),
                    ) {
                        (Some(x), Some(y)) => Some((x as i32, y as i32)),
                        _ => None,
                    }
                };
                match pt {
                    Some((x, y)) => match self.apply_wb_at(x, y) {
                        Ok(v) => (200, v),
                        Err(e) => (400, json!({"ok": false, "error": e})),
                    },
                    None => (400, json!({"ok": false, "error": "no valid WB point"})),
                }
            }
            "set_raw_mode" => {
                let m = req
                    .payload
                    .get("mode")
                    .and_then(|v| v.as_str())
                    .and_then(RawMode::from_api_str);
                if let Some(rm) = m {
                    self.raw_mode = rm;
                    if let Some(p) = self.doc.source_path.clone() {
                        self.load_image_path(Path::new(&p));
                    }
                    (200, json!({"ok": true, "raw_mode": rm.as_api_str()}))
                } else {
                    (400, json!({"ok": false, "error": "invalid raw mode"}))
                }
            }
            "auto_cutout" => {
                if let Some(l) = self.doc.active_layer_ref() {
                    let mode = req
                        .payload
                        .get("mode")
                        .and_then(|v| v.as_str())
                        .and_then(CutoutMode::from_api_str)
                        .unwrap_or(self.cutout_mode);
                    let (mask, used, ms) = run_cutout(&l.image, mode);
                    self.doc.push_undo();
                    if let Some(l) = self.doc.active_layer_mut() {
                        l.set_mask(Some(mask));
                    }
                    self.doc.invalidate_composite();
                    self.status_msg = format!(
                        "{}: {used} ({ms:.0} ms)",
                        self.lang.t("自動切り出し完了", "Cutout done")
                    );
                    (
                        200,
                        json!({"ok": true, "has_mask": true, "mode_requested": mode.api_str(), "mode_used": used, "elapsed_ms": ms}),
                    )
                } else {
                    (400, json!({"ok": false, "error": "no active layer"}))
                }
            }
            "cutout_models" => {
                self.model_inventory = discover_models();
                let inv = &self.model_inventory;
                (
                    200,
                    json!({
                        "ok": true,
                        "dir": inv.dir.as_ref().map(|p| p.to_string_lossy().into_owned()),
                        "birefnet_hq": inv.has_birefnet(),
                        "isnet_fast": inv.has_isnet(),
                        "focalraw_v4": inv.has_focalraw_v4(),
                        "segformer": inv.has_segformer(),
                        "lama": inv.has_lama(),
                        "sam_click": inv.has_sam_click(),
                        "clipseg": inv.has_clipseg(),
                    }),
                )
            }
            "select_class" => {
                let cls_s = req
                    .payload
                    .get("class")
                    .and_then(|v| v.as_str())
                    .unwrap_or("sky");
                let Some(cls) = SegClass::from_api_str(cls_s) else {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "invalid class"})));
                    return;
                };
                if let Some(l) = self.doc.active_layer_ref() {
                    match run_segformer_class(&l.image, cls) {
                        Ok((mask, pct, ms)) => {
                            self.doc.push_undo();
                            if let Some(l) = self.doc.active_layer_mut() {
                                l.set_mask(Some(mask));
                            }
                            self.doc.invalidate_composite();
                            self.status_msg = format!(
                                "{}: {} ({pct:.1}%, {ms:.0} ms)",
                                self.lang.t("AI選択完了", "AI select done"),
                                cls.label(self.lang == Lang::En)
                            );
                            (
                                200,
                                json!({"ok": true, "class": cls.api_str(), "area_pct": pct, "elapsed_ms": ms}),
                            )
                        }
                        Err(e) => (500, json!({"ok": false, "error": e})),
                    }
                } else {
                    (400, json!({"ok": false, "error": "no active layer"}))
                }
            }
            "select_text" => {
                let prompt = req
                    .payload
                    .get("prompt")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if let Some(l) = self.doc.active_layer_ref() {
                    match run_clipseg_text(&l.image, prompt) {
                        Ok((mask, pct, ms)) => {
                            self.doc.push_undo();
                            if let Some(l) = self.doc.active_layer_mut() {
                                l.set_mask(Some(mask));
                            }
                            self.doc.invalidate_composite();
                            self.status_msg = format!(
                                "{}: \"{prompt}\" ({pct:.1}%, {ms:.0} ms)",
                                self.lang.t("テキスト選択完了", "Text select done")
                            );
                            (
                                200,
                                json!({"ok": true, "prompt": prompt, "area_pct": pct, "elapsed_ms": ms}),
                            )
                        }
                        Err(e) => (400, json!({"ok": false, "error": e})),
                    }
                } else {
                    (400, json!({"ok": false, "error": "no active layer"}))
                }
            }
            "sam_click" => {
                let mut pts: Vec<(f32, f32, i32)> = Vec::new();
                if let Some(arr) = req.payload.get("points").and_then(|v| v.as_array()) {
                    for p in arr {
                        let x = p.get("x").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
                        let y = p.get("y").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
                        let lbl = p.get("label").and_then(|v| v.as_i64()).unwrap_or(1) as i32;
                        pts.push((x.clamp(0.0, 1.0), y.clamp(0.0, 1.0), lbl));
                    }
                }
                if let Some(l) = self.doc.active_layer_ref() {
                    match run_sam_click(&l.image, &pts) {
                        Ok((mask, iou, ms)) => {
                            self.sam_points = pts;
                            self.doc.push_undo();
                            if let Some(l) = self.doc.active_layer_mut() {
                                l.set_mask(Some(mask));
                            }
                            self.doc.invalidate_composite();
                            self.status_msg = format!("MobileSAM: IoU={iou:.3} ({ms:.0} ms)");
                            (
                                200,
                                json!({"ok": true, "iou_pred": iou, "elapsed_ms": ms, "points": self.sam_points.len()}),
                            )
                        }
                        Err(e) => (400, json!({"ok": false, "error": e})),
                    }
                } else {
                    (400, json!({"ok": false, "error": "no active layer"}))
                }
            }
            "sam_reset" => {
                self.sam_points.clear();
                clear_sam_mask_cache();
                (200, json!({"ok": true}))
            }
            "refine_mask" => {
                let shift = req
                    .payload
                    .get("shift")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(self.mask_shift as f64) as f32;
                let softness = req
                    .payload
                    .get("softness")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(self.mask_softness as f64) as f32;
                let radius = req
                    .payload
                    .get("radius")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(4) as usize;
                let eps = req
                    .payload
                    .get("eps")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.5e-3) as f32;
                let clean = req
                    .payload
                    .get("clean_islands")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(self.mask_clean_islands);
                let t0 = Instant::now();
                let msk = self.doc.active_layer_ref().and_then(|l| l.mask.clone());
                if let (Some(l), Some(m)) = (self.doc.active_layer_ref(), msk) {
                    let refined =
                        refine_mask_guided(&l.image, &m, radius, eps, shift, softness, clean);
                    self.doc.push_undo();
                    if let Some(lm) = self.doc.active_layer_mut() {
                        lm.set_mask(Some(refined));
                    }
                    self.doc.invalidate_composite();
                    let ms = t0.elapsed().as_secs_f32() * 1000.0;
                    (
                        200,
                        json!({"ok": true, "elapsed_ms": ms, "shift": shift, "softness": softness, "clean_islands": clean}),
                    )
                } else {
                    (
                        400,
                        json!({"ok": false, "error": "no active layer or mask"}),
                    )
                }
            }
            "decontaminate_edges" => {
                let passes = req
                    .payload
                    .get("passes")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(3) as usize;
                let t0 = Instant::now();
                let msk = self.doc.active_layer_ref().and_then(|l| l.mask.clone());
                if let (Some(l), Some(m)) = (self.doc.active_layer_ref(), msk) {
                    let cleaned = decontaminate_edges(&l.image, &m, passes);
                    self.doc.push_undo();
                    if let Some(lm) = self.doc.active_layer_mut() {
                        lm.image = cleaned;
                        lm.refresh_preview();
                        lm.bump_dirty();
                    }
                    self.doc.invalidate_composite();
                    let ms = t0.elapsed().as_secs_f32() * 1000.0;
                    (200, json!({"ok": true, "elapsed_ms": ms, "passes": passes}))
                } else {
                    (
                        400,
                        json!({"ok": false, "error": "no active layer or mask"}),
                    )
                }
            }
            "inpaint_mask" => {
                let mask_opt = req
                    .payload
                    .get("mask_path")
                    .and_then(|v| v.as_str())
                    .and_then(|mp| {
                        if mp.contains('\0') {
                            return None;
                        }
                        image::open(mp).ok().map(|im| im.to_luma8())
                    })
                    .or_else(|| self.doc.active_layer_ref().and_then(|l| l.mask.clone()));
                if let (Some(l), Some(msk)) = (self.doc.active_layer_ref(), mask_opt) {
                    match run_lama_inpaint(&l.image, &msk) {
                        Ok((cleaned, ms)) => {
                            self.doc.push_undo();
                            if let Some(l) = self.doc.active_layer_mut() {
                                l.image = cleaned;
                                l.set_mask(None);
                                l.refresh_preview();
                                l.bump_dirty();
                            }
                            self.doc.invalidate_composite();
                            self.status_msg = format!(
                                "{} ({ms:.0} ms)",
                                self.lang.t("LaMa 不要物消去完了", "LaMa erase done")
                            );
                            (200, json!({"ok": true, "elapsed_ms": ms}))
                        }
                        Err(e) => (500, json!({"ok": false, "error": e})),
                    }
                } else {
                    (
                        400,
                        json!({"ok": false, "error": "no active layer or mask"}),
                    )
                }
            }
            "export_style" => {
                let Some(p_str) = req.payload.get("path").and_then(|v| v.as_str()) else {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "missing path"})));
                    return;
                };
                if p_str.contains('\0') {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "null byte in path"})));
                    return;
                }
                match export_profile_json(&self.username, Path::new(p_str)) {
                    Ok(n) => (200, json!({"ok": true, "entries": n, "path": p_str})),
                    Err(e) => (400, json!({"ok": false, "error": e})),
                }
            }
            "import_style" => {
                let Some(p_str) = req.payload.get("path").and_then(|v| v.as_str()) else {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "missing path"})));
                    return;
                };
                if p_str.contains('\0') {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "null byte in path"})));
                    return;
                }
                match import_profile_json(Path::new(p_str), &self.username) {
                    Ok(n) => (
                        200,
                        json!({"ok": true, "entries": n, "user": self.username}),
                    ),
                    Err(e) => (400, json!({"ok": false, "error": e})),
                }
            }
            "batch_auto_edit" => {
                let Some(out_dir_s) = req.payload.get("out_dir").and_then(|v| v.as_str()) else {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "missing out_dir"})));
                    return;
                };
                if out_dir_s.contains('\0') {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "null byte in path"})));
                    return;
                }
                let out_dir = PathBuf::from(out_dir_s);
                if let Err(e) = fs::create_dir_all(&out_dir) {
                    let _ = req
                        .reply
                        .send((500, json!({"ok": false, "error": format!("mkdir: {e}")})));
                    return;
                }
                let mut ok_n = 0usize;
                let mut errs: Vec<String> = Vec::new();
                for item in self.items.iter().take(200) {
                    let fname = item
                        .path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("photo");
                    let dest = out_dir.join(format!("{fname}_focalraw.jpg"));
                    match decode_image_with_note(&item.path, self.raw_mode) {
                        Ok(dec) => {
                            let mut tmp_doc = Document::default();
                            tmp_doc.layers.push(Layer::new("bg", dec.image.to_rgba8()));
                            tmp_doc.base_size = tmp_doc.layers[0].image.dimensions();
                            let (adj, _) = predict_user_style_lang(
                                &self.username,
                                &tmp_doc.layers[0].preview_image,
                                self.lang == Lang::En,
                            );
                            tmp_doc.layers[0].adjustments = adj;
                            tmp_doc.layers[0].bump_dirty();
                            tmp_doc.invalidate_composite();
                            if let Err(e) =
                                export_document_with_quality(&mut tmp_doc, &dest, self.jpeg_quality)
                            {
                                errs.push(format!("{fname}: {e}"));
                            } else {
                                ok_n += 1;
                            }
                        }
                        Err(e) => errs.push(format!("{fname}: {e}")),
                    }
                }
                (
                    200,
                    json!({"ok": true, "exported": ok_n, "errors": errs, "out_dir": out_dir_s}),
                )
            }
            "crop" => {
                let (x0, y0, x1, y1) = (
                    req.payload
                        .get("x0")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0) as f32,
                    req.payload
                        .get("y0")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0) as f32,
                    req.payload
                        .get("x1")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0) as f32,
                    req.payload
                        .get("y1")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0) as f32,
                );
                let ok = crop_doc(&mut self.doc, x0, y0, x1, y1);
                (
                    200,
                    json!({"ok": ok, "base_image_size": [self.doc.base_size.0, self.doc.base_size.1]}),
                )
            }
            "rotate" => {
                let deg = req
                    .payload
                    .get("degrees")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(90) as i32;
                rotate_doc(&mut self.doc, deg);
                (
                    200,
                    json!({"ok": true, "base_image_size": [self.doc.base_size.0, self.doc.base_size.1]}),
                )
            }
            "flip" => {
                let h = req
                    .payload
                    .get("horizontal")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                flip_doc(&mut self.doc, h);
                (200, json!({"ok": true}))
            }
            "resize" => {
                let w = req
                    .payload
                    .get("width")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(1024) as u32;
                let h = req
                    .payload
                    .get("height")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(1024) as u32;
                resize_doc(&mut self.doc, w, h);
                self.resize_w = self.doc.base_size.0;
                self.resize_h = self.doc.base_size.1;
                (
                    200,
                    json!({"ok": true, "base_image_size": [self.doc.base_size.0, self.doc.base_size.1]}),
                )
            }
            "add_text" => {
                let text = req
                    .payload
                    .get("text")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if text.is_empty() || self.doc.layers.is_empty() {
                    (400, json!({"ok": false, "error": "empty text or no image"}))
                } else {
                    let fs = req
                        .payload
                        .get("font_size")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(96.0) as f32;
                    let col_arr = req.payload.get("color").and_then(|v| v.as_array());
                    let rgba = if let Some(arr) = col_arr {
                        [
                            arr.first().and_then(|v| v.as_u64()).unwrap_or(255) as u8,
                            arr.get(1).and_then(|v| v.as_u64()).unwrap_or(255) as u8,
                            arr.get(2).and_then(|v| v.as_u64()).unwrap_or(255) as u8,
                            arr.get(3).and_then(|v| v.as_u64()).unwrap_or(255) as u8,
                        ]
                    } else {
                        [255, 255, 255, 255]
                    };
                    self.doc.push_undo();
                    let img = render_text_layer(self.doc.base_size, &text, fs, rgba);
                    self.doc
                        .layers
                        .insert(0, Layer::new(format!("テキスト: {text}"), img));
                    self.doc.active_layer = 0;
                    self.doc.invalidate_composite();
                    (200, json!({"ok": true, "layers": self.doc.layers.len()}))
                }
            }
            "layer_select" => {
                let idx = req
                    .payload
                    .get("index")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                if idx < self.doc.layers.len() {
                    self.doc.active_layer = idx;
                    (200, json!({"ok": true, "active_layer_index": idx}))
                } else {
                    (400, json!({"ok": false, "error": "index out of range"}))
                }
            }
            "layer_duplicate" => {
                duplicate_active_layer(&mut self.doc);
                (200, json!({"ok": true, "layers": self.doc.layers.len()}))
            }
            "layer_delete" => {
                delete_active_layer(&mut self.doc);
                (200, json!({"ok": true, "layers": self.doc.layers.len()}))
            }
            "layer_merge_down" => {
                merge_down_active_layer(&mut self.doc);
                (200, json!({"ok": true, "layers": self.doc.layers.len()}))
            }
            "layer_flatten" => {
                flatten_doc(&mut self.doc);
                (200, json!({"ok": true, "layers": self.doc.layers.len()}))
            }
            "layer_opacity" => {
                let pct = req
                    .payload
                    .get("percent")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(100.0)
                    .clamp(0.0, 100.0) as f32;
                if let Some(l) = self.doc.active_layer_mut() {
                    l.opacity = pct / 100.0;
                    l.bump_dirty();
                }
                self.doc.invalidate_composite();
                (
                    200,
                    json!({"ok": true, "opacity_percent": pct.round() as i32}),
                )
            }
            "layer_blend_mode" => {
                let bm = req
                    .payload
                    .get("mode")
                    .and_then(|v| v.as_str())
                    .and_then(BlendMode::from_name);
                if let Some(mode) = bm {
                    if let Some(l) = self.doc.active_layer_mut() {
                        l.blend_mode = mode;
                        l.bump_dirty();
                    }
                    self.doc.invalidate_composite();
                    (200, json!({"ok": true, "blend_mode": mode.as_api_str()}))
                } else {
                    (400, json!({"ok": false, "error": "invalid blend mode"}))
                }
            }
            "undo" => {
                self.doc.undo();
                (
                    200,
                    json!({"ok": true, "undo_depth": self.doc.undo_stack.len()}),
                )
            }
            "redo" => {
                self.doc.redo();
                (
                    200,
                    json!({"ok": true, "redo_depth": self.doc.redo_stack.len()}),
                )
            }
            "compare" => {
                self.show_original = req
                    .payload
                    .get("enabled")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(!self.show_original);
                (
                    200,
                    json!({"ok": true, "show_original": self.show_original}),
                )
            }
            "clipping" => {
                self.show_clipping = req
                    .payload
                    .get("enabled")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(!self.show_clipping);
                (
                    200,
                    json!({"ok": true, "show_clipping": self.show_clipping}),
                )
            }
            "split" => {
                self.split_mode = req
                    .payload
                    .get("enabled")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(!self.split_mode);
                if let Some(pos) = req.payload.get("pos").and_then(|v| v.as_f64()) {
                    self.split_pos = (pos as f32).clamp(0.05, 0.95);
                }
                if self.split_mode {
                    self.show_original = false;
                    self.orig_tex = None;
                }
                (
                    200,
                    json!({"ok": true, "split_mode": self.split_mode, "split_pos": self.split_pos}),
                )
            }
            "preset" => {
                let id = req
                    .payload
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if let Some(p) = ColorPreset::from_id(id) {
                    self.apply_preset(p);
                    (200, json!({"ok": true, "preset": p.id()}))
                } else {
                    (400, json!({"ok": false, "error": "unknown preset"}))
                }
            }
            "tab" => {
                self.active_tab = match req
                    .payload
                    .get("index")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0)
                {
                    1 => RightTab::ToneCurve,
                    2 => RightTab::Tools,
                    _ => RightTab::Basic,
                };
                (200, json!({"ok": true}))
            }
            "zoom" => {
                if req.payload.get("mode").and_then(|v| v.as_str()) == Some("100") {
                    self.user_zoomed = true;
                    self.zoom = 1.0;
                    self.pan = Vec2::ZERO;
                } else {
                    self.user_zoomed = false;
                    self.pan = Vec2::ZERO;
                }
                (200, json!({"ok": true}))
            }
            "export" => {
                let Some(p_str) = req.payload.get("path").and_then(|v| v.as_str()) else {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "missing path"})));
                    return;
                };
                if p_str.contains('\0') {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "null byte in path"})));
                    return;
                }
                let q = req
                    .payload
                    .get("quality")
                    .and_then(|v| v.as_u64())
                    .map(|v| v.clamp(50, 100) as u8)
                    .unwrap_or(self.jpeg_quality);
                let bd = req
                    .payload
                    .get("bit_depth")
                    .and_then(|v| v.as_u64())
                    .map(|v| if v == 16 { 16u8 } else { 8u8 })
                    .unwrap_or(8u8);
                match miru_core::export::export_document_with_options(
                    &mut self.doc,
                    Path::new(p_str),
                    q,
                    bd,
                ) {
                    Ok((w, h, bytes)) => {
                        let learned = self.doc.active_layer_ref().and_then(|l| {
                            if l.adjustments.is_noop() {
                                None
                            } else {
                                record_user_style_lang(
                                    &self.username,
                                    &l.preview_image,
                                    self.last_preview_rgba.as_ref(),
                                    &l.adjustments,
                                    self.lang == Lang::En,
                                )
                                .ok()
                                .map(|(t, f, _)| json!({"total": t, "features": f}))
                            }
                        });
                        (
                            200,
                            json!({"ok": true, "path": p_str, "size": [w, h], "bytes": bytes, "quality": q, "bit_depth": bd, "style_learned": learned}),
                        )
                    }
                    Err(e) => (400, json!({"ok": false, "error": e.to_string()})),
                }
            }
            "export_xmp" => {
                let Some(p_str) = req.payload.get("path").and_then(|v| v.as_str()) else {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "missing path"})));
                    return;
                };
                if p_str.contains('\0') {
                    (400, json!({"ok": false, "error": "null byte in path"}))
                } else if let Some(l) = self.doc.active_layer_ref() {
                    let src = self.doc.source_path.as_deref().map(Path::new);
                    match miru_core::xmp::export_xmp_sidecar(&l.adjustments, src, Path::new(p_str))
                    {
                        Ok(bytes) => (200, json!({"ok": true, "path": p_str, "bytes": bytes})),
                        Err(e) => (400, json!({"ok": false, "error": e.to_string()})),
                    }
                } else {
                    (400, json!({"ok": false, "error": "no active layer"}))
                }
            }
            "import_xmp" => {
                let Some(p_str) = req.payload.get("path").and_then(|v| v.as_str()) else {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "missing path"})));
                    return;
                };
                if p_str.contains('\0') {
                    (400, json!({"ok": false, "error": "null byte in path"}))
                } else if self.doc.layers.is_empty() {
                    (400, json!({"ok": false, "error": "no active layer"}))
                } else {
                    match miru_core::xmp::import_xmp_sidecar(Path::new(p_str)) {
                        Ok(adj) => {
                            self.doc.push_undo();
                            if let Some(l) = self.doc.active_layer_mut() {
                                l.adjustments = adj;
                                l.bump_dirty();
                            }
                            self.doc.invalidate_composite();
                            (200, self.build_state_json())
                        }
                        Err(e) => (400, json!({"ok": false, "error": e.to_string()})),
                    }
                }
            }
            "save_project" => {
                let Some(p_str) = req.payload.get("path").and_then(|v| v.as_str()) else {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "missing path"})));
                    return;
                };
                if p_str.contains('\0') {
                    (400, json!({"ok": false, "error": "null byte in path"}))
                } else {
                    match miru_core::project::save_project(&self.doc, Path::new(p_str)) {
                        Ok(bytes) => (
                            200,
                            json!({"ok": true, "path": p_str, "bytes": bytes, "layers": self.doc.layers.len()}),
                        ),
                        Err(e) => (400, json!({"ok": false, "error": e.to_string()})),
                    }
                }
            }
            "load_project" => {
                let Some(p_str) = req.payload.get("path").and_then(|v| v.as_str()) else {
                    let _ = req
                        .reply
                        .send((400, json!({"ok": false, "error": "missing path"})));
                    return;
                };
                if p_str.contains('\0') {
                    (400, json!({"ok": false, "error": "null byte in path"}))
                } else {
                    match miru_core::project::load_project(Path::new(p_str)) {
                        Ok(doc) => {
                            self.doc = doc;
                            self.resize_w = self.doc.base_size.0;
                            self.resize_h = self.doc.base_size.1;
                            self.canvas_tex_rev = 0;
                            self.orig_tex = None;
                            (200, self.build_state_json())
                        }
                        Err(e) => (400, json!({"ok": false, "error": e.to_string()})),
                    }
                }
            }
            "model_status" => {
                let dirs = miru_core::neural_cutout::candidate_model_dirs();
                let list = miru_core::model_manager::list_model_status(&dirs);
                (
                    200,
                    json!({"ok": true, "models_dir": miru_core::model_manager::default_models_dir().to_string_lossy(), "models": list}),
                )
            }
            "style_eval_summary" => {
                let sum = miru_core::style_eval::summarize_deltas(&self.username);
                (200, json!({"ok": true, "summary": sum}))
            }
            "quit" => {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                (200, json!({"ok": true, "closing": true}))
            }
            other => (
                400,
                json!({"ok": false, "error": format!("unsupported action: {other}")}),
            ),
        };
        let _ = req.reply.send((st, body));
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if self.keymap_open && self.keymap_capturing.is_some() {
            return;
        }
        if ctx.wants_keyboard_input() {
            return;
        }
        // Global Cull Mode toggle
        let toggle_cull = ctx.input(|i| self.keymap.matches(KeyAction::ToggleCull, i));
        if toggle_cull {
            self.enter_or_exit_cull_mode(ctx);
            return;
        }
        if self.cull_mode {
            let mut action_status: Option<CullStatus> = None;
            let mut nav_delta: isize = 0;
            let mut toggle_auto = false;
            let mut open_edit = false;
            let mut exit_cull = false;
            let mut toggle_compare = false;
            let mut folder_slot: Option<usize> = None;
            let km = &self.keymap;
            ctx.input(|i| {
                if km.matches(KeyAction::CullExit, i) {
                    exit_cull = true;
                } else if km.matches(KeyAction::CullFocusToggle, i) {
                    self.focus_mode = !self.focus_mode;
                } else if km.matches(KeyAction::CullOpenEditor, i) {
                    open_edit = true;
                } else if km.matches(KeyAction::CullPick, i) {
                    action_status = Some(CullStatus::Pick);
                } else if km.matches(KeyAction::CullReject, i) {
                    action_status = Some(CullStatus::Reject);
                } else if km.matches(KeyAction::CullUnrated, i) {
                    action_status = Some(CullStatus::Unrated);
                } else if km.matches(KeyAction::CullNext, i) {
                    nav_delta = 1;
                } else if km.matches(KeyAction::CullPrev, i) {
                    nav_delta = -1;
                } else if km.matches(KeyAction::CullAutoAdvance, i) {
                    toggle_auto = true;
                } else if km.matches(KeyAction::CullZoomToggle, i) {
                    if self.cull_compare_mode {
                        self.cull_compare_sync_zoom = if self.cull_compare_sync_zoom > 1.05 {
                            1.0
                        } else {
                            2.5
                        };
                        if self.cull_compare_sync_zoom <= 1.05 {
                            self.cull_compare_pan = Vec2::ZERO;
                        }
                    } else {
                        self.cull_zoom_100 = !self.cull_zoom_100;
                    }
                } else if km.matches(KeyAction::CullGridToggle, i) {
                    self.cull_compare_mode = false;
                    self.cull_grid_mode = !self.cull_grid_mode;
                } else if km.matches(KeyAction::CullCompareToggle, i) {
                    toggle_compare = true;
                } else if !i.modifiers.any() {
                    for (slot, k) in [
                        Key::Num1,
                        Key::Num2,
                        Key::Num3,
                        Key::Num4,
                        Key::Num5,
                        Key::Num6,
                        Key::Num7,
                        Key::Num8,
                        Key::Num9,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        if i.key_pressed(k) {
                            folder_slot = Some(slot);
                            break;
                        }
                    }
                }
            });
            if exit_cull {
                if self.cull_compare_mode {
                    self.cull_compare_mode = false;
                } else if self.active_folder_id.is_some()
                    || matches!(self.cull_filter, CullFilter::Folder(_))
                {
                    self.close_virtual_folder(ctx);
                } else {
                    self.cull_mode = false;
                }
            } else if toggle_compare {
                if self.cull_compare_mode {
                    self.cull_compare_mode = false;
                } else {
                    let vis = self.visible_cull_paths();
                    self.open_cull_compare(&vis, None);
                }
            } else if open_edit {
                self.enter_edit_mode(self.cull_active_path.clone());
            } else if toggle_auto {
                self.cull_catalog.auto_advance = !self.cull_catalog.auto_advance;
                self.mark_cull_dirty();
                self.status_msg = format!(
                    "{}: {}",
                    self.lang.t("自動送り", "Auto-advance"),
                    if self.cull_catalog.auto_advance {
                        "ON"
                    } else {
                        "OFF"
                    }
                );
            } else if let Some(st) = action_status {
                if self.cull_grid_mode && self.cull_selected.len() > 1 {
                    let targets: Vec<PathBuf> = self.cull_selected.iter().cloned().collect();
                    let mut n = 0usize;
                    for tp in &targets {
                        if self.set_active_status(tp, st) {
                            n += 1;
                        }
                    }
                    if n > 0 {
                        self.mark_cull_dirty();
                    }
                    self.status_msg = format!(
                        "{}: {} ({}枚)",
                        self.lang.t("一括選別", "Bulk rated"),
                        st.label(self.lang == Lang::En),
                        targets.len()
                    );
                } else {
                    self.apply_cull_status(st, ctx);
                }
            } else if nav_delta != 0 {
                self.nav_cull(nav_delta, ctx);
            } else if let Some(slot) = folder_slot {
                self.toggle_cull_folder_slot(slot, ctx);
            }
            return;
        }
        let mut do_open = false;
        let mut do_export = false;
        let km = &self.keymap;
        ctx.input(|i| {
            if km.matches(KeyAction::EditUndo, i) {
                self.doc.undo();
            }
            if km.matches(KeyAction::EditRedo, i) {
                self.doc.redo();
            }
            if km.matches(KeyAction::EditOpen, i) {
                do_open = true;
            }
            if km.matches(KeyAction::EditExport, i) {
                do_export = true;
            }
            if km.matches(KeyAction::EditFocusToggle, i) {
                self.focus_mode = !self.focus_mode;
            }
            if km.matches(KeyAction::EditSplitToggle, i) {
                self.split_mode = !self.split_mode;
                if self.split_mode {
                    self.show_original = false;
                    self.orig_tex = None;
                }
            }
            if km.matches(KeyAction::EditClippingToggle, i) {
                self.show_clipping = !self.show_clipping;
            }
            if km.matches(KeyAction::EditCopyAdj, i) {
                if let Some(l) = self.doc.active_layer_ref() {
                    self.clipboard_adj = Some(l.adjustments.clone());
                    self.status_msg = format!(
                        "調整設定をコピーしました ({} で貼付)",
                        km.primary_label(KeyAction::EditPasteAdj)
                    );
                }
            }
            if km.matches(KeyAction::EditPasteAdj, i) {
                if let Some(cp) = self.clipboard_adj.clone() {
                    self.doc.push_undo();
                    if let Some(l) = self.doc.active_layer_mut() {
                        l.adjustments = cp;
                        l.bump_dirty();
                    }
                    self.doc.invalidate_composite();
                    self.status_msg = "調整設定を貼り付けました".into();
                }
            }
            if km.matches(KeyAction::EditCompareOriginal, i) {
                self.show_original = !self.show_original;
            }
            if km.matches(KeyAction::EditResetAdj, i) && !self.doc.layers.is_empty() {
                self.doc.push_undo();
                if let Some(l) = self.doc.active_layer_mut() {
                    l.adjustments = Adjustments::default();
                    l.bump_dirty();
                }
                self.active_preset = ColorPreset::Original;
                self.doc.invalidate_composite();
                self.status_msg = format!(
                    "調整をリセットしました ({} で復元)",
                    km.primary_label(KeyAction::EditUndo)
                );
            }
            if km.matches(KeyAction::EditBrushSmaller, i) {
                self.brush_size = (self.brush_size - 4.0).max(2.0);
            }
            if km.matches(KeyAction::EditBrushLarger, i) {
                self.brush_size = (self.brush_size + 4.0).min(160.0);
            }
            if km.matches(KeyAction::EditZoomFit, i) {
                self.user_zoomed = false;
                self.pan = Vec2::ZERO;
            }
            if km.matches(KeyAction::EditZoom100, i) {
                self.user_zoomed = true;
                self.zoom = 1.0;
                self.pan = Vec2::ZERO;
            }
        });
        if do_open {
            if let Some(file) = rfd::FileDialog::new()
                .add_filter("Images", miru_core::raw::IMAGE_EXTENSIONS)
                .add_filter("FocalRAW Project", &["focalraw"])
                .pick_file()
            {
                self.add_paths(vec![file.clone()], ctx);
                self.load_image_path(&file);
            }
        }
        if do_export && !self.doc.layers.is_empty() {
            let def_name = self.default_export_name();
            if let Some(out) = rfd::FileDialog::new()
                .set_file_name(&def_name)
                .add_filter(
                    "Images / XMP / Project",
                    &[
                        "jpg", "jpeg", "png", "tif", "tiff", "webp", "xmp", "focalraw", "json",
                    ],
                )
                .save_file()
            {
                match export_document_with_quality(&mut self.doc, &out, self.jpeg_quality) {
                    Ok((w, h, b)) => {
                        let note = self
                            .doc
                            .active_layer_ref()
                            .filter(|l| !l.adjustments.is_noop())
                            .and_then(|l| {
                                record_user_style_lang(
                                    &self.username,
                                    &l.preview_image,
                                    self.last_preview_rgba.as_ref(),
                                    &l.adjustments,
                                    self.lang == Lang::En,
                                )
                                .ok()
                                .map(|(_, _, m)| format!(" / {m}"))
                            })
                            .unwrap_or_default();
                        self.status_msg = format!(
                            "書き出し完了: {} ({w}×{h}, {} KB, Q={}){note}",
                            out.display(),
                            b / 1024,
                            self.jpeg_quality
                        );
                    }
                    Err(e) => self.status_msg = format!("書き出しエラー: {e}"),
                }
            }
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if dropped.is_empty() {
            return;
        }
        let mut files = Vec::new();
        for p in dropped {
            if p.is_dir() {
                files.extend(collect_images_in_dir(&p));
            } else if p.is_file() && is_supported_image(&p) {
                files.push(p);
            }
        }
        if !files.is_empty() {
            self.add_paths(files.clone(), ctx);
            self.load_image_path(&files[0]);
        }
    }
}

impl eframe::App for MiruPhotoApp {
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.flush_cull_catalog(true);
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Drain progressive folder timestamp scanner & fast preview prefetch cache
        self.drain_dir_scan(ctx);
        self.cull_cache.drain_ready(ctx);
        self.flush_cull_catalog(false);

        // Drain background thumbnails (+ instant <1ms culling features & dHash64)
        while let Ok((p, rgba)) = self.thumb_rx.try_recv() {
            let feats = extract_features_rgba(&rgba);
            let dh = dhash64_rgba(&rgba);
            let (w, h) = rgba.dimensions();
            let ci = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
            let tex =
                ctx.load_texture(format!("thumb_{}", p.display()), ci, TextureOptions::LINEAR);
            if let Some(it) = self.items.iter_mut().find(|x| x.path == p) {
                it.texture = Some(tex);
                it.cull_features = Some(feats);
                it.dhash = Some(dh);
            }
        }

        // Drain opt-in update check result (never blocks UI)
        if let Some(rx) = &self.update_rx {
            match rx.try_recv() {
                Ok(outcome) => {
                    self.update_checking = false;
                    self.update_rx = None;
                    let en = self.lang == Lang::En;
                    match outcome {
                        UpdateCheckOutcome::UpToDate { current } => {
                            self.update_available = None;
                            self.status_msg = if en {
                                format!("FocalRAW v{current} is up to date.")
                            } else {
                                format!("FocalRAW v{current} は最新です。")
                            };
                        }
                        UpdateCheckOutcome::NoStableRelease { current } => {
                            self.update_available = None;
                            self.status_msg = if en {
                                format!("No stable release newer than v{current} yet.")
                            } else {
                                format!("v{current} より新しい安定版リリースはまだありません。")
                            };
                        }
                        UpdateCheckOutcome::Available { latest, url } => {
                            self.status_msg = if en {
                                format!("Update available: {latest} (click badge to open Releases)")
                            } else {
                                format!(
                                    "新しいバージョン {latest} があります（右上のボタンから開く）"
                                )
                            };
                            self.update_available = Some((latest, url));
                        }
                        UpdateCheckOutcome::RateLimited => {
                            self.status_msg = if en {
                                "Update check rate-limited by GitHub API. Try later.".into()
                            } else {
                                "GitHub API の回数制限中です。時間を置いて再試行してください。"
                                    .into()
                            };
                        }
                        UpdateCheckOutcome::Error(e) => {
                            self.status_msg = if en {
                                format!("Update check failed: {e}")
                            } else {
                                format!("更新確認に失敗しました: {e}")
                            };
                        }
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.update_checking = false;
                    self.update_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }

        self.handle_dropped_files(ctx);
        self.poll_bridge(ctx);
        self.handle_shortcuts(ctx);
        if !self.cull_mode {
            self.ensure_canvas_texture(ctx);
        }

        // Primary workflow top bar (mode-aware, low visual clutter)
        egui::TopBottomPanel::top("top_bar")
            .frame(
                egui::Frame::NONE
                    .fill(BG_PANEL)
                    .inner_margin(egui::Margin::symmetric(12, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("FOCALRAW").strong().color(ACCENT).size(15.0));
                    ui.separator();
                    if ui
                        .button(self.lang.t("フォルダを開く", "Open Folder"))
                        .clicked()
                    {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            self.start_progressive_folder(dir, ctx);
                        }
                    }
                    ui.menu_button(self.lang.t("ファイル ▼", "File ▼"), |ui| {
                        if ui
                            .button(self.lang.t("ファイルを開く...", "Open File..."))
                            .clicked()
                        {
                            ui.close_menu();
                            if let Some(file) = rfd::FileDialog::new()
                                .add_filter("Images", miru_core::raw::IMAGE_EXTENSIONS)
                                .add_filter("FocalRAW Project", &["focalraw"])
                                .pick_file()
                            {
                                self.add_paths(vec![file.clone()], ctx);
                                self.load_image_path(&file);
                            }
                        }
                        if ui
                            .add_enabled(
                                !self.doc.layers.is_empty(),
                                egui::Button::new(self.lang.t("書き出し...", "Export...")),
                            )
                            .clicked()
                        {
                            ui.close_menu();
                            let def_name = self.default_export_name();
                            if let Some(out) = rfd::FileDialog::new()
                                .set_file_name(&def_name)
                                .add_filter(
                                    "Images / XMP / Project",
                                    &[
                                        "jpg", "jpeg", "png", "tif", "tiff", "webp", "xmp",
                                        "focalraw", "json",
                                    ],
                                )
                                .save_file()
                            {
                                match export_document_with_quality(
                                    &mut self.doc,
                                    &out,
                                    self.jpeg_quality,
                                ) {
                                    Ok((w, h, b)) => {
                                        let note = self
                                            .doc
                                            .active_layer_ref()
                                            .filter(|l| !l.adjustments.is_noop())
                                            .and_then(|l| {
                                                record_user_style_lang(
                                                    &self.username,
                                                    &l.preview_image,
                                                    self.last_preview_rgba.as_ref(),
                                                    &l.adjustments,
                                                    self.lang == Lang::En,
                                                )
                                                .ok()
                                                .map(|(_, _, m)| format!(" / {m}"))
                                            })
                                            .unwrap_or_default();
                                        self.status_msg = format!(
                                            "書き出し完了: {} ({w}×{h}, {} KB, Q={}){note}",
                                            out.display(),
                                            b / 1024,
                                            self.jpeg_quality
                                        );
                                    }
                                    Err(e) => self.status_msg = format!("書き出しエラー: {e}"),
                                }
                            }
                        }
                        if ui
                            .add_enabled(
                                !self.items.is_empty() && !self.doc.layers.is_empty(),
                                egui::Button::new(self.lang.t("一括書き出し...", "Batch Export...")),
                            )
                            .clicked()
                        {
                            ui.close_menu();
                            if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                let adj = self
                                    .doc
                                    .active_layer_ref()
                                    .map(|l| l.adjustments.clone())
                                    .unwrap_or_default();
                                let mut ok_n = 0usize;
                                for it in &self.items {
                                    if let Ok(dec) = decode_image_with_note(&it.path, self.raw_mode)
                                    {
                                        let mut td = Document::from_dynamic(dec.image, None);
                                        td.layers[0].adjustments = adj.clone();
                                        td.layers[0].bump_dirty();
                                        td.invalidate_composite();
                                        let stem = it
                                            .path
                                            .file_stem()
                                            .and_then(|s| s.to_str())
                                            .unwrap_or("out");
                                        let outp = dir.join(format!("{stem}_edited.jpg"));
                                        if export_document_with_quality(
                                            &mut td,
                                            &outp,
                                            self.jpeg_quality,
                                        )
                                        .is_ok()
                                        {
                                            ok_n += 1;
                                        }
                                    }
                                }
                                self.status_msg = format!(
                                    "一括書き出し完了: {ok_n}/{} 件 → {}",
                                    self.items.len(),
                                    dir.display()
                                );
                            }
                        }
                    });

                    ui.add_space(12.0);
                    ui.separator();
                    ui.add_space(4.0);

                    // Clear workflow mode switcher: [ ① 選別 ] [ ② 現像 ] [ ③ 書き出し ]
                    let cull_key = self.keymap.primary_label(KeyAction::ToggleCull);
                    let cull_btn = egui::Button::new(
                        RichText::new(format!("{} [{cull_key}]", self.lang.t("① 選別", "1. Cull")))
                            .color(if self.cull_mode { BG_BASE } else { TEXT })
                            .strong(),
                    )
                    .fill(if self.cull_mode { ACCENT } else { BG_WIDGET })
                    .min_size(Vec2::new(98.0, 28.0));
                    if ui
                        .add(cull_btn)
                        .on_hover_text(self.lang.t(
                            "写真を選び分ける画面（選択/非選択/非採用・グリッド・連写比較・仮想フォルダ）",
                            "Photo culling mode (Selected/Unselected/Rejected, Grid, Burst compare, Virtual folders)",
                        ))
                        .clicked()
                        && !self.cull_mode
                    {
                        self.enter_or_exit_cull_mode(ctx);
                    }

                    let edit_btn = egui::Button::new(
                        RichText::new(self.lang.t("② 現像", "2. Edit"))
                            .color(if !self.cull_mode { BG_BASE } else { TEXT })
                            .strong(),
                    )
                    .fill(if !self.cull_mode { ACCENT } else { BG_WIDGET })
                    .min_size(Vec2::new(92.0, 28.0));
                    if ui
                        .add(edit_btn)
                        .on_hover_text(self.lang.t(
                            "選択中の写真を現像・編集する画面",
                            "Develop and edit the active photo",
                        ))
                        .clicked()
                        && self.cull_mode
                    {
                        self.enter_edit_mode(self.cull_active_path.clone());
                    }

                    ui.add_space(4.0);
                    if ui
                        .add_enabled(
                            !self.doc.layers.is_empty(),
                            egui::Button::new(
                                RichText::new(self.lang.t("③ 書き出し", "3. Export")).color(
                                    if !self.doc.layers.is_empty() {
                                        TEXT
                                    } else {
                                        TEXT_MUTED
                                    },
                                ),
                            )
                            .min_size(Vec2::new(92.0, 28.0)),
                        )
                        .clicked()
                    {
                        let def_name = self.default_export_name();
                        if let Some(out) = rfd::FileDialog::new()
                            .set_file_name(&def_name)
                            .add_filter(
                                "Images / XMP / Project",
                                &[
                                    "jpg", "jpeg", "png", "tif", "tiff", "webp", "xmp", "focalraw",
                                    "json",
                                ],
                            )
                            .save_file()
                        {
                            match export_document_with_quality(
                                &mut self.doc,
                                &out,
                                self.jpeg_quality,
                            ) {
                                Ok((w, h, b)) => {
                                    let note = self
                                        .doc
                                        .active_layer_ref()
                                        .filter(|l| !l.adjustments.is_noop())
                                        .and_then(|l| {
                                            record_user_style_lang(
                                                &self.username,
                                                &l.preview_image,
                                                self.last_preview_rgba.as_ref(),
                                                &l.adjustments,
                                                self.lang == Lang::En,
                                            )
                                            .ok()
                                            .map(|(_, _, m)| format!(" / {m}"))
                                        })
                                        .unwrap_or_default();
                                    self.status_msg = format!(
                                        "書き出し完了: {} ({w}×{h}, {} KB, Q={}){note}",
                                        out.display(),
                                        b / 1024,
                                        self.jpeg_quality
                                    );
                                }
                                Err(e) => self.status_msg = format!("書き出しエラー: {e}"),
                            }
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.menu_button(self.lang.t("設定 ▼", "Settings ▼"), |ui| {
                            ui.label(
                                RichText::new(format!(
                                    "{}: {}",
                                    self.lang.t("ユーザー", "Profile"),
                                    self.username
                                ))
                                .color(ACCENT)
                                .strong(),
                            );
                            ui.separator();
                            if ui
                                .button(self.lang.t("キー設定...", "Keyboard Shortcuts..."))
                                .clicked()
                            {
                                ui.close_menu();
                                self.keymap_open = true;
                                self.keymap_capturing = None;
                                self.keymap_pending_conflict = None;
                            }
                            let lang_btn_lbl = if self.lang == Lang::Ja {
                                "言語: 日本語 → English"
                            } else {
                                "Language: English → 日本語"
                            };
                            if ui.button(lang_btn_lbl).clicked() {
                                self.lang = if self.lang == Lang::Ja {
                                    Lang::En
                                } else {
                                    Lang::Ja
                                };
                                self.save_prefs_now();
                                ui.close_menu();
                            }
                            let upd_lbl = if self.update_checking {
                                self.lang.t("更新確認中...", "Checking...")
                            } else {
                                self.lang.t("更新を確認", "Check Updates")
                            };
                            if ui
                                .add_enabled(!self.update_checking, egui::Button::new(upd_lbl))
                                .clicked()
                            {
                                let (tx, rx) = mpsc::channel();
                                self.update_rx = Some(rx);
                                self.update_checking = true;
                                let repaint_ctx = ctx.clone();
                                thread::spawn(move || {
                                    let res = check_latest_release(env!("CARGO_PKG_VERSION"));
                                    let _ = tx.send(res);
                                    repaint_ctx.request_repaint();
                                });
                                ui.close_menu();
                            }
                            ui.separator();
                            ui.label(
                                RichText::new(format!(
                                    "{}: {:.1} ms",
                                    self.lang.t("直近描画", "Last render"),
                                    self.last_render_ms
                                ))
                                .color(TEXT_MUTED)
                                .small(),
                            );
                        });
                        if let Some((ref ver, ref url)) = self.update_available.clone() {
                            let lbl = if self.lang == Lang::En {
                                format!("Get {ver}")
                            } else {
                                format!("{ver} 更新あり")
                            };
                            if ui
                                .add(
                                    egui::Button::new(RichText::new(lbl).color(BG_BASE).small())
                                        .fill(ACCENT),
                                )
                                .on_hover_text(self.lang.t(
                                    "公式 GitHub Releases ページを開きます（自動DL・実行はしません）",
                                    "Open official GitHub Releases page (no auto-download/exec)",
                                ))
                                .clicked()
                            {
                                let target = if is_safe_release_url(url) {
                                    url.as_str()
                                } else {
                                    RELEASES_PAGE_URL
                                };
                                ctx.open_url(egui::OpenUrl::new_tab(target));
                            }
                        }
                        if self.cull_mode {
                            ui.label(
                                RichText::new(format!(
                                    "{} {:.1} ms",
                                    self.lang.t("描画", "Render"),
                                    self.last_render_ms
                                ))
                                .color(TEXT_MUTED)
                                .small(),
                            );
                        }
                    });
                });
            });

        // Secondary Edit-only toolbar (hidden in Cull Mode so the screen stays calm!)
        if !self.cull_mode && !self.focus_mode && !self.doc.layers.is_empty() {
            egui::TopBottomPanel::top("edit_toolbar")
                .frame(
                    egui::Frame::NONE
                        .fill(BG_BASE)
                        .inner_margin(egui::Margin::symmetric(12, 5)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        if ui.button(self.lang.t("元に戻す", "Undo")).clicked() {
                            self.doc.undo();
                        }
                        if ui.button(self.lang.t("やり直し", "Redo")).clicked() {
                            self.doc.redo();
                        }
                        ui.separator();
                        let cmp_btn = egui::Button::new(
                            RichText::new(self.lang.t("比較 (Before)", "Before/After"))
                                .color(if self.show_original { BG_BASE } else { TEXT }),
                        )
                        .fill(if self.show_original {
                            ACCENT
                        } else {
                            BG_WIDGET
                        });
                        if ui.add(cmp_btn).clicked() {
                            self.show_original = !self.show_original;
                            if self.show_original {
                                self.split_mode = false;
                            }
                        }
                        let spl_btn = egui::Button::new(
                            RichText::new(self.lang.t("分割比較", "Split Wipe"))
                                .color(if self.split_mode { BG_BASE } else { TEXT }),
                        )
                        .fill(if self.split_mode {
                            ACCENT
                        } else {
                            BG_WIDGET
                        });
                        if ui.add(spl_btn).clicked() {
                            self.split_mode = !self.split_mode;
                            if self.split_mode {
                                self.show_original = false;
                                self.orig_tex = None;
                            }
                        }
                        let clip_btn = egui::Button::new(
                            RichText::new(self.lang.t("白黒警告", "Clip"))
                                .color(if self.show_clipping { BG_BASE } else { TEXT }),
                        )
                        .fill(if self.show_clipping {
                            ACCENT
                        } else {
                            BG_WIDGET
                        });
                        if ui
                            .add(clip_btn)
                            .on_hover_text(self.lang.t(
                                "白飛び(赤)/黒潰れ(青)を警告表示 [J]",
                                "Highlight (red) / Shadow (blue) clipping zebra [J]",
                            ))
                            .clicked()
                        {
                            self.show_clipping = !self.show_clipping;
                        }
                        ui.separator();
                        if ui.button(self.lang.t("全体表示", "Fit")).clicked() {
                            self.user_zoomed = false;
                            self.pan = Vec2::ZERO;
                        }
                        if ui.button("100%").clicked() {
                            self.user_zoomed = true;
                            self.zoom = 1.0;
                            self.pan = Vec2::ZERO;
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!(
                                    "{} {:.1} ms",
                                    self.lang.t("描画", "Render"),
                                    self.last_render_ms
                                ))
                                .color(if self.last_render_ms < 30.0 {
                                    ACCENT
                                } else {
                                    TEXT_MUTED
                                })
                                .small(),
                            );
                        });
                    });
                });
        }

        // Bottom status bar
        egui::TopBottomPanel::bottom("status_bar")
            .frame(
                egui::Frame::NONE
                    .fill(BG_PANEL)
                    .inner_margin(egui::Margin::symmetric(10, 4)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&self.status_msg).color(TEXT_MUTED).small());
                });
            });

        // Left thumbnail browser (clean hierarchy, readable width & collapsible controls)
        if !self.focus_mode {
            egui::SidePanel::left("left_browser")
                .default_width(308.0)
                .min_width(260.0)
                .frame(
                    egui::Frame::NONE
                        .fill(BG_PANEL)
                        .inner_margin(egui::Margin::same(10)),
                )
                .show(ctx, |ui| {
                    let en = self.lang == Lang::En;
                    // Progressive scan indicator
                    if let Some(ref scan) = self.dir_scan {
                        ui.label(
                            RichText::new(format!(
                                "{} {}/{} ({})",
                                self.lang.t("順次読込中", "Scanning"),
                                scan.done,
                                scan.total,
                                self.lang.t("読めた順から選別可", "cull now")
                            ))
                            .color(ACCENT)
                            .small(),
                        );
                    }

                    // Status filter chips in Cull mode; Edit mode shows only Selected photos
                    let counts = self.active_counts();
                    if self.cull_mode {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().button_padding = Vec2::new(6.0, 3.0);
                            ui.spacing_mut().item_spacing.x = 5.0;
                            for (flt, lbl, cnt) in [
                                (CullFilter::All, self.lang.t("すべて", "All"), counts.total),
                                (CullFilter::Pick, self.lang.t("選択", "Sel"), counts.pick),
                                (
                                    CullFilter::Unrated,
                                    self.lang.t("非選択", "None"),
                                    counts.unrated,
                                ),
                                (
                                    CullFilter::Reject,
                                    self.lang.t("非採用", "Rej"),
                                    counts.reject,
                                ),
                            ] {
                                let active = self.cull_filter == flt;
                                let btn = egui::Button::new(
                                    RichText::new(format!("{lbl} {cnt}"))
                                        .color(if active { BG_BASE } else { TEXT })
                                        .small(),
                                )
                                .fill(if active {
                                    ACCENT
                                } else {
                                    BG_WIDGET
                                });
                                if ui.add(btn).clicked() {
                                    self.cull_filter = flt;
                                    let vis = self.visible_cull_paths();
                                    if let Some(first) = vis.first().cloned() {
                                        self.switch_cull_to(first, ctx);
                                    } else {
                                        self.cull_active_path = None;
                                    }
                                }
                            }
                        });
                    } else {
                        let scope_lbl = self
                            .active_folder_id
                            .as_deref()
                            .and_then(|fid| self.cull_catalog.folder(fid))
                            .map(|f| f.name.as_str())
                            .unwrap_or("");
                        ui.horizontal(|ui| {
                            let badge = if scope_lbl.is_empty() {
                                format!("{} {}", self.lang.t("選択", "Selected"), counts.pick)
                            } else {
                                format!(
                                    "[{scope_lbl}] {} {}",
                                    self.lang.t("選択", "Selected"),
                                    counts.pick
                                )
                            };
                            ui.label(RichText::new(badge).color(ACCENT).strong().small());
                        });
                    }

                    // Collapsible Sort / Date Filter / List Controls
                    ui.add_space(2.0);
                    egui::CollapsingHeader::new(
                        RichText::new(self.lang.t("並び替え・絞り込み", "Sort & Filter"))
                            .color(TEXT_MUTED),
                    )
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            let mut new_order = None;
                            for ord in SortOrder::ALL {
                                let active = self.cull_catalog.sort_order == ord;
                                let btn = egui::Button::new(
                                    RichText::new(ord.label(en))
                                        .color(if active { BG_BASE } else { TEXT })
                                        .small(),
                                )
                                .fill(if active {
                                    ACCENT
                                } else {
                                    BG_WIDGET
                                });
                                if ui.add(btn).clicked() {
                                    new_order = Some(ord);
                                }
                            }
                            if let Some(ord) = new_order {
                                if ord != self.cull_catalog.sort_order {
                                    self.cull_catalog.sort_order = ord;
                                    self.mark_cull_dirty();
                                    self.recompute_start_ts();
                                    self.resort_items();
                                    let vis = self.visible_cull_paths();
                                    if let Some(cur) = self.cull_active_path.clone() {
                                        self.cull_cache.set_window(&vis, &cur);
                                    }
                                }
                            }
                        });
                        ui.horizontal(|ui| {
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut self.cull_start_input)
                                    .desired_width(116.0)
                                    .hint_text("YYYY-MM-DD"),
                            );
                            let enter_hit =
                                resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                            if enter_hit || ui.small_button(self.lang.t("開始", "From")).clicked()
                            {
                                self.recompute_start_ts();
                                let vis = self.visible_cull_paths();
                                if let Some(first) = vis.first().cloned() {
                                    self.switch_cull_to(first, ctx);
                                }
                            }
                            if !self.cull_start_input.is_empty()
                                && ui
                                    .small_button("×")
                                    .on_hover_text(self.lang.t("解除", "Clear"))
                                    .clicked()
                            {
                                self.cull_start_input.clear();
                                self.cull_start_ts = None;
                            }
                            if let Some(cur_p) = self.cull_active_path.clone() {
                                if let Some(it) = self.items.iter().find(|x| x.path == cur_p) {
                                    if ui
                                        .small_button(self.lang.t("この日時から", "From here"))
                                        .on_hover_text(self.lang.t(
                                            "現在の写真の日時から開始 (UTC)",
                                            "Start from active photo's timestamp (UTC)",
                                        ))
                                        .clicked()
                                    {
                                        self.cull_start_input = format_timestamp(it.capture_ts);
                                        self.recompute_start_ts();
                                    }
                                }
                            }
                        });
                        if !self.cull_start_input.trim().is_empty() && self.cull_start_ts.is_none()
                        {
                            ui.label(
                                RichText::new(self.lang.t(
                                    "形式: YYYY-MM-DD (または HH:MM)",
                                    "Format: YYYY-MM-DD [HH:MM]",
                                ))
                                .color(Color32::from_rgb(0xd4, 0x6b, 0x6b))
                                .small(),
                            );
                        }
                        ui.horizontal(|ui| {
                            ui.checkbox(
                                &mut self.only_favorites,
                                self.lang.t("★お気に入りのみ", "★Favorites only"),
                            );
                            if ui
                                .small_button(self.lang.t("一覧クリア", "Clear list"))
                                .clicked()
                            {
                                self.dir_scan = None;
                                self.items.clear();
                                self.cull_foreign_paths.clear();
                                self.active_folder_id = None;
                                self.cull_filter = CullFilter::All;
                                self.cull_active_path = None;
                                self.cull_compare_mode = false;
                                self.cull_selected.clear();
                                self.cull_select_anchor = None;
                            }
                        });
                    });

                    // Collapsible Virtual Folders with clean "⋯" menu (no cramped icon soup!)
                    let vf_title = format!(
                        "{} ({})",
                        self.lang.t("仮想フォルダ", "Virtual Folders"),
                        self.cull_catalog.folders.len()
                    );
                    let mut open_folder_id: Option<String> = None;
                    let mut bulk_pick_folder: Option<String> = None;
                    let mut export_folder: Option<(String, String)> = None;
                    let mut delete_folder_id: Option<String> = None;

                    egui::CollapsingHeader::new(RichText::new(vf_title).color(ACCENT))
                        .default_open(!self.cull_catalog.folders.is_empty())
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let resp = ui.add(
                                    egui::TextEdit::singleline(&mut self.cull_new_folder_name)
                                        .desired_width(175.0)
                                        .hint_text(
                                            self.lang
                                                .t("新規フォルダ名...", "New virtual folder..."),
                                        ),
                                );
                                let enter =
                                    resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                                if (enter || ui.small_button(self.lang.t("作成", "Add")).clicked())
                                    && !self.cull_new_folder_name.trim().is_empty()
                                {
                                    let raw = self.cull_new_folder_name.clone();
                                    match self.cull_catalog.create_folder(&raw) {
                                        Ok(_) => {
                                            self.cull_new_folder_name.clear();
                                            self.mark_cull_dirty();
                                            self.flush_cull_catalog(true);
                                        }
                                        Err(e) => self.status_msg = e,
                                    }
                                }
                            });

                            let folder_snapshot = self.cull_catalog.folders.clone();
                            for (idx, f) in folder_snapshot.iter().enumerate() {
                                let is_open =
                                    self.active_folder_id.as_deref() == Some(f.id.as_str());
                                let slot_badge = if idx < 9 {
                                    format!("[{}] ", idx + 1)
                                } else {
                                    String::new()
                                };
                                let row_frame = egui::Frame::NONE
                                    .fill(if is_open {
                                        Color32::from_rgb(0x2a, 0x25, 0x18)
                                    } else {
                                        BG_WIDGET
                                    })
                                    .stroke(Stroke::new(
                                        if is_open { 1.5_f32 } else { 1.0_f32 },
                                        if is_open { ACCENT } else { BORDER },
                                    ))
                                    .corner_radius(5.0)
                                    .inner_margin(egui::Margin::symmetric(6, 4));
                                row_frame.show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        if self.cull_editing_folder_id.as_deref()
                                            == Some(f.id.as_str())
                                        {
                                            let r = ui.add(
                                                egui::TextEdit::singleline(
                                                    &mut self.cull_editing_folder_name,
                                                )
                                                .desired_width(140.0),
                                            );
                                            if (r.lost_focus()
                                                && ui.input(|i| i.key_pressed(Key::Enter)))
                                                || ui.small_button("OK").clicked()
                                            {
                                                let _ = self.cull_catalog.rename_folder(
                                                    &f.id,
                                                    &self.cull_editing_folder_name.clone(),
                                                );
                                                self.cull_editing_folder_id = None;
                                                self.mark_cull_dirty();
                                                self.flush_cull_catalog(true);
                                            }
                                        } else {
                                            let lbl = format!(
                                                "{slot_badge}{} ({})",
                                                f.name,
                                                f.paths.len()
                                            );
                                            let row_w = (ui.available_width() - 32.0).max(80.0);
                                            let (rect, resp) = ui.allocate_exact_size(
                                                Vec2::new(row_w, 24.0),
                                                Sense::click(),
                                            );
                                            if resp.hovered() && !is_open {
                                                ui.painter().rect_filled(
                                                    rect,
                                                    4.0,
                                                    Color32::from_rgb(0x30, 0x33, 0x3b),
                                                );
                                            }
                                            ui.painter().text(
                                                Pos2::new(rect.left() + 6.0, rect.center().y),
                                                egui::Align2::LEFT_CENTER,
                                                lbl,
                                                egui::FontId::proportional(13.0),
                                                if is_open { ACCENT } else { TEXT },
                                            );
                                            if resp
                                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                                .on_hover_text(if is_open {
                                                    self.lang
                                                        .t("クリックで戻る", "Click to go back")
                                                } else {
                                                    self.lang.t("中身を表示", "View contents")
                                                })
                                                .clicked()
                                            {
                                                open_folder_id = Some(f.id.clone());
                                            }
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    ui.menu_button("⋯", |ui| {
                                                        if ui
                                                            .button(self.lang.t(
                                                                "全体選択を取込",
                                                                "Import global Picks",
                                                            ))
                                                            .clicked()
                                                        {
                                                            bulk_pick_folder = Some(f.id.clone());
                                                            ui.close_menu();
                                                        }
                                                        if ui
                                                            .button(self.lang.t(
                                                                "パス一覧を出力 (.txt)",
                                                                "Export path list (.txt)",
                                                            ))
                                                            .clicked()
                                                        {
                                                            export_folder = Some((
                                                                f.id.clone(),
                                                                f.name.clone(),
                                                            ));
                                                            ui.close_menu();
                                                        }
                                                        if ui
                                                            .button(
                                                                self.lang.t("名前を変更", "Rename"),
                                                            )
                                                            .clicked()
                                                        {
                                                            self.cull_editing_folder_id =
                                                                Some(f.id.clone());
                                                            self.cull_editing_folder_name =
                                                                f.name.clone();
                                                            ui.close_menu();
                                                        }
                                                        ui.separator();
                                                        let armed = self
                                                            .cull_confirm_delete_folder
                                                            .as_deref()
                                                            == Some(f.id.as_str());
                                                        let del_txt = if armed {
                                                            self.lang.t(
                                                                "本当に削除（元画像は保持）",
                                                                "Confirm delete (originals kept)",
                                                            )
                                                        } else {
                                                            self.lang.t(
                                                                "仮想フォルダを削除",
                                                                "Delete virtual folder",
                                                            )
                                                        };
                                                        if ui
                                                            .button(RichText::new(del_txt).color(
                                                                Color32::from_rgb(0xe0, 0x6b, 0x6b),
                                                            ))
                                                            .clicked()
                                                        {
                                                            if armed {
                                                                delete_folder_id =
                                                                    Some(f.id.clone());
                                                                self.cull_confirm_delete_folder =
                                                                    None;
                                                                ui.close_menu();
                                                            } else {
                                                                self.cull_confirm_delete_folder =
                                                                    Some(f.id.clone());
                                                            }
                                                        }
                                                    });
                                                },
                                            );
                                        }
                                    });
                                });
                                ui.add_space(2.0);
                            }
                        });

                    if let Some(fid) = open_folder_id {
                        self.open_virtual_folder(&fid, ctx);
                    }

                    // Place Back button BELOW virtual folders so toggling folders never shifts row positions!
                    if self.active_folder_id.is_some()
                        || matches!(self.cull_filter, CullFilter::Folder(_))
                    {
                        ui.add_space(2.0);
                        let back_lbl = match self.parent_folder_label() {
                            Some(name) => format!("← {name}"),
                            None => self.lang.t("← 戻る", "← Back").to_string(),
                        };
                        if ui
                            .add(
                                egui::Button::new(RichText::new(back_lbl).color(BG_BASE).strong())
                                    .fill(ACCENT)
                                    .min_size(Vec2::new(ui.available_width(), 26.0)),
                            )
                            .on_hover_text(
                                self.lang
                                    .t("元のフォルダへ戻る [Esc]", "Return to parent folder [Esc]"),
                            )
                            .clicked()
                        {
                            self.close_virtual_folder(ctx);
                        }
                    }
                    if let Some(fid) = bulk_pick_folder {
                        let cands: Vec<PathBuf> =
                            self.items.iter().map(|it| it.path.clone()).collect();
                        let added = self.cull_catalog.add_picked_to_folder(&fid, &cands);
                        self.mark_cull_dirty();
                        self.flush_cull_catalog(true);
                        self.status_msg = format!(
                            "{}: +{added}",
                            self.lang.t(
                                "選択中の写真をフォルダへ参照追加",
                                "Added selected references"
                            )
                        );
                    }
                    if let Some((fid, fname)) = export_folder {
                        if let Some(out) = rfd::FileDialog::new()
                            .set_file_name(format!("{fname}_paths.txt"))
                            .add_filter("Text list", &["txt"])
                            .save_file()
                        {
                            match self.cull_catalog.export_folder_path_list(&fid, &out) {
                                Ok(n) => {
                                    self.status_msg = format!(
                                        "{}: {n} → {}",
                                        self.lang.t("パス一覧出力完了", "Exported path list"),
                                        out.display()
                                    );
                                }
                                Err(e) => self.status_msg = e,
                            }
                        }
                    }
                    if let Some(fid) = delete_folder_id {
                        self.cull_catalog.delete_folder(&fid);
                        if self.active_folder_id.as_deref() == Some(fid.as_str())
                            || self.cull_filter == CullFilter::Folder(fid)
                        {
                            self.close_virtual_folder(ctx);
                        }
                        self.mark_cull_dirty();
                        self.flush_cull_catalog(true);
                    }

                    ui.separator();

                    let visible_paths = if self.cull_mode {
                        self.visible_cull_paths()
                    } else {
                        self.visible_edit_paths()
                    };
                    let mut load_target = None;
                    let mut fav_toggle = None;
                    let mut rate_target: Option<(PathBuf, CullStatus)> = None;
                    let mut go_cull = false;
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        if !self.cull_mode && visible_paths.is_empty() {
                            ui.add_space(12.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new(self.lang.t("選択 0", "0 selected"))
                                        .color(TEXT_MUTED)
                                        .small(),
                                );
                                ui.add_space(6.0);
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(self.lang.t("① 選別", "1. Cull"))
                                                .color(BG_BASE)
                                                .strong(),
                                        )
                                        .fill(ACCENT),
                                    )
                                    .clicked()
                                {
                                    go_cull = true;
                                }
                            });
                        }
                        for vp in &visible_paths {
                            let is_fav = self.favorites.contains(vp);
                            let st = self.active_status_of(vp);
                            let ready = self.cull_cache.is_ready(vp);
                            let missing = !vp.exists();
                            let selected = if self.cull_mode {
                                self.cull_active_path.as_ref() == Some(vp)
                            } else {
                                self.doc.source_path.as_deref() == Some(vp.to_str().unwrap_or(""))
                            };
                            let it_ref = self.items.iter().find(|x| &x.path == vp);
                            let name = it_ref.map(|x| x.name.clone()).unwrap_or_else(|| {
                                vp.file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("")
                                    .to_string()
                            });
                            let bg = match st {
                                CullStatus::Pick => Color32::from_rgb(0x1b, 0x2a, 0x21),
                                CullStatus::Reject => Color32::from_rgb(0x2d, 0x1d, 0x1d),
                                CullStatus::Unrated if selected => {
                                    Color32::from_rgb(0x2d, 0x29, 0x1e)
                                }
                                CullStatus::Unrated if is_fav => {
                                    Color32::from_rgb(0x25, 0x22, 0x19)
                                }
                                CullStatus::Unrated => BG_WIDGET,
                            };
                            let border_c = if selected {
                                ACCENT
                            } else {
                                match st {
                                    CullStatus::Pick => Color32::from_rgb(0x4d, 0xb8, 0x76),
                                    CullStatus::Reject => Color32::from_rgb(0xc9, 0x5a, 0x5a),
                                    CullStatus::Unrated => BORDER,
                                }
                            };
                            let frame = egui::Frame::NONE
                                .fill(bg)
                                .stroke(Stroke::new(
                                    if selected { 1.5_f32 } else { 1.0_f32 },
                                    border_c,
                                ))
                                .corner_radius(6.0)
                                .inner_margin(6.0);
                            frame.show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let thumb_box = Vec2::new(56.0, 42.0);
                                    let (trect, tresp) =
                                        ui.allocate_exact_size(thumb_box, Sense::click());
                                    if tresp.clicked() {
                                        load_target = Some(vp.clone());
                                    }
                                    ui.painter().rect_filled(trect, 3.0, BG_BASE);
                                    if let Some(tex) = it_ref.and_then(|x| x.texture.as_ref()) {
                                        let sz = tex.size_vec2();
                                        let sc = (thumb_box.x / sz.x.max(1.0))
                                            .min(thumb_box.y / sz.y.max(1.0));
                                        let draw_sz = sz * sc;
                                        let draw_rect =
                                            Rect::from_center_size(trect.center(), draw_sz);
                                        ui.painter().image(
                                            tex.id(),
                                            draw_rect,
                                            Rect::from_min_max(
                                                Pos2::new(0.0, 0.0),
                                                Pos2::new(1.0, 1.0),
                                            ),
                                            Color32::WHITE,
                                        );
                                    }
                                    ui.vertical(|ui| {
                                        let ready_dot = if missing {
                                            "!"
                                        } else if ready {
                                            "●"
                                        } else {
                                            "○"
                                        };
                                        let disp = format!("{ready_dot} {name}");
                                        let name_rt = RichText::new(disp)
                                            .color(if missing {
                                                Color32::from_rgb(0xe0, 0x6b, 0x6b)
                                            } else if selected {
                                                ACCENT
                                            } else {
                                                TEXT
                                            })
                                            .small();
                                        let resp = ui.add(
                                            egui::Label::new(name_rt)
                                                .truncate()
                                                .sense(Sense::click()),
                                        );
                                        if resp.clicked() {
                                            load_target = Some(vp.clone());
                                        }
                                        ui.horizontal(|ui| {
                                            let p_on = st == CullStatus::Pick;
                                            let r_on = st == CullStatus::Reject;
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new(self.lang.t("選択", "Sel"))
                                                            .color(if p_on {
                                                                BG_BASE
                                                            } else {
                                                                TEXT
                                                            })
                                                            .small(),
                                                    )
                                                    .fill(if p_on {
                                                        Color32::from_rgb(0x4d, 0xb8, 0x76)
                                                    } else {
                                                        BG_PANEL
                                                    }),
                                                )
                                                .clicked()
                                            {
                                                rate_target = Some((
                                                    vp.clone(),
                                                    if p_on {
                                                        CullStatus::Unrated
                                                    } else {
                                                        CullStatus::Pick
                                                    },
                                                ));
                                            }
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new(self.lang.t("非採用", "Rej"))
                                                            .color(if r_on {
                                                                BG_BASE
                                                            } else {
                                                                TEXT
                                                            })
                                                            .small(),
                                                    )
                                                    .fill(if r_on {
                                                        Color32::from_rgb(0xc9, 0x5a, 0x5a)
                                                    } else {
                                                        BG_PANEL
                                                    }),
                                                )
                                                .clicked()
                                            {
                                                rate_target = Some((
                                                    vp.clone(),
                                                    if r_on {
                                                        CullStatus::Unrated
                                                    } else {
                                                        CullStatus::Reject
                                                    },
                                                ));
                                            }
                                            if ui
                                                .small_button(if is_fav { "★" } else { "☆" })
                                                .clicked()
                                            {
                                                fav_toggle = Some(vp.clone());
                                            }
                                        });
                                    });
                                });
                            });
                            ui.add_space(4.0);
                        }
                    });
                    if let Some(p) = fav_toggle {
                        if !self.favorites.remove(&p) {
                            self.favorites.insert(p);
                        }
                        self.save_prefs_now();
                    }
                    if go_cull {
                        self.enter_or_exit_cull_mode(ctx);
                    }
                    if let Some((p, st)) = rate_target {
                        self.set_active_status(&p, st);
                        self.mark_cull_dirty();
                        if !self.cull_mode {
                            self.sync_edit_selection(None);
                        }
                    }
                    if let Some(p) = load_target {
                        if self.cull_mode {
                            self.switch_cull_to(p, ctx);
                        } else {
                            self.cull_active_path = Some(p.clone());
                            self.load_image_path(&p);
                        }
                    }
                });
        }

        // Right panel: Layers + Magnifier + 3 Tabs (hidden in Cull Mode for max canvas speed)
        if !self.focus_mode && !self.cull_mode {
            egui::SidePanel::right("right_inspector")
                .default_width(340.0)
                .min_width(300.0)
                .frame(
                    egui::Frame::NONE
                        .fill(BG_PANEL)
                        .inner_margin(egui::Margin::same(10)),
                )
                .show(ctx, |ui| {
                    self.ui_layers_section(ui);
                    ui.add_space(6.0);

                    // Fixed-size 120x120 WB magnifier (never shrinks canvas!)
                    if self.active_tool == ActiveTool::Dropper {
                        self.ui_magnifier(ui, ctx);
                        ui.add_space(6.0);
                    }

                    ui.horizontal(|ui| {
                        for (tab, label) in [
                            (RightTab::Basic, self.lang.t("基本調整", "Adjust")),
                            (RightTab::ToneCurve, self.lang.t("トーンカーブ", "Curves")),
                            (RightTab::Tools, self.lang.t("ツール・変形", "Tools")),
                        ] {
                            let active = self.active_tab == tab;
                            let btn = egui::Button::new(RichText::new(label).color(if active {
                                BG_BASE
                            } else {
                                TEXT
                            }))
                            .fill(if active {
                                ACCENT
                            } else {
                                BG_WIDGET
                            });
                            if ui.add(btn).clicked() {
                                self.active_tab = tab;
                            }
                        }
                    });
                    ui.separator();

                    egui::ScrollArea::vertical().show(ui, |ui| match self.active_tab {
                        RightTab::Basic => self.ui_basic_tab(ui),
                        RightTab::ToneCurve => self.ui_tone_curve_tab(ui),
                        RightTab::Tools => self.ui_tools_tab(ui),
                    });
                });
        }

        // Center Canvas (instant Cull View vs Edit Canvas)
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(BG_BASE))
            .show(ctx, |ui| {
                if self.cull_mode {
                    self.ui_cull_view(ui, ctx);
                } else {
                    self.ui_canvas(ui, ctx);
                }
            });

        self.ui_keymap_window(ctx);
    }
}

impl MiruPhotoApp {
    fn ui_keymap_window(&mut self, ctx: &egui::Context) {
        if !self.keymap_open {
            return;
        }
        let en = self.lang == Lang::En;
        // Handle active key capture before rendering buttons
        if let Some((cap_action, cap_slot)) = self.keymap_capturing {
            let captured = ctx.input(KeyCombo::capture_from_input);
            if let Some(combo) = captured {
                if combo.key == crate::keymap::KeyName::Escape
                    && !combo.ctrl
                    && !combo.shift
                    && !combo.alt
                    && cap_action != KeyAction::CullExit
                {
                    self.keymap_capturing = None;
                    self.keymap_msg = Some(if en {
                        "Canceled key capture.".into()
                    } else {
                        "キー入力をキャンセルしました。".into()
                    });
                } else {
                    match self.keymap.set_slot(cap_action, cap_slot, combo) {
                        Ok(()) => {
                            self.keymap_capturing = None;
                            self.keymap_pending_conflict = None;
                            self.keymap_msg = match self.keymap.save_default() {
                                Ok(()) => Some(if en {
                                    format!(
                                        "Bound {} -> {}",
                                        cap_action.label(true),
                                        combo.display_label()
                                    )
                                } else {
                                    format!(
                                        "「{}」を [{}] に割り当てました",
                                        cap_action.label(false),
                                        combo.display_label()
                                    )
                                }),
                                Err(e) => Some(format!("⚠ {e}")),
                            };
                        }
                        Err(conflict) => {
                            self.keymap_capturing = None;
                            self.keymap_pending_conflict =
                                Some((cap_action, cap_slot, combo, conflict.clone()));
                            self.keymap_msg = Some(if en {
                                format!(
                                    "Conflict: [{}] is already assigned to {}",
                                    combo.display_label(),
                                    conflict.action.label(true)
                                )
                            } else {
                                format!(
                                    "重複: [{}] は「{}」に割当済みです",
                                    combo.display_label(),
                                    conflict.action.label(false)
                                )
                            });
                        }
                    }
                }
            }
        }

        let mut open = self.keymap_open;
        let mut close_clicked = false;
        let mut save_now = false;
        egui::Window::new(self.lang.t("キー割り当て設定", "Keyboard Shortcuts"))
            .open(&mut open)
            .resizable(true)
            .default_width(600.0)
            .default_height(540.0)
            .collapsible(false)
            .show(ctx, |ui| {
                if self.keymap.load_failed_corrupt {
                    egui::Frame::NONE
                        .fill(Color32::from_rgb(0x3a, 0x20, 0x20))
                        .corner_radius(4.0)
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(self.lang.t(
                                    "⚠ 破損した keymap.json を退避し上書き保護中です。「既定に全リセット」で復旧保存できます。",
                                    "⚠ Corrupt keymap.json was backed up & locked. Click Reset All to unlock saving.",
                                ))
                                .color(Color32::from_rgb(0xf0, 0x90, 0x90))
                                .small(),
                            );
                        });
                    ui.add_space(4.0);
                }

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(self.lang.t(
                            "キーの枠をクリックしてから新しいキーを押してください（最大3個まで登録可）。",
                            "Click a key badge and press any key (up to 3 bindings per action).",
                        ))
                        .color(TEXT_MUTED)
                        .small(),
                    );
                });

                if let Some((act, slot, combo, conf)) = self.keymap_pending_conflict.clone() {
                    ui.add_space(4.0);
                    egui::Frame::NONE
                        .fill(Color32::from_rgb(0x33, 0x2b, 0x18))
                        .stroke(Stroke::new(1.0_f32, ACCENT))
                        .corner_radius(4.0)
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(if en {
                                        format!(
                                            "[{}] conflicts with {}",
                                            combo.display_label(),
                                            conf.action.label(true)
                                        )
                                    } else {
                                        format!(
                                            "[{}] は「{}」と重複",
                                            combo.display_label(),
                                            conf.action.label(false)
                                        )
                                    })
                                    .color(ACCENT)
                                    .small(),
                                );
                                if ui.small_button(self.lang.t("入れ替え", "Swap")).clicked() {
                                    self.keymap.swap_with_conflict(act, slot, combo, &conf);
                                    self.keymap_pending_conflict = None;
                                    self.keymap_msg = Some(
                                        self.lang
                                            .t("キーを入れ替えました", "Swapped keybindings.")
                                            .into(),
                                    );
                                    save_now = true;
                                }
                                if ui.small_button(self.lang.t("取消", "Cancel")).clicked() {
                                    self.keymap_pending_conflict = None;
                                }
                            });
                        });
                } else if let Some(ref msg) = self.keymap_msg {
                    ui.label(RichText::new(msg).color(ACCENT).small());
                }

                ui.separator();
                egui::ScrollArea::vertical()
                    .id_salt("keymap_scroll")
                    .max_height(390.0)
                    .show(ui, |ui| {
                        for scope in [KeyScope::Global, KeyScope::Cull, KeyScope::Editor] {
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(scope.label(en))
                                    .color(ACCENT)
                                    .strong()
                                    .small(),
                            );
                            ui.separator();
                            for action in KeyAction::ALL {
                                if action.scope() != scope {
                                    continue;
                                }
                                ui.horizontal(|ui| {
                                    ui.add_sized(
                                        [185.0, 22.0],
                                        egui::Label::new(
                                            RichText::new(action.label(en)).color(TEXT).small(),
                                        )
                                        .truncate(),
                                    );
                                    let keys = self.keymap.keys(action).to_vec();
                                    for (slot, combo) in keys.iter().enumerate() {
                                        let capturing =
                                            self.keymap_capturing == Some((action, slot));
                                        let lbl = if capturing {
                                            self.lang.t("入力待ち...", "Press key...").into()
                                        } else {
                                            combo.display_label()
                                        };
                                        let btn = egui::Button::new(
                                            RichText::new(lbl)
                                                .color(if capturing { BG_BASE } else { TEXT })
                                                .small(),
                                        )
                                        .fill(if capturing { ACCENT } else { BG_WIDGET })
                                        .min_size(Vec2::new(68.0, 22.0));
                                        if ui.add(btn).clicked() {
                                            self.keymap_capturing = if capturing {
                                                None
                                            } else {
                                                Some((action, slot))
                                            };
                                            self.keymap_pending_conflict = None;
                                        }
                                        if keys.len() > 1
                                            && ui
                                                .small_button("×")
                                                .on_hover_text(self.lang.t("削除", "Remove"))
                                                .clicked()
                                        {
                                            self.keymap.remove_slot(action, slot);
                                            self.keymap_capturing = None;
                                            save_now = true;
                                        }
                                    }
                                    if keys.len() < crate::keymap::MAX_KEYS_PER_ACTION {
                                        let add_slot = keys.len();
                                        let capturing =
                                            self.keymap_capturing == Some((action, add_slot));
                                        let add_btn = egui::Button::new(
                                            RichText::new(if capturing {
                                                self.lang.t("入力待ち...", "Press...")
                                            } else {
                                                "+"
                                            })
                                            .color(if capturing { BG_BASE } else { TEXT_MUTED })
                                            .small(),
                                        )
                                        .fill(if capturing { ACCENT } else { BG_PANEL });
                                        if ui
                                            .add(add_btn)
                                            .on_hover_text(
                                                self.lang.t("別キーを追加", "Add alternate key"),
                                            )
                                            .clicked()
                                        {
                                            self.keymap_capturing = if capturing {
                                                None
                                            } else {
                                                Some((action, add_slot))
                                            };
                                            self.keymap_pending_conflict = None;
                                        }
                                    }
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .small_button("↺")
                                                .on_hover_text(self.lang.t(
                                                    "この操作を既定に戻す",
                                                    "Reset to default",
                                                ))
                                                .clicked()
                                            {
                                                self.keymap.reset_action(action);
                                                self.keymap_capturing = None;
                                                self.keymap_pending_conflict = None;
                                                save_now = true;
                                            }
                                        },
                                    );
                                });
                            }
                            if scope == KeyScope::Cull {
                                ui.label(
                                    RichText::new(self.lang.t(
                                        "※ [1]〜[9] は仮想フォルダの参照登録/解除（固定）",
                                        "※ [1]–[9] toggle virtual folder slots 1–9 (fixed)",
                                    ))
                                    .color(TEXT_MUTED)
                                    .small(),
                                );
                            }
                        }
                    });

                ui.separator();
                ui.horizontal(|ui| {
                    if ui
                        .button(self.lang.t("既定に全リセット", "Reset All Defaults"))
                        .clicked()
                    {
                        self.keymap.reset_all_and_unlock();
                        self.keymap_capturing = None;
                        self.keymap_pending_conflict = None;
                        self.keymap_msg = Some(
                            self.lang
                                .t("すべてのキーを既定値へ戻しました", "All shortcuts reset.")
                                .into(),
                        );
                        save_now = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button(self.lang.t("閉じる", "Close")).clicked() {
                            close_clicked = true;
                        }
                    });
                });
            });

        if close_clicked {
            open = false;
        }

        if save_now {
            if let Err(e) = self.keymap.save_default() {
                self.keymap_msg = Some(format!("⚠ {e}"));
            }
        }
        if !open {
            self.keymap_open = false;
            self.keymap_capturing = None;
        }
    }
    fn open_cull_compare(&mut self, vis: &[PathBuf], explicit: Option<Vec<PathBuf>>) {
        let mut chosen: Vec<PathBuf> = if let Some(list) = explicit {
            list.into_iter().take(4).collect()
        } else if self.cull_selected.len() >= 2 {
            vis.iter()
                .filter(|p| self.cull_selected.contains(*p))
                .take(4)
                .cloned()
                .collect()
        } else if let Some(ref cur) = self.cull_active_path {
            let start = vis.iter().position(|p| p == cur).unwrap_or(0);
            vis.iter().skip(start).take(2).cloned().collect()
        } else {
            vis.iter().take(2).cloned().collect()
        };
        if chosen.is_empty() {
            return;
        }
        chosen.dedup();
        self.cull_compare_paths = chosen;
        self.cull_compare_mode = true;
        self.cull_compare_sync_zoom = 1.0;
        self.cull_compare_pan = Vec2::ZERO;
    }

    fn set_cull_compare_count(&mut self, vis: &[PathBuf], target_n: usize) {
        let target_n = target_n.clamp(2, 4);
        let mut list = self.cull_compare_paths.clone();
        if list.len() > target_n {
            list.truncate(target_n);
        } else {
            for p in vis {
                if list.len() >= target_n {
                    break;
                }
                if !list.contains(p) {
                    list.push(p.clone());
                }
            }
        }
        self.cull_compare_paths = list;
    }

    fn ui_cull_compare_view(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, vis: &[PathBuf]) {
        let ai_mature = self.cull_ai.is_mature();
        let mut exit_cmp = false;
        let mut resize_to: Option<usize> = None;
        let mut remove_path: Option<PathBuf> = None;
        let mut rate_cmd: Option<(PathBuf, CullStatus)> = None;
        let mut edit_path: Option<PathBuf> = None;

        // Compare toolbar
        egui::Frame::NONE
            .fill(BG_WIDGET)
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(self.lang.t("並列比較:", "Compare:"))
                            .color(ACCENT)
                            .strong()
                            .small(),
                    );
                    for n in [2usize, 3, 4] {
                        let on = self.cull_compare_paths.len() == n;
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(format!("{n}{}", self.lang.t("枚", "")))
                                        .color(if on { BG_BASE } else { TEXT })
                                        .small(),
                                )
                                .fill(if on {
                                    ACCENT
                                } else {
                                    BG_PANEL
                                }),
                            )
                            .clicked()
                        {
                            resize_to = Some(n);
                        }
                    }
                    ui.separator();
                    ui.label(
                        RichText::new(format!(
                            "{} {:.0}%",
                            self.lang.t("同期ズーム:", "Sync Zoom:"),
                            self.cull_compare_sync_zoom * 100.0
                        ))
                        .color(TEXT_MUTED)
                        .small(),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.cull_compare_sync_zoom, 1.0..=4.0)
                            .show_value(false),
                    );
                    let z_key = self.keymap.primary_label(KeyAction::CullZoomToggle);
                    if ui
                        .small_button(if self.cull_compare_sync_zoom > 1.05 {
                            format!("{} [{z_key}]", self.lang.t("全体", "Fit"))
                        } else {
                            format!("250% [{z_key}]")
                        })
                        .clicked()
                    {
                        if self.cull_compare_sync_zoom > 1.05 {
                            self.cull_compare_sync_zoom = 1.0;
                            self.cull_compare_pan = Vec2::ZERO;
                        } else {
                            self.cull_compare_sync_zoom = 2.5;
                        }
                    }
                    if ui
                        .small_button(self.lang.t("位置リセット", "Center"))
                        .clicked()
                    {
                        self.cull_compare_pan = Vec2::ZERO;
                    }
                    ui.label(
                        RichText::new(self.lang.t(
                            "（どの枠をドラッグ/ホイールしても全枠同期）",
                            "(Drag or scroll any pane to sync all)",
                        ))
                        .color(TEXT_MUTED)
                        .small(),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let v_key = self.keymap.primary_label(KeyAction::CullCompareToggle);
                        if ui
                            .button(format!("{} [{v_key}]", self.lang.t("比較終了", "Done")))
                            .clicked()
                        {
                            exit_cmp = true;
                        }
                    });
                });
            });

        let paths: Vec<PathBuf> = self
            .cull_compare_paths
            .iter()
            .filter(|p| p.exists())
            .cloned()
            .collect();
        if paths.is_empty() {
            self.cull_compare_mode = false;
            return;
        }
        let n = paths.len();
        let (cols, rows) = match n {
            1 => (1, 1),
            2 => (2, 1),
            3 => (3, 1),
            _ => (2, 2),
        };
        let avail_w = ui.available_width().max(320.0);
        let avail_h = ui.available_height().max(240.0);
        let gap = 8.0;
        let cell_w = ((avail_w - gap * (cols as f32 + 1.0)) / cols as f32).max(120.0);
        let cell_h = ((avail_h - gap * (rows as f32 + 1.0)) / rows as f32).max(120.0);

        let best_sharp_path = paths
            .iter()
            .max_by_key(|p| {
                self.items
                    .iter()
                    .find(|x| &x.path == *p)
                    .and_then(|x| x.cull_features)
                    .map(|f| f.sharpness_score_100())
                    .unwrap_or(0)
            })
            .cloned();

        let mut pan_delta = Vec2::ZERO;
        let mut zoom_mult = 1.0f32;
        ui.add_space(gap * 0.5);
        for row_paths in paths.chunks(cols) {
            ui.horizontal(|ui| {
                ui.add_space(gap * 0.5);
                for p in row_paths {
                    let st = self.active_status_of(p);
                    let it_ref = self.items.iter().find(|x| &x.path == p);
                    let sharp = it_ref
                        .and_then(|x| x.cull_features)
                        .map(|f| f.sharpness_score_100());
                    let is_best = n >= 2 && best_sharp_path.as_ref() == Some(p);
                    let pred = if self.cull_ai_show_scores && ai_mature {
                        it_ref
                            .and_then(|x| x.cull_features)
                            .and_then(|f| self.cull_ai.predict(f))
                    } else {
                        None
                    };
                    let hit = self.cull_cache.request(ctx, vis, p);
                    let tex_opt = match hit {
                        PreviewHit::Gpu(t, _) | PreviewHit::Ram(t) => Some(t),
                        PreviewHit::Pending => it_ref.and_then(|x| x.texture.clone()),
                    };
                    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    let border_c = match st {
                        CullStatus::Pick => Color32::from_rgb(0x4d, 0xb8, 0x76),
                        CullStatus::Reject => Color32::from_rgb(0xc9, 0x5a, 0x5a),
                        CullStatus::Unrated if is_best => ACCENT,
                        CullStatus::Unrated => BORDER,
                    };

                    egui::Frame::NONE
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(2.0_f32, border_c))
                        .corner_radius(4.0)
                        .inner_margin(6.0)
                        .show(ui, |ui| {
                            ui.set_width(cell_w - 14.0);
                            ui.set_height(cell_h - 14.0);
                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(fname).color(TEXT).small().strong(),
                                        )
                                        .truncate(),
                                    );
                                    if let Some(sh) = sharp {
                                        let lbl = if is_best {
                                            format!("★{}{sh}", self.lang.t("鮮", "S"))
                                        } else {
                                            format!("{}{sh}", self.lang.t("鮮", "S"))
                                        };
                                        ui.label(
                                            RichText::new(lbl)
                                                .color(if is_best {
                                                    Color32::from_rgb(0x4d, 0xb8, 0x76)
                                                } else {
                                                    TEXT_MUTED
                                                })
                                                .small()
                                                .strong(),
                                        );
                                    }
                                    if let Some(ref pr) = pred {
                                        let pct = (pr.pick_prob * 100.0).round() as u8;
                                        ui.label(
                                            RichText::new(format!("AI {pct}%"))
                                                .color(ACCENT)
                                                .small(),
                                        );
                                    }
                                    if n > 2 {
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui.small_button("×").clicked() {
                                                    remove_path = Some(p.clone());
                                                }
                                            },
                                        );
                                    }
                                });

                                let img_h = (cell_h - 70.0).max(80.0);
                                let img_w = (cell_w - 16.0).max(80.0);
                                let (rect, resp) = ui.allocate_exact_size(
                                    Vec2::new(img_w, img_h),
                                    Sense::click_and_drag(),
                                );
                                let painter = ui.painter_at(rect);
                                painter.rect_filled(rect, 2.0, BG_BASE);
                                if let Some(tex) = tex_opt {
                                    let sz = tex.size_vec2();
                                    let fit_sc = (rect.width() / sz.x.max(1.0))
                                        .min(rect.height() / sz.y.max(1.0));
                                    let draw_sz = sz * fit_sc * self.cull_compare_sync_zoom;
                                    let offset = Vec2::new(
                                        self.cull_compare_pan.x * draw_sz.x,
                                        self.cull_compare_pan.y * draw_sz.y,
                                    );
                                    let draw_r =
                                        Rect::from_center_size(rect.center() + offset, draw_sz);
                                    painter.image(
                                        tex.id(),
                                        draw_r,
                                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                        Color32::WHITE,
                                    );
                                    if resp.dragged() {
                                        let d = resp.drag_delta();
                                        pan_delta = Vec2::new(
                                            d.x / draw_sz.x.max(1.0),
                                            d.y / draw_sz.y.max(1.0),
                                        );
                                    }
                                    if resp.hovered() {
                                        let sy = ctx.input(|i| i.smooth_scroll_delta.y);
                                        if sy.abs() > 0.5 {
                                            zoom_mult = if sy > 0.0 { 1.15 } else { 1.0 / 1.15 };
                                        }
                                    }
                                }

                                ui.horizontal(|ui| {
                                    let p_on = st == CullStatus::Pick;
                                    let r_on = st == CullStatus::Reject;
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(self.lang.t("採", "Pick"))
                                                    .color(if p_on { BG_BASE } else { TEXT })
                                                    .small(),
                                            )
                                            .fill(
                                                if p_on {
                                                    Color32::from_rgb(0x4d, 0xb8, 0x76)
                                                } else {
                                                    BG_WIDGET
                                                },
                                            ),
                                        )
                                        .clicked()
                                    {
                                        rate_cmd = Some((
                                            p.clone(),
                                            if p_on {
                                                CullStatus::Unrated
                                            } else {
                                                CullStatus::Pick
                                            },
                                        ));
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(self.lang.t("不", "Rej"))
                                                    .color(if r_on { BG_BASE } else { TEXT })
                                                    .small(),
                                            )
                                            .fill(
                                                if r_on {
                                                    Color32::from_rgb(0xc9, 0x5a, 0x5a)
                                                } else {
                                                    BG_WIDGET
                                                },
                                            ),
                                        )
                                        .clicked()
                                    {
                                        rate_cmd = Some((
                                            p.clone(),
                                            if r_on {
                                                CullStatus::Unrated
                                            } else {
                                                CullStatus::Reject
                                            },
                                        ));
                                    }
                                    if ui.small_button(self.lang.t("未", "U")).clicked() {
                                        rate_cmd = Some((p.clone(), CullStatus::Unrated));
                                    }
                                    if ui.small_button(self.lang.t("編集", "Edit")).clicked() {
                                        edit_path = Some(p.clone());
                                    }
                                });
                            });
                        });
                    ui.add_space(gap * 0.5);
                }
            });
            ui.add_space(gap * 0.5);
        }

        if pan_delta != Vec2::ZERO {
            self.cull_compare_pan.x = (self.cull_compare_pan.x + pan_delta.x).clamp(-0.48, 0.48);
            self.cull_compare_pan.y = (self.cull_compare_pan.y + pan_delta.y).clamp(-0.48, 0.48);
        }
        if (zoom_mult - 1.0).abs() > 0.01 {
            self.cull_compare_sync_zoom = (self.cull_compare_sync_zoom * zoom_mult).clamp(1.0, 4.0);
            if self.cull_compare_sync_zoom <= 1.02 {
                self.cull_compare_pan = Vec2::ZERO;
            }
        }
        if let Some(sz) = resize_to {
            self.set_cull_compare_count(vis, sz);
        }
        if let Some(rp) = remove_path {
            self.cull_compare_paths.retain(|x| x != &rp);
        }
        if let Some((tp, st)) = rate_cmd {
            self.set_active_status(&tp, st);
            self.mark_cull_dirty();
        }
        if let Some(ep) = edit_path {
            self.enter_edit_mode(Some(ep));
        }
        if exit_cmp {
            self.cull_compare_mode = false;
        }
    }

    fn labeled_cull_counts_ready(&self) -> (usize, usize) {
        let mut pick_n = 0usize;
        let mut rej_n = 0usize;
        for it in &self.items {
            if it.cull_features.is_none() {
                continue;
            }
            match self.active_status_of(&it.path) {
                CullStatus::Pick => pick_n += 1,
                CullStatus::Reject => rej_n += 1,
                CullStatus::Unrated => {}
            }
        }
        (pick_n, rej_n)
    }

    fn train_cull_ai_from_current(&mut self) {
        let en = self.lang == Lang::En;
        let mut batch = Vec::new();
        for it in &self.items {
            let st = self.active_status_of(&it.path);
            if st == CullStatus::Unrated {
                continue;
            }
            if let Some(feats) = it.cull_features {
                batch.push((hash_path_key(&it.path), st, feats));
            }
        }
        let updated = self.cull_ai.record_labeled(batch);
        match self.cull_ai.train() {
            Ok(m) => {
                let (pick_n, reject_n, loo_acc) = (m.pick_n, m.reject_n, m.loo_accuracy);
                self.cull_ai_show_scores = true;
                let acc_txt = loo_acc
                    .map(|a| format!("{:.0}%", a * 100.0))
                    .unwrap_or_else(|| "—".into());
                let save_note = match self.cull_ai.save_default() {
                    Ok(()) => String::new(),
                    Err(e) => format!(" (⚠ {e})"),
                };
                self.status_msg = if en {
                    format!(
                        "Cull AI trained: Selected {pick_n}/Rejected {reject_n} (+{updated} updated), LOO acc {acc_txt}{save_note}"
                    )
                } else {
                    format!(
                        "AI選別を学習完了: 選択{pick_n}/非採用{reject_n} (更新{updated}件)・交差検証精度 {acc_txt}{save_note}"
                    )
                };
            }
            Err(e) => {
                let _ = self.cull_ai.save_default();
                self.status_msg = if en {
                    format!("Cull AI needs more labels (+{updated} saved): {e}")
                } else {
                    format!("AI選別の特徴を保存(+{updated}件) — {e}")
                };
            }
        }
    }

    fn apply_cull_ai_suggestions_unrated_only(&mut self) {
        let en = self.lang == Lang::En;
        if !self.cull_ai.is_mature() {
            self.status_msg = if en {
                "Train Cull AI with at least 3 Selected & 3 Rejected first.".into()
            } else {
                "先に選択3枚・非採用3枚以上で「AI選別を学習」を実行してください。".into()
            };
            return;
        }
        let mut p_cnt = 0usize;
        let mut r_cnt = 0usize;
        let mut pending_updates: Vec<(PathBuf, CullStatus)> = Vec::new();
        for it in &self.items {
            if self.active_status_of(&it.path) != CullStatus::Unrated {
                continue;
            }
            let Some(feats) = it.cull_features else {
                continue;
            };
            let Some(pred) = self.cull_ai.predict(feats) else {
                continue;
            };
            match pred.suggested {
                CullStatus::Pick => {
                    pending_updates.push((it.path.clone(), CullStatus::Pick));
                    p_cnt += 1;
                }
                CullStatus::Reject => {
                    pending_updates.push((it.path.clone(), CullStatus::Reject));
                    r_cnt += 1;
                }
                CullStatus::Unrated => {}
            }
        }
        for (p, st) in pending_updates {
            self.set_active_status(&p, st);
        }
        if p_cnt + r_cnt > 0 {
            self.mark_cull_dirty();
        }
        self.status_msg = if en {
            format!("AI pre-sorted unselected photos only: +{p_cnt} Selected / +{r_cnt} Rejected (manual labels kept)")
        } else {
            format!("非選択のみ AI 仮選別: 選択+{p_cnt} / 非採用+{r_cnt}（手動判定は保持）")
        };
    }

    fn ui_cull_grid_view(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        vis: &[PathBuf],
        active: &Path,
    ) {
        let en = self.lang == Lang::En;
        let mut open_loupe: Option<PathBuf> = None;
        let mut compare_req: Option<Vec<PathBuf>> = None;
        let mut bulk_status: Option<CullStatus> = None;
        let mut bulk_folder: Option<(String, bool)> = None;
        let mut do_train = false;
        let mut do_suggest = false;
        let (p_ready, r_ready) = self.labeled_cull_counts_ready();
        let ai_mature = self.cull_ai.is_mature();
        let (ai_p, ai_r) = self.cull_ai.class_counts();

        // Compact Grid Control & Bulk Action Strip
        egui::Frame::NONE
            .fill(BG_WIDGET)
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(self.lang.t("サイズ:", "Size:"))
                            .color(TEXT_MUTED)
                            .small(),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.cull_grid_size, 120.0..=320.0)
                            .show_value(false)
                            .max_decimals(0),
                    );
                    ui.separator();
                    let sel_n = self.cull_selected.len();
                    ui.label(
                        RichText::new(if en {
                            format!("Selected: {sel_n}")
                        } else {
                            format!("選択: {sel_n}枚")
                        })
                        .color(if sel_n > 1 { ACCENT } else { TEXT_MUTED })
                        .small(),
                    );
                    if ui.small_button(self.lang.t("全選択", "All")).clicked() {
                        self.cull_selected = vis.iter().cloned().collect();
                    }
                    if ui.small_button(self.lang.t("解除", "Clear")).clicked() {
                        self.cull_selected.clear();
                    }
                    if ui
                        .small_button(format!(
                            "{} [{}]",
                            self.lang.t("並列比較", "Compare"),
                            self.keymap.primary_label(KeyAction::CullCompareToggle)
                        ))
                        .on_hover_text(self.lang.t(
                            "選択中の 2〜4枚（未選択なら現在位置から2枚）を同期ズーム並列比較",
                            "Side-by-side sync-zoom compare for 2–4 selected photos",
                        ))
                        .clicked()
                    {
                        compare_req = Some(Vec::new());
                    }
                    ui.separator();
                    let grp_btn = egui::Button::new(
                        RichText::new(self.lang.t("連写まとめ", "Burst Group"))
                            .color(if self.cull_burst_group_on {
                                BG_BASE
                            } else {
                                TEXT
                            })
                            .small(),
                    )
                    .fill(if self.cull_burst_group_on {
                        ACCENT
                    } else {
                        BG_PANEL
                    });
                    if ui
                        .add(grp_btn)
                        .on_hover_text(self.lang.t(
                            "dHash64 類似度で連写・似た構図を自動グループ化＋最鮮鋭バッジ表示",
                            "Group visually similar shots using dHash64 + highlight sharpest frame",
                        ))
                        .clicked()
                    {
                        self.cull_burst_group_on = !self.cull_burst_group_on;
                    }
                    if self.cull_burst_group_on {
                        for (lbl, thr) in [
                            (self.lang.t("厳", "Hi"), 8u32),
                            (self.lang.t("中", "Md"), 12u32),
                            (self.lang.t("緩", "Lo"), 16u32),
                        ] {
                            let on = self.cull_burst_hamming == thr;
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(lbl)
                                            .color(if on { BG_BASE } else { TEXT_MUTED })
                                            .small(),
                                    )
                                    .fill(if on { ACCENT } else { BG_PANEL }),
                                )
                                .clicked()
                            {
                                self.cull_burst_hamming = thr;
                            }
                        }
                    }
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(self.lang.t("選択", "Select"))
                                    .color(BG_BASE)
                                    .small(),
                            )
                            .fill(Color32::from_rgb(0x4d, 0xb8, 0x76)),
                        )
                        .clicked()
                    {
                        bulk_status = Some(CullStatus::Pick);
                    }
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(self.lang.t("非採用", "Reject"))
                                    .color(TEXT)
                                    .small(),
                            )
                            .fill(Color32::from_rgb(0xc9, 0x5a, 0x5a)),
                        )
                        .clicked()
                    {
                        bulk_status = Some(CullStatus::Reject);
                    }
                    if ui.small_button(self.lang.t("非選択", "Unselect")).clicked() {
                        bulk_status = Some(CullStatus::Unrated);
                    }
                    if !self.cull_catalog.folders.is_empty() {
                        let sel_targets: Vec<PathBuf> = if !self.cull_selected.is_empty() {
                            self.cull_selected.iter().cloned().collect()
                        } else {
                            vec![active.to_path_buf()]
                        };
                        let menu_lbl = if self.cull_selected.len() > 1 {
                            format!(
                                "{} ({}) ▼",
                                self.lang.t("フォルダ", "Folders"),
                                self.cull_selected.len()
                            )
                        } else {
                            self.lang.t("フォルダ ▼", "Folders ▼").to_string()
                        };
                        ui.menu_button(menu_lbl, |ui| {
                            for f in &self.cull_catalog.folders {
                                let in_cnt = sel_targets
                                    .iter()
                                    .filter(|p| f.paths.iter().any(|x| x == *p))
                                    .count();
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "{} ({in_cnt}/{})",
                                            f.name,
                                            sel_targets.len()
                                        ))
                                        .color(if in_cnt > 0 {
                                            Color32::from_rgb(0x4d, 0xb8, 0x76)
                                        } else {
                                            TEXT
                                        }),
                                    );
                                    if ui
                                        .small_button("+")
                                        .on_hover_text(self.lang.t("入れる", "Add"))
                                        .clicked()
                                    {
                                        bulk_folder = Some((f.id.clone(), true));
                                        ui.close_menu();
                                    }
                                    if in_cnt > 0
                                        && ui
                                            .small_button("−")
                                            .on_hover_text(self.lang.t("外す", "Remove"))
                                            .clicked()
                                    {
                                        bulk_folder = Some((f.id.clone(), false));
                                        ui.close_menu();
                                    }
                                });
                            }
                        });
                    }
                    ui.separator();
                    let ready_enough =
                        p_ready >= MIN_SAMPLES_PER_CLASS && r_ready >= MIN_SAMPLES_PER_CLASS;
                    let train_lbl = if en {
                        format!("Train AI ({p_ready}/{r_ready})")
                    } else {
                        format!("AI学習 ({p_ready}/{r_ready})")
                    };
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(train_lbl)
                                    .color(if ready_enough { BG_BASE } else { TEXT })
                                    .small()
                                    .strong(),
                            )
                            .fill(if ready_enough { ACCENT } else { BG_PANEL }),
                        )
                        .on_hover_text(self.lang.t(
                            "選択/非採用の画質特徴（鮮鋭度・露出・白黒潰れ等）だけを匿名ハッシュで学習・保存します（元パス/画像非保存）",
                            "Learns focus/exposure features locally using SHA-256 path hashes only (no raw paths saved)",
                        ))
                        .clicked()
                    {
                        do_train = true;
                    }
                    if ai_mature {
                        ui.checkbox(
                            &mut self.cull_ai_show_scores,
                            self.lang.t("AIスコア", "AI %"),
                        );
                        if ui
                            .small_button(self.lang.t("AI仮選別", "Auto-Sort"))
                            .on_hover_text(self.lang.t(
                                "非選択の写真だけ AI 予測確率 (>=72%選択 / <=28%非採用) で仮選別します",
                                "Pre-sorts ONLY unselected photos using >=72% Selected / <=28% Rejected",
                            ))
                            .clicked()
                        {
                            do_suggest = true;
                        }
                    } else {
                        ui.label(
                            RichText::new(if en {
                                format!("Saved: S{ai_p}/R{ai_r}")
                            } else {
                                format!("学習済: 選{ai_p}/非{ai_r}")
                            })
                            .color(TEXT_MUTED)
                            .small(),
                        );
                    }
                });
            });

        // Multi-column scrollable grid
        let avail_w = ui.available_width().max(240.0);
        let gap = 8.0;
        let card_w = self.cull_grid_size.clamp(120.0, 320.0);
        let cols = ((avail_w - 16.0 + gap) / (card_w + gap)).floor().max(2.0) as usize;
        let img_h = (card_w * 0.68).round();

        // Precompute optional dHash64 burst clusters
        type BurstLayout = (Vec<(Vec<PathBuf>, PathBuf)>, Vec<PathBuf>, HashSet<PathBuf>);
        let (burst_sections, solo_paths, best_sharp_set): BurstLayout = if self.cull_burst_group_on
        {
            let entries: Vec<(u64, u8)> = vis
                .iter()
                .map(|p| {
                    let it = self.items.iter().find(|x| &x.path == p);
                    let dh = it.and_then(|x| x.dhash).unwrap_or(0);
                    let sh = it
                        .and_then(|x| x.cull_features)
                        .map(|f| f.sharpness_score_100())
                        .unwrap_or(0);
                    (dh, sh)
                })
                .collect();
            let groups = group_similar_by_dhash(&entries, self.cull_burst_hamming);
            let mut in_group = HashSet::new();
            let mut best_set = HashSet::new();
            let mut secs = Vec::new();
            for g in groups {
                let mut gp = Vec::with_capacity(g.indices.len());
                for idx in g.indices {
                    in_group.insert(idx);
                    gp.push(vis[idx].clone());
                }
                let best_p = vis[g.best_idx].clone();
                best_set.insert(best_p.clone());
                secs.push((gp, best_p));
            }
            let solos: Vec<PathBuf> = vis
                .iter()
                .enumerate()
                .filter(|(i, _)| !in_group.contains(i))
                .map(|(_, p)| p.clone())
                .collect();
            (secs, solos, best_set)
        } else {
            (Vec::new(), vis.to_vec(), HashSet::new())
        };

        let active_fid = self.active_folder_id.clone();
        let render_card_rows =
            |ui: &mut egui::Ui,
             paths_slice: &[PathBuf],
             sel_set: &mut HashSet<PathBuf>,
             anchor: &mut Option<PathBuf>,
             active_slot: &mut Option<PathBuf>,
             open_loupe_out: &mut Option<PathBuf>| {
                for chunk in paths_slice.chunks(cols) {
                    ui.horizontal(|ui| {
                        ui.add_space(6.0);
                        for path in chunk {
                            let st = match active_fid {
                                Some(ref fid) => self.cull_catalog.folder_status_of(fid, path),
                                None => self.cull_catalog.status_of(path),
                            };
                            let is_active = path == active;
                            let is_sel = sel_set.contains(path) || is_active;
                            let is_best_burst = best_sharp_set.contains(path);
                            let it_ref = self.items.iter().find(|x| &x.path == path);
                            let tex = it_ref.and_then(|x| x.texture.as_ref());
                            let feats = it_ref.and_then(|x| x.cull_features);
                            let sharp = feats.map(|f| f.sharpness_score_100());
                            let pred = if self.cull_ai_show_scores && ai_mature {
                                feats.and_then(|f| self.cull_ai.predict(f))
                            } else {
                                None
                            };
                            let vf_count = self.cull_catalog.folders_containing(path).len();
                            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");

                            let border_c = if sel_set.contains(path) {
                                ACCENT
                            } else {
                                match st {
                                    CullStatus::Pick => Color32::from_rgb(0x4d, 0xb8, 0x76),
                                    CullStatus::Reject => Color32::from_rgb(0xc9, 0x5a, 0x5a),
                                    CullStatus::Unrated if is_active => ACCENT,
                                    CullStatus::Unrated => BORDER,
                                }
                            };
                            let bg = match st {
                                CullStatus::Pick => Color32::from_rgb(0x18, 0x26, 0x1e),
                                CullStatus::Reject => Color32::from_rgb(0x28, 0x19, 0x19),
                                CullStatus::Unrated => BG_PANEL,
                            };

                            let card_resp = egui::Frame::NONE
                                .fill(bg)
                                .stroke(Stroke::new(
                                    if is_sel { 2.5_f32 } else { 1.0_f32 },
                                    border_c,
                                ))
                                .corner_radius(4.0)
                                .inner_margin(5.0)
                                .show(ui, |ui| {
                                    ui.set_width(card_w - 12.0);
                                    ui.vertical(|ui| {
                                        let (img_rect, resp) = ui.allocate_exact_size(
                                            Vec2::new(card_w - 12.0, img_h),
                                            Sense::click(),
                                        );
                                        ui.painter().rect_filled(img_rect, 2.0, BG_BASE);
                                        if let Some(t) = tex {
                                            let sz = t.size_vec2();
                                            let sc = (img_rect.width() / sz.x.max(1.0))
                                                .min(img_rect.height() / sz.y.max(1.0));
                                            let draw_r =
                                                Rect::from_center_size(img_rect.center(), sz * sc);
                                            ui.painter().image(
                                                t.id(),
                                                draw_r,
                                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                                Color32::WHITE,
                                            );
                                        }
                                        if vf_count > 0 {
                                            let badge = Rect::from_min_size(
                                                Pos2::new(
                                                    img_rect.right() - 28.0,
                                                    img_rect.top() + 4.0,
                                                ),
                                                Vec2::new(24.0, 16.0),
                                            );
                                            ui.painter().rect_filled(badge, 3.0, ACCENT);
                                            ui.painter().text(
                                                badge.center(),
                                                egui::Align2::CENTER_CENTER,
                                                format!("{vf_count}"),
                                                egui::FontId::proportional(11.0),
                                                BG_BASE,
                                            );
                                        }
                                        if is_best_burst {
                                            let bb = Rect::from_min_size(
                                                Pos2::new(
                                                    img_rect.left() + 4.0,
                                                    img_rect.top() + 4.0,
                                                ),
                                                Vec2::new(56.0, 16.0),
                                            );
                                            ui.painter().rect_filled(
                                                bb,
                                                3.0,
                                                Color32::from_rgb(0x4d, 0xb8, 0x76),
                                            );
                                            ui.painter().text(
                                                bb.center(),
                                                egui::Align2::CENTER_CENTER,
                                                self.lang.t("★最鮮鋭", "★Best"),
                                                egui::FontId::proportional(10.0),
                                                BG_BASE,
                                            );
                                        }
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(fname)
                                                    .color(if is_active { ACCENT } else { TEXT })
                                                    .small(),
                                            )
                                            .truncate(),
                                        );
                                        ui.horizontal(|ui| {
                                            let (st_lbl, st_fg) = match st {
                                                CullStatus::Pick => (
                                                    self.lang.t("選", "S"),
                                                    Color32::from_rgb(0x4d, 0xb8, 0x76),
                                                ),
                                                CullStatus::Reject => (
                                                    self.lang.t("非", "X"),
                                                    Color32::from_rgb(0xc9, 0x5a, 0x5a),
                                                ),
                                                CullStatus::Unrated => {
                                                    (self.lang.t("−", "-"), TEXT_MUTED)
                                                }
                                            };
                                            ui.label(
                                                RichText::new(st_lbl).color(st_fg).small().strong(),
                                            );
                                            if let Some(sh) = sharp {
                                                ui.label(
                                                    RichText::new(format!(
                                                        "{} {sh}",
                                                        self.lang.t("鮮", "S")
                                                    ))
                                                    .color(TEXT_MUTED)
                                                    .small(),
                                                );
                                            }
                                            if let Some(ref pr) = pred {
                                                let pct = (pr.pick_prob * 100.0).round() as u8;
                                                let col = if pr.pick_prob >= 0.72 {
                                                    Color32::from_rgb(0x4d, 0xb8, 0x76)
                                                } else if pr.pick_prob <= 0.28 {
                                                    Color32::from_rgb(0xe0, 0x6b, 0x6b)
                                                } else {
                                                    TEXT_MUTED
                                                };
                                                ui.label(
                                                    RichText::new(format!("AI {pct}%"))
                                                        .color(col)
                                                        .small()
                                                        .strong(),
                                                );
                                            }
                                        });
                                        resp
                                    })
                                    .inner
                                })
                                .inner;

                            if card_resp.double_clicked() {
                                *open_loupe_out = Some(path.clone());
                            } else if card_resp.clicked() {
                                let mods = ctx.input(|i| i.modifiers);
                                if mods.shift {
                                    if let Some(ref anc) = *anchor {
                                        if let (Some(a), Some(b)) = (
                                            vis.iter().position(|x| x == anc),
                                            vis.iter().position(|x| x == path),
                                        ) {
                                            let (lo, hi) = (a.min(b), a.max(b));
                                            sel_set.extend(vis[lo..=hi].iter().cloned());
                                        }
                                    } else {
                                        sel_set.insert(path.clone());
                                        *anchor = Some(path.clone());
                                    }
                                } else if mods.ctrl || mods.command {
                                    if !sel_set.remove(path) {
                                        sel_set.insert(path.clone());
                                    }
                                    *anchor = Some(path.clone());
                                } else {
                                    sel_set.clear();
                                    sel_set.insert(path.clone());
                                    *anchor = Some(path.clone());
                                }
                                *active_slot = Some(path.clone());
                            }
                            ui.add_space(gap);
                        }
                    });
                    ui.add_space(gap);
                }
            };

        egui::ScrollArea::vertical()
            .id_salt("cull_grid_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_space(6.0);
                if self.cull_burst_group_on {
                    for (gi, (gp, best_p)) in burst_sections.iter().enumerate() {
                        let best_name = best_p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                        egui::Frame::NONE
                            .fill(Color32::from_rgb(0x1f, 0x1d, 0x16))
                            .stroke(Stroke::new(1.0_f32, ACCENT))
                            .corner_radius(4.0)
                            .inner_margin(6.0)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(if en {
                                            format!(
                                                "Burst Group #{} ({} shots) — Sharpest: {best_name}",
                                                gi + 1,
                                                gp.len()
                                            )
                                        } else {
                                            format!(
                                                "連写グループ #{} ({}枚) — 最鮮鋭: {best_name}",
                                                gi + 1,
                                                gp.len()
                                            )
                                        })
                                        .color(ACCENT)
                                        .small()
                                        .strong(),
                                    );
                                    if ui
                                        .small_button(
                                            self.lang.t("この連写を並列比較", "Compare Burst"),
                                        )
                                        .clicked()
                                    {
                                        compare_req = Some(gp.iter().take(4).cloned().collect());
                                    }
                                });
                                ui.add_space(4.0);
                                render_card_rows(
                                    ui,
                                    gp,
                                    &mut self.cull_selected,
                                    &mut self.cull_select_anchor,
                                    &mut self.cull_active_path,
                                    &mut open_loupe,
                                );
                            });
                        ui.add_space(8.0);
                    }
                    if !solo_paths.is_empty() {
                        if !burst_sections.is_empty() {
                            ui.horizontal(|ui| {
                                ui.add_space(6.0);
                                ui.label(
                                    RichText::new(format!(
                                        "{} ({})",
                                        self.lang.t("単独写真", "Other Shots"),
                                        solo_paths.len()
                                    ))
                                    .color(TEXT_MUTED)
                                    .small(),
                                );
                            });
                        }
                        render_card_rows(
                            ui,
                            &solo_paths,
                            &mut self.cull_selected,
                            &mut self.cull_select_anchor,
                            &mut self.cull_active_path,
                            &mut open_loupe,
                        );
                    }
                } else {
                    render_card_rows(
                        ui,
                        vis,
                        &mut self.cull_selected,
                        &mut self.cull_select_anchor,
                        &mut self.cull_active_path,
                        &mut open_loupe,
                    );
                }
            });

        if let Some(cmp_list) = compare_req {
            let explicit = if cmp_list.is_empty() {
                None
            } else {
                Some(cmp_list)
            };
            self.open_cull_compare(vis, explicit);
        }
        if let Some(target) = open_loupe {
            self.cull_grid_mode = false;
            self.switch_cull_to(target, ctx);
        }
        if let Some(st) = bulk_status {
            let targets: Vec<PathBuf> = if !self.cull_selected.is_empty() {
                self.cull_selected.iter().cloned().collect()
            } else {
                vec![active.to_path_buf()]
            };
            let mut changed = 0usize;
            for tp in &targets {
                if self.set_active_status(tp, st) {
                    changed += 1;
                }
            }
            if changed > 0 {
                self.mark_cull_dirty();
            }
            self.status_msg = format!(
                "{}: {} ({}枚)",
                self.lang.t("一括選別", "Bulk rated"),
                st.label(en),
                targets.len()
            );
        }
        if let Some((fid, is_add)) = bulk_folder {
            let targets: Vec<PathBuf> = if !self.cull_selected.is_empty() {
                self.cull_selected.iter().cloned().collect()
            } else {
                vec![active.to_path_buf()]
            };
            let fname = self
                .cull_catalog
                .folder(&fid)
                .map(|f| f.name.clone())
                .unwrap_or_default();
            let mut changed = 0usize;
            for tp in &targets {
                let ok = if is_add {
                    self.cull_catalog.add_to_folder(&fid, tp)
                } else {
                    self.cull_catalog.remove_from_folder(&fid, tp)
                };
                if ok {
                    changed += 1;
                }
            }
            if changed > 0 {
                self.mark_cull_dirty();
            }
            self.status_msg = if is_add {
                format!(
                    "{}: [{fname}] +{changed}枚",
                    self.lang.t("仮想フォルダに追加", "Added to virtual folder")
                )
            } else {
                format!(
                    "{}: [{fname}] -{changed}枚",
                    self.lang
                        .t("仮想フォルダから除外", "Removed from virtual folder")
                )
            };
        }
        if do_train {
            self.train_cull_ai_from_current();
        }
        if do_suggest {
            self.apply_cull_ai_suggestions_unrated_only();
        }
    }

    fn ui_cull_view(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let en = self.lang == Lang::En;
        let vis = self.visible_cull_paths();
        let cur = self
            .cull_active_path
            .clone()
            .filter(|p| vis.iter().any(|v| v == p))
            .or_else(|| vis.first().cloned());
        if self.cull_active_path != cur {
            self.cull_active_path = cur.clone();
        }
        // Active virtual-folder breadcrumb bar (always visible when inside a virtual folder)
        if let Some(ref fid) = self.active_folder_id.clone() {
            let vname = self
                .cull_catalog
                .folder(fid)
                .map(|f| f.name.clone())
                .unwrap_or_default();
            let slot_lbl = self
                .cull_catalog
                .folders
                .iter()
                .position(|f| &f.id == fid)
                .filter(|&i| i < 9)
                .map(|i| format!("[{}] ", i + 1))
                .unwrap_or_default();
            let parent_lbl = self.parent_folder_label();
            let mut go_back = false;
            egui::Frame::NONE
                .fill(Color32::from_rgb(0x2a, 0x25, 0x18))
                .inner_margin(egui::Margin::symmetric(12, 6))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(match &parent_lbl {
                                        Some(p) => format!("← {p}"),
                                        None => self.lang.t("← 戻る", "← Back").to_string(),
                                    })
                                    .color(BG_BASE)
                                    .small()
                                    .strong(),
                                )
                                .fill(ACCENT),
                            )
                            .on_hover_text(self.lang.t("元のフォルダへ戻る [Esc]", "Return [Esc]"))
                            .clicked()
                        {
                            go_back = true;
                        }
                        let counts = self.active_counts();
                        ui.label(
                            RichText::new(format!(
                                "{slot_lbl}{vname} ({}/{})",
                                counts.pick, counts.total
                            ))
                            .color(ACCENT)
                            .small()
                            .strong(),
                        );
                    });
                });
            if go_back {
                self.close_virtual_folder(ctx);
                return;
            }
        }

        let Some(active) = cur else {
            ui.vertical_centered(|ui| {
                ui.add_space(120.0);
                ui.label(
                    RichText::new(self.lang.t("写真がありません", "No photos"))
                        .color(TEXT_MUTED)
                        .size(16.0),
                );
                if self.cull_filter != CullFilter::All {
                    ui.add_space(12.0);
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(self.lang.t("← 戻る", "← Back"))
                                    .color(BG_BASE)
                                    .strong(),
                            )
                            .fill(ACCENT),
                        )
                        .clicked()
                    {
                        self.close_virtual_folder(ctx);
                    }
                }
            });
            return;
        };

        let idx = vis.iter().position(|p| p == &active).unwrap_or(0);
        let st = self.active_status_of(&active);
        let hit = self.cull_cache.request(ctx, &vis, &active);
        let it_ref = self.items.iter().find(|x| x.path == active);
        let ts_label = it_ref
            .map(|x| format_timestamp_label(x.capture_ts, x.ts_is_exif, x.ts_offset_secs))
            .unwrap_or_default();
        let thumb_fallback = it_ref.and_then(|x| x.texture.clone());
        let active_pred = if self.cull_ai_show_scores && self.cull_ai.is_mature() {
            it_ref
                .and_then(|x| x.cull_features)
                .and_then(|f| self.cull_ai.predict(f))
        } else {
            None
        };
        let missing = !active.exists();
        let fname = active.file_name().and_then(|s| s.to_str()).unwrap_or("");

        // Top HUD bar
        egui::Frame::NONE
            .fill(BG_PANEL)
            .inner_margin(egui::Margin::symmetric(12, 6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("{} / {}", idx + 1, vis.len()))
                            .color(ACCENT)
                            .strong(),
                    );
                    ui.label(RichText::new(fname).color(TEXT).strong());
                    if !ts_label.is_empty() {
                        ui.label(RichText::new(ts_label).color(TEXT_MUTED).small());
                    }
                    let (st_col, st_fg) = match st {
                        CullStatus::Pick => (Color32::from_rgb(0x4d, 0xb8, 0x76), BG_BASE),
                        CullStatus::Reject => (Color32::from_rgb(0xc9, 0x5a, 0x5a), TEXT),
                        CullStatus::Unrated => (BG_WIDGET, TEXT_MUTED),
                    };
                    egui::Frame::NONE
                        .fill(st_col)
                        .corner_radius(3.0)
                        .inner_margin(egui::Margin::symmetric(6, 2))
                        .show(ui, |ui| {
                            ui.label(RichText::new(st.label(en)).color(st_fg).small().strong());
                        });
                    if missing {
                        ui.label(
                            RichText::new(
                                self.lang
                                    .t("⚠ 元ファイルが見つかりません", "⚠ Original file missing"),
                            )
                            .color(Color32::from_rgb(0xe0, 0x6b, 0x6b))
                            .small(),
                        );
                    }
                    if let Some(ref pr) = active_pred {
                        let pct = (pr.pick_prob * 100.0).round() as u8;
                        let col = if pr.pick_prob >= 0.72 {
                            Color32::from_rgb(0x4d, 0xb8, 0x76)
                        } else if pr.pick_prob <= 0.28 {
                            Color32::from_rgb(0xe0, 0x6b, 0x6b)
                        } else {
                            TEXT_MUTED
                        };
                        ui.label(
                            RichText::new(format!("AI {pct}% ({})", pr.reason_label(en)))
                                .color(col)
                                .small()
                                .strong(),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let cmp_lbl = format!(
                            "{} [{}]",
                            self.lang.t("並列比較", "Compare"),
                            self.keymap.primary_label(KeyAction::CullCompareToggle)
                        );
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(cmp_lbl)
                                        .color(if self.cull_compare_mode {
                                            BG_BASE
                                        } else {
                                            TEXT
                                        })
                                        .small(),
                                )
                                .fill(if self.cull_compare_mode {
                                    ACCENT
                                } else {
                                    BG_WIDGET
                                }),
                            )
                            .clicked()
                        {
                            if self.cull_compare_mode {
                                self.cull_compare_mode = false;
                            } else {
                                self.open_cull_compare(&vis, None);
                            }
                        }
                        let grid_lbl = format!(
                            "{} [{}]",
                            if self.cull_grid_mode && !self.cull_compare_mode {
                                self.lang.t("1枚表示", "Loupe")
                            } else {
                                self.lang.t("グリッド", "Grid")
                            },
                            self.keymap.primary_label(KeyAction::CullGridToggle)
                        );
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(grid_lbl)
                                        .color(if self.cull_grid_mode && !self.cull_compare_mode {
                                            BG_BASE
                                        } else {
                                            TEXT
                                        })
                                        .small(),
                                )
                                .fill(
                                    if self.cull_grid_mode && !self.cull_compare_mode {
                                        ACCENT
                                    } else {
                                        BG_WIDGET
                                    },
                                ),
                            )
                            .clicked()
                        {
                            self.cull_compare_mode = false;
                            self.cull_grid_mode = !self.cull_grid_mode;
                        }
                        ui.label(
                            RichText::new(format!("{:.1} ms", self.cull_cache.last_switch_ms))
                                .color(if self.cull_cache.last_switch_ms < 10.0 {
                                    ACCENT
                                } else {
                                    TEXT_MUTED
                                })
                                .small(),
                        );
                    });
                });
            });

        if self.cull_compare_mode {
            self.ui_cull_compare_view(ui, ctx, &vis);
            return;
        }
        if self.cull_grid_mode {
            self.ui_cull_grid_view(ui, ctx, &vis, &active);
            return;
        }

        // Reserve bottom space for tactile action bar + filmstrip
        let bottom_reserve = 136.0;
        let avail_h = (ui.available_height() - bottom_reserve).max(160.0);
        let (canvas_rect, _) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), avail_h), Sense::hover());
        let border_c = match st {
            CullStatus::Pick => Color32::from_rgb(0x4d, 0xb8, 0x76),
            CullStatus::Reject => Color32::from_rgb(0xc9, 0x5a, 0x5a),
            CullStatus::Unrated => BORDER,
        };
        let painter = ui.painter_at(canvas_rect);
        painter.rect_filled(canvas_rect, 0.0, BG_BASE);
        let inner = canvas_rect.shrink(6.0);
        painter.rect_stroke(
            inner,
            4.0,
            Stroke::new(2.0_f32, border_c),
            egui::StrokeKind::Inside,
        );

        let tex_opt: Option<(TextureHandle, bool)> = match hit {
            PreviewHit::Gpu(t, _) | PreviewHit::Ram(t) => Some((t, false)),
            PreviewHit::Pending => thumb_fallback.map(|t| (t, true)),
        };

        if let Some((tex, is_thumb)) = tex_opt {
            let sz = tex.size_vec2();
            let draw_sz = if self.cull_zoom_100 {
                sz
            } else {
                let sc = ((inner.width() - 16.0).max(32.0) / sz.x.max(1.0))
                    .min((inner.height() - 16.0).max(32.0) / sz.y.max(1.0));
                sz * sc
            };
            let img_rect = Rect::from_center_size(inner.center(), draw_sz);
            painter.image(
                tex.id(),
                img_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
            if is_thumb {
                painter.text(
                    Pos2::new(inner.right() - 12.0, inner.top() + 18.0),
                    egui::Align2::RIGHT_CENTER,
                    self.lang.t("高速プレビュー展開中...", "Loading preview..."),
                    egui::FontId::proportional(13.0),
                    ACCENT,
                );
            }
        } else if self.cull_cache.is_failed(&active) {
            painter.text(
                inner.center(),
                egui::Align2::CENTER_CENTER,
                self.lang
                    .t("画像を読み込めませんでした", "Failed to decode preview"),
                egui::FontId::proportional(15.0),
                Color32::from_rgb(0xe0, 0x6b, 0x6b),
            );
        } else {
            painter.text(
                inner.center(),
                egui::Align2::CENTER_CENTER,
                self.lang.t("読込中...", "Loading..."),
                egui::FontId::proportional(15.0),
                TEXT_MUTED,
            );
        }

        // Action bar (buttons + auto-advance + 1-9 folder chips)
        let mut pending_rate: Option<CullStatus> = None;
        let mut pending_nav: isize = 0;
        egui::Frame::NONE
            .fill(BG_PANEL)
            .inner_margin(egui::Margin::symmetric(12, 6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .button(format!(
                            "◀ {} [{}]",
                            self.lang.t("前へ", "Prev"),
                            self.keymap.primary_label(KeyAction::CullPrev)
                        ))
                        .clicked()
                    {
                        pending_nav = -1;
                    }
                    let pick_on = st == CullStatus::Pick;
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(format!(
                                    "{} [{}]",
                                    self.lang.t("選択", "Sel"),
                                    self.keymap.primary_label(KeyAction::CullPick)
                                ))
                                .color(if pick_on { BG_BASE } else { TEXT })
                                .strong(),
                            )
                            .fill(if pick_on {
                                Color32::from_rgb(0x4d, 0xb8, 0x76)
                            } else {
                                BG_WIDGET
                            })
                            .min_size(Vec2::new(112.0, 30.0)),
                        )
                        .clicked()
                    {
                        pending_rate = Some(CullStatus::Pick);
                    }
                    let un_on = st == CullStatus::Unrated;
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(format!(
                                    "{} [{}]",
                                    self.lang.t("非選択", "None"),
                                    self.keymap.primary_label(KeyAction::CullUnrated)
                                ))
                                .color(if un_on {
                                    BG_BASE
                                } else {
                                    TEXT
                                }),
                            )
                            .fill(if un_on { TEXT_MUTED } else { BG_WIDGET })
                            .min_size(Vec2::new(96.0, 30.0)),
                        )
                        .clicked()
                    {
                        pending_rate = Some(CullStatus::Unrated);
                    }
                    let rej_on = st == CullStatus::Reject;
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(format!(
                                    "{} [{}]",
                                    self.lang.t("非採用", "Rej"),
                                    self.keymap.primary_label(KeyAction::CullReject)
                                ))
                                .color(if rej_on { BG_BASE } else { TEXT })
                                .strong(),
                            )
                            .fill(if rej_on {
                                Color32::from_rgb(0xc9, 0x5a, 0x5a)
                            } else {
                                BG_WIDGET
                            })
                            .min_size(Vec2::new(112.0, 30.0)),
                        )
                        .clicked()
                    {
                        pending_rate = Some(CullStatus::Reject);
                    }
                    if ui
                        .button(format!(
                            "{} [{}] ▶",
                            self.lang.t("次へ", "Next"),
                            self.keymap.primary_label(KeyAction::CullNext)
                        ))
                        .clicked()
                    {
                        pending_nav = 1;
                    }
                    ui.separator();
                    let prev_auto = self.cull_catalog.auto_advance;
                    ui.checkbox(
                        &mut self.cull_catalog.auto_advance,
                        format!(
                            "{} [{}]",
                            self.lang.t("自動送り", "Auto Next"),
                            self.keymap.primary_label(KeyAction::CullAutoAdvance)
                        ),
                    );
                    if self.cull_catalog.auto_advance != prev_auto {
                        self.mark_cull_dirty();
                    }
                    let z_key = self.keymap.primary_label(KeyAction::CullZoomToggle);
                    if ui
                        .button(if self.cull_zoom_100 {
                            format!("{} [{z_key}]", self.lang.t("全体", "Fit"))
                        } else {
                            format!("100% [{z_key}]")
                        })
                        .clicked()
                    {
                        self.cull_zoom_100 = !self.cull_zoom_100;
                    }
                });

                // Redundant bottom folder strip removed (folder selection controls per-folder 選択/非選択/非採用).
            });

        // Compact windowed filmstrip around active index (fast even for 2,000+ photos)
        let start = idx.saturating_sub(14);
        let end = (idx + 15).min(vis.len());
        let mut jump_to: Option<PathBuf> = None;
        egui::ScrollArea::horizontal()
            .id_salt("cull_filmstrip")
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    for vp in &vis[start..end] {
                        let is_cur = vp == &active;
                        let vst = self.active_status_of(vp);
                        let ReadyDot { col } =
                            ReadyDot::from_state(self.cull_cache.is_ready(vp), vst);
                        let frame = egui::Frame::NONE
                            .fill(if is_cur {
                                Color32::from_rgb(0x2d, 0x29, 0x1e)
                            } else {
                                BG_WIDGET
                            })
                            .stroke(Stroke::new(if is_cur { 2.0_f32 } else { 1.0_f32 }, col))
                            .corner_radius(3.0)
                            .inner_margin(3.0);
                        frame.show(ui, |ui| {
                            if let Some(tex) = self
                                .items
                                .iter()
                                .find(|x| &x.path == vp)
                                .and_then(|x| x.texture.as_ref())
                            {
                                let sz = tex.size_vec2();
                                let sc = 48.0 / sz.x.max(sz.y).max(1.0);
                                if ui
                                    .add(egui::ImageButton::new((tex.id(), sz * sc)).frame(false))
                                    .clicked()
                                {
                                    jump_to = Some(vp.clone());
                                }
                            } else {
                                let label = vp
                                    .file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("…")
                                    .chars()
                                    .take(6)
                                    .collect::<String>();
                                if ui.button(RichText::new(label).small()).clicked() {
                                    jump_to = Some(vp.clone());
                                }
                            }
                        });
                    }
                });
            });

        if let Some(st_new) = pending_rate {
            self.apply_cull_status(st_new, ctx);
        } else if pending_nav != 0 {
            self.nav_cull(pending_nav, ctx);
        } else if let Some(p) = jump_to {
            self.switch_cull_to(p, ctx);
        }
    }

    fn ui_layers_section(&mut self, ui: &mut egui::Ui) {
        ui.label(
            RichText::new(self.lang.t("レイヤー", "Layers"))
                .strong()
                .color(TEXT),
        );
        egui::Frame::NONE
            .fill(Color32::from_rgb(0x11, 0x13, 0x17))
            .stroke(Stroke::new(1.0_f32, BORDER))
            .corner_radius(4.0)
            .inner_margin(6.0)
            .show(ui, |ui| {
                ui.set_min_height(92.0);
                let mut select_idx = None;
                let mut toggle_vis = None;
                for (i, l) in self.doc.layers.iter().enumerate() {
                    let active = i == self.doc.active_layer;
                    ui.horizontal(|ui| {
                        let vis_txt = if l.visible { "✓" } else { "·" };
                        if ui.small_button(vis_txt).clicked() {
                            toggle_vis = Some(i);
                        }
                        let lbl = if l.mask.is_some() {
                            format!("{} [M]", l.name)
                        } else {
                            l.name.clone()
                        };
                        let lbl_rt = RichText::new(lbl).color(if active { ACCENT } else { TEXT });
                        if ui.selectable_label(active, lbl_rt).clicked() {
                            select_idx = Some(i);
                        }
                    });
                }
                if let Some(i) = select_idx {
                    self.doc.active_layer = i;
                }
                if let Some(i) = toggle_vis {
                    self.doc.layers[i].visible = !self.doc.layers[i].visible;
                    self.doc.invalidate_composite();
                }
            });

        ui.horizontal_wrapped(|ui| {
            if ui.small_button(self.lang.t("+ 追加", "+ Add")).clicked()
                && !self.doc.layers.is_empty()
            {
                self.doc.push_undo();
                let (w, h) = self.doc.base_size;
                let n = self.doc.layers.len() + 1;
                self.doc.layers.insert(
                    0,
                    Layer::new(
                        format!("{} {n}", self.lang.t("レイヤー", "Layer")),
                        RgbaImage::new(w, h),
                    ),
                );
                self.doc.active_layer = 0;
                self.doc.invalidate_composite();
            }
            if ui.small_button(self.lang.t("- 削除", "- Del")).clicked() {
                delete_active_layer(&mut self.doc);
            }
            if ui.small_button("↑").clicked() {
                move_active_layer_up(&mut self.doc);
            }
            if ui.small_button("↓").clicked() {
                move_active_layer_down(&mut self.doc);
            }
            if ui.small_button(self.lang.t("複製", "Dup")).clicked() {
                duplicate_active_layer(&mut self.doc);
            }
            if ui.small_button(self.lang.t("下統合", "Merge")).clicked() {
                merge_down_active_layer(&mut self.doc);
            }
            if ui.small_button(self.lang.t("全統合", "Flatten")).clicked() {
                flatten_doc(&mut self.doc);
            }
        });

        let mut changed_blend = false;
        if let Some(l) = self.doc.active_layer_mut() {
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("blend_mode_cb")
                    .selected_text(l.blend_mode.label(self.lang == Lang::En))
                    .width(105.0)
                    .show_ui(ui, |ui| {
                        for m in BlendMode::ALL {
                            if ui
                                .selectable_value(
                                    &mut l.blend_mode,
                                    m,
                                    m.label(self.lang == Lang::En),
                                )
                                .changed()
                            {
                                changed_blend = true;
                            }
                        }
                    });
                let mut pct = (l.opacity * 100.0).round() as i32;
                let s = ui.add(egui::Slider::new(&mut pct, 0..=100).suffix("%"));
                if s.changed() {
                    l.opacity = pct as f32 / 100.0;
                    changed_blend = true;
                }
            });
        }
        if changed_blend {
            self.mark_active_dirty();
        }
        ui.horizontal(|ui| {
            ui.checkbox(
                &mut self.display_mask,
                self.lang.t("マスク表示", "Show Mask"),
            );
            if ui.small_button(self.lang.t("マスク白", "Mask W")).clicked() {
                self.active_tool = ActiveTool::MaskPaintWhite;
            }
            if ui.small_button(self.lang.t("マスク黒", "Mask B")).clicked() {
                self.active_tool = ActiveTool::MaskPaintBlack;
            }
            if ui
                .small_button(self.lang.t("マスク解除", "Clear Mask"))
                .clicked()
            {
                if let Some(l) = self.doc.active_layer_mut() {
                    l.set_mask(None);
                }
                self.doc.invalidate_composite();
            }
        });
    }

    fn ui_magnifier(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let Some(ref preview) = self.last_preview_rgba else {
            return;
        };
        let Some([hx, hy]) = self.hover_img_px else {
            ui.label(
                RichText::new("画像上を動かしてWB位置を確認")
                    .color(TEXT_MUTED)
                    .small(),
            );
            return;
        };
        let key = (hx.round() as i32, hy.round() as i32, self.doc.composite_rev);
        if self.magnifier_key != key || self.magnifier_tex.is_none() {
            let half = 15i32;
            let (w, h) = (preview.width() as i32, preview.height() as i32);
            let mut crop = RgbaImage::new((half * 2) as u32, (half * 2) as u32);
            for dy in -half..half {
                for dx in -half..half {
                    let sx = (key.0 + dx).clamp(0, w - 1) as u32;
                    let sy = (key.1 + dy).clamp(0, h - 1) as u32;
                    crop.put_pixel(
                        (dx + half) as u32,
                        (dy + half) as u32,
                        *preview.get_pixel(sx, sy),
                    );
                }
            }
            let ci = ColorImage::from_rgba_unmultiplied(
                [crop.width() as usize, crop.height() as usize],
                crop.as_raw(),
            );
            self.magnifier_tex = Some(ctx.load_texture("wb_mag", ci, TextureOptions::NEAREST));
            self.magnifier_key = key;
        }
        if let Some(ref tex) = self.magnifier_tex {
            ui.centered_and_justified(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(120.0), Sense::hover());
                let p = ui.painter_at(rect);
                p.image(
                    tex.id(),
                    rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
                let c = rect.center();
                let st = Stroke::new(1.2_f32, ACCENT);
                p.line_segment(
                    [Pos2::new(c.x, rect.top()), Pos2::new(c.x, rect.bottom())],
                    st,
                );
                p.line_segment(
                    [Pos2::new(rect.left(), c.y), Pos2::new(rect.right(), c.y)],
                    st,
                );
                p.rect_stroke(
                    rect,
                    3.0,
                    Stroke::new(1.0_f32, BORDER),
                    egui::StrokeKind::Inside,
                );
            });
        }
    }

    fn ui_basic_tab(&mut self, ui: &mut egui::Ui) {
        if self.doc.layers.is_empty() {
            ui.label(RichText::new("画像を読み込んでください").color(TEXT_MUTED));
            return;
        }
        let mut dirty = false;
        let mut clear_wb_gains = false;
        let mut any_drag_start = false;
        let mut any_drag_stop = false;

        let Some(active_layer) = self.doc.active_layer_ref() else {
            return;
        };
        let mut adj = active_layer.adjustments.clone();

        let en = self.lang == Lang::En;
        // 1-click Film / Color Presets
        ui.label(
            RichText::new(self.lang.t("プリセット", "Presets"))
                .color(TEXT_MUTED)
                .small(),
        );
        let mut clicked_preset = None;
        ui.horizontal_wrapped(|ui| {
            for p in ColorPreset::ALL {
                let on = self.active_preset == p;
                let btn = egui::Button::new(
                    RichText::new(p.label(en))
                        .color(if on { BG_BASE } else { TEXT })
                        .small(),
                )
                .fill(if on { ACCENT } else { BG_WIDGET });
                if ui.add(btn).clicked() {
                    clicked_preset = Some(p);
                }
            }
        });
        if let Some(p) = clicked_preset {
            self.apply_preset(p);
            return;
        }
        ui.separator();

        macro_rules! slider_row {
            ($label:expr, $val:expr, $default:expr, $range:expr, $suffix:expr, $speed:expr) => {{
                ui.horizontal(|ui| {
                    let lbl_r =
                        ui.add_sized([74.0, 20.0], egui::Label::new($label).sense(Sense::click()));
                    let mut reset = false;
                    if lbl_r.double_clicked() {
                        *$val = $default;
                        reset = true;
                        dirty = true;
                    }
                    let s = ui.add(egui::Slider::new($val, $range).show_value(false));
                    let d = ui.add(
                        egui::DragValue::new($val)
                            .range($range)
                            .speed($speed)
                            .suffix($suffix),
                    );
                    if s.drag_started() || d.drag_started() {
                        any_drag_start = true;
                    }
                    if s.drag_stopped() || d.drag_stopped() {
                        any_drag_stop = true;
                    }
                    if reset || s.changed() || d.changed() {
                        dirty = true;
                        true
                    } else {
                        false
                    }
                })
                .inner
            }};
        }

        let mut ev = adj.exposure;
        if slider_row!(
            self.lang.t("露光量", "Exposure"),
            &mut ev,
            0.0_f32,
            -3.0..=3.0,
            " EV",
            0.02
        ) {
            adj.exposure = ev;
        }
        let mut br = (adj.brightness - 1.0) * 100.0;
        if slider_row!(
            self.lang.t("明るさ", "Brightness"),
            &mut br,
            0.0_f32,
            -100.0..=100.0,
            "",
            1.0
        ) {
            adj.brightness = 1.0 + br / 100.0;
        }
        let mut co = (adj.contrast - 1.0) * 100.0;
        if slider_row!(
            self.lang.t("コントラスト", "Contrast"),
            &mut co,
            0.0_f32,
            -100.0..=100.0,
            "",
            1.0
        ) {
            adj.contrast = 1.0 + co / 100.0;
        }
        let mut sa = adj.saturation * 100.0;
        if slider_row!(
            self.lang.t("彩度", "Saturation"),
            &mut sa,
            100.0_f32,
            0.0..=200.0,
            "",
            1.0
        ) {
            adj.saturation = sa / 100.0;
        }
        let mut sh = adj.shadows;
        if slider_row!(
            self.lang.t("シャドウ", "Shadows"),
            &mut sh,
            0,
            -100..=100,
            "",
            1.0
        ) {
            adj.shadows = sh;
        }
        let mut hi = adj.highlights;
        if slider_row!(
            self.lang.t("ハイライト", "Highlights"),
            &mut hi,
            0,
            -100..=100,
            "",
            1.0
        ) {
            adj.highlights = hi;
        }
        let mut te = adj.temperature;
        if slider_row!(
            self.lang.t("色温度", "Temp"),
            &mut te,
            0,
            -100..=100,
            "",
            1.0
        ) {
            adj.temperature = te;
            clear_wb_gains = true;
        }
        let mut kelvin = temp_to_kelvin(adj.temperature);
        ui.horizontal(|ui| {
            let lbl_resp = ui.add(
                egui::Label::new(
                    RichText::new(self.lang.t("色温度(K)", "Temp (K)"))
                        .color(TEXT_MUTED)
                        .small(),
                )
                .sense(Sense::click()),
            );
            if lbl_resp
                .on_hover_text(self.lang.t(
                    "ダブルクリックで 6500K にリセット（相対推定値）",
                    "Double-click to reset to 6500K (estimated)",
                ))
                .double_clicked()
            {
                adj.temperature = 0;
                clear_wb_gains = true;
                dirty = true;
                kelvin = 6500;
            }
            let dv = ui.add(
                egui::DragValue::new(&mut kelvin)
                    .range(3000..=10000)
                    .speed(35.0)
                    .suffix(" K"),
            );
            if dv.drag_started() {
                any_drag_start = true;
            }
            if dv.changed() {
                let nt = kelvin_to_temp(kelvin);
                if nt != adj.temperature || adj.wb_gains.is_some() {
                    adj.temperature = nt;
                    clear_wb_gains = true;
                    dirty = true;
                }
            }
            if dv.drag_stopped() {
                any_drag_stop = true;
            }
            for (pk, tip_ja, tip_en) in [
                (3200, "電球 (3200K)", "Tungsten (3200K)"),
                (5500, "太陽光 (5500K)", "Daylight (5500K)"),
                (6500, "標準 (6500K)", "Standard (6500K)"),
            ] {
                let active = (temp_to_kelvin(adj.temperature) - pk).abs() <= 35;
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(format!("{pk}"))
                                .color(if active { BG_BASE } else { TEXT_MUTED })
                                .small(),
                        )
                        .fill(if active { ACCENT } else { BG_WIDGET }),
                    )
                    .on_hover_text(self.lang.t(tip_ja, tip_en))
                    .clicked()
                {
                    if !self.slider_undo_pushed {
                        self.doc.push_undo();
                    }
                    adj.temperature = kelvin_to_temp(pk);
                    clear_wb_gains = true;
                    dirty = true;
                }
            }
        });
        let mut ti = adj.tint;
        if slider_row!(
            self.lang.t("色合い", "Tint"),
            &mut ti,
            0,
            -100..=100,
            "",
            1.0
        ) {
            adj.tint = ti;
            clear_wb_gains = true;
        }
        let mut sp = adj.sharpness * 100.0;
        if slider_row!(
            self.lang.t("シャープ", "Sharpness"),
            &mut sp,
            100.0_f32,
            0.0..=300.0,
            "",
            1.0
        ) {
            adj.sharpness = sp / 100.0;
        }
        let mut bl = adj.blur;
        if slider_row!(
            self.lang.t("ぼかし", "Blur"),
            &mut bl,
            0.0_f32,
            0.0..=15.0,
            " px",
            0.1
        ) {
            adj.blur = bl;
        }
        let mut vi = adj.vignette;
        if slider_row!(
            self.lang.t("ビネット", "Vignette"),
            &mut vi,
            0,
            -100..=100,
            "",
            1.0
        ) {
            adj.vignette = vi;
        }

        if ui
            .checkbox(
                &mut adj.grayscale,
                self.lang.t("白黒 (モノクローム)", "Monochrome (B&W)"),
            )
            .changed()
        {
            dirty = true;
        }
        if clear_wb_gains {
            adj.wb_gains = None;
        }

        if any_drag_start && !self.slider_undo_pushed {
            self.doc.push_undo();
            self.slider_undo_pushed = true;
        }
        if any_drag_stop {
            self.slider_undo_pushed = false;
        }
        if dirty {
            if let Some(l) = self.doc.active_layer_mut() {
                l.adjustments = adj;
                l.bump_dirty();
            }
            self.doc.invalidate_composite();
        }

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui
                .button(self.lang.t("自動レベル", "Auto Levels"))
                .clicked()
            {
                if let Some(l) = self.doc.active_layer_ref() {
                    let (br, co, sh, hi) = compute_auto_levels(&l.preview_image);
                    self.doc.push_undo();
                    if let Some(l) = self.doc.active_layer_mut() {
                        l.adjustments.brightness = br;
                        l.adjustments.contrast = co;
                        l.adjustments.shadows = sh;
                        l.adjustments.highlights = hi;
                        l.bump_dirty();
                    }
                    self.doc.invalidate_composite();
                }
            }
            if ui.button(self.lang.t("全リセット", "Reset All")).clicked() {
                self.doc.push_undo();
                if let Some(l) = self.doc.active_layer_mut() {
                    l.adjustments = Adjustments::default();
                    l.bump_dirty();
                }
                self.doc.invalidate_composite();
            }
        });
        ui.horizontal(|ui| {
            if ui
                .button(
                    self.lang
                        .t("AI 自動編集（学習スタイル）", "AI Auto Edit (Style)"),
                )
                .clicked()
            {
                if let Some(l) = self.doc.active_layer_ref() {
                    let (pred, msg) = predict_user_style_lang(
                        &self.username,
                        &l.preview_image,
                        self.lang == Lang::En,
                    );
                    self.doc.push_undo();
                    if let Some(l) = self.doc.active_layer_mut() {
                        l.adjustments = pred;
                        l.bump_dirty();
                    }
                    self.doc.invalidate_composite();
                    self.status_msg = msg;
                }
            }
            if ui
                .button(self.lang.t("この編集を学習", "Learn Edit"))
                .clicked()
            {
                if let Some(l) = self.doc.active_layer_ref() {
                    if l.adjustments.is_noop() {
                        self.status_msg = self
                            .lang
                            .t(
                                "学習スキップ: 調整値が初期値のままです",
                                "Learn skipped: adjustments are at default",
                            )
                            .into();
                    } else {
                        match record_user_style_lang(
                            &self.username,
                            &l.preview_image,
                            self.last_preview_rgba.as_ref(),
                            &l.adjustments,
                            self.lang == Lang::En,
                        ) {
                            Ok((_, _, msg)) => self.status_msg = msg,
                            Err(e) => {
                                self.status_msg = format!(
                                    "{}: {e}",
                                    self.lang.t("学習保存エラー", "Style save error")
                                )
                            }
                        }
                    }
                }
            }
        });
        ui.horizontal(|ui| {
            if ui.button(self.lang.t("癖を書出", "Export Style")).clicked() {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter("JSON", &["json"])
                    .set_file_name(format!("{}_style.json", self.username))
                    .save_file()
                {
                    self.status_msg = match export_profile_json(&self.username, &p) {
                        Ok(n) => format!(
                            "{} ({n})",
                            self.lang.t("プロファイル書出完了", "Style exported")
                        ),
                        Err(e) => format!("Export error: {e}"),
                    };
                }
            }
            if ui.button(self.lang.t("癖を読込", "Import Style")).clicked() {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter("JSON", &["json"])
                    .pick_file()
                {
                    self.status_msg = match import_profile_json(&p, &self.username) {
                        Ok(n) => format!(
                            "{} ({n})",
                            self.lang.t("プロファイル読込完了", "Style imported")
                        ),
                        Err(e) => format!("Import error: {e}"),
                    };
                }
            }
            if ui.button(self.lang.t("一括自動", "Batch Auto")).clicked() && !self.items.is_empty()
            {
                if let Some(out_dir) = rfd::FileDialog::new().pick_folder() {
                    let mut ok_n = 0usize;
                    for item in self.items.iter().take(200) {
                        let fname = item
                            .path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("photo");
                        let dest = out_dir.join(format!("{fname}_focalraw.jpg"));
                        if let Ok(dec) = decode_image_with_note(&item.path, self.raw_mode) {
                            let mut tmp_doc = Document::default();
                            tmp_doc.layers.push(Layer::new("bg", dec.image.to_rgba8()));
                            tmp_doc.base_size = tmp_doc.layers[0].image.dimensions();
                            let (adj, _) = predict_user_style_lang(
                                &self.username,
                                &tmp_doc.layers[0].preview_image,
                                self.lang == Lang::En,
                            );
                            tmp_doc.layers[0].adjustments = adj;
                            tmp_doc.layers[0].bump_dirty();
                            tmp_doc.invalidate_composite();
                            if export_document_with_quality(&mut tmp_doc, &dest, self.jpeg_quality)
                                .is_ok()
                            {
                                ok_n += 1;
                            }
                        }
                    }
                    self.status_msg = format!(
                        "{}: {ok_n} {}",
                        self.lang.t("一括自動編集完了", "Batch auto-edit done"),
                        self.lang.t("枚", "files")
                    );
                }
            }
        });
        let (st_total, st_feat, st_mode) = profile_summary(&self.username);
        let st_label = match (self.lang, st_mode) {
            (Lang::En, "tone_ft_v3") => {
                format!("Style data: {st_total} (Scene+Tone FT: {st_feat} pairs)")
            }
            (Lang::En, "ridge_ft") => {
                format!("Style data: {st_total} (FT v2 active: {st_feat} pairs)")
            }
            (Lang::En, "mean") => {
                format!("Style data: {st_total} (mean mode: {st_feat}/5 pairs)")
            }
            (Lang::En, _) => "Style data: 0 (fallback: auto-levels)".into(),
            (Lang::Ja, "tone_ft_v3") => {
                format!("学習データ: {st_total}件（系統+明度分布FT有効: {st_feat}件）")
            }
            (Lang::Ja, "ridge_ft") => {
                format!("学習データ: {st_total}件（FT v2有効: 特徴ペア {st_feat}件）")
            }
            (Lang::Ja, "mean") => {
                format!("学習データ: {st_total}件（平均モード / 特徴ペア {st_feat}/5）")
            }
            (Lang::Ja, _) => "学習データ: 0件（未学習 → 自動レベル補正）".into(),
        };
        ui.label(RichText::new(st_label).size(11.0).color(TEXT_MUTED));
        ui.horizontal(|ui| {
            let wb_on = self.active_tool == ActiveTool::Dropper;
            let wb_btn = egui::Button::new(
                RichText::new(self.lang.t("WBスポイト", "WB Picker")).color(if wb_on {
                    BG_BASE
                } else {
                    TEXT
                }),
            )
            .fill(if wb_on { ACCENT } else { BG_WIDGET });
            if ui.add(wb_btn).clicked() {
                self.active_tool = if wb_on {
                    ActiveTool::None
                } else {
                    ActiveTool::Dropper
                };
                self.status_msg = if self.active_tool == ActiveTool::Dropper {
                    self.lang
                        .t(
                            "WBスポイト: 画像内の白〜グレーをクリック",
                            "WB Picker: click a white/gray reference area",
                        )
                        .into()
                } else {
                    self.lang.t("WBスポイト終了", "WB Picker closed").into()
                };
            }
            if ui.button(self.lang.t("自動WB", "Auto WB")).clicked() {
                if let Some(pt) = self
                    .doc
                    .active_layer_ref()
                    .and_then(|l| find_auto_wb_point(&l.preview_image))
                {
                    let _ = self.apply_wb_at(pt.0, pt.1);
                }
            }
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(self.lang.t("RAW表示:", "RAW Mode:"));
            let mut changed_raw = false;
            egui::ComboBox::from_id_salt("raw_mode_cb")
                .selected_text(self.raw_mode.label(self.lang == Lang::En))
                .show_ui(ui, |ui| {
                    for rm in RawMode::ALL {
                        if ui
                            .selectable_value(
                                &mut self.raw_mode,
                                rm,
                                rm.label(self.lang == Lang::En),
                            )
                            .changed()
                        {
                            changed_raw = true;
                        }
                    }
                });
            if changed_raw {
                self.save_prefs_now();
                if let Some(p) = self.doc.source_path.clone() {
                    self.load_image_path(Path::new(&p));
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label(self.lang.t("JPEG品質:", "JPEG Quality:"));
            if ui
                .add(egui::Slider::new(&mut self.jpeg_quality, 60..=100).suffix("%"))
                .changed()
            {
                self.save_prefs_now();
            }
        });
        ui.label(
            RichText::new("項目名をダブルクリックで個別リセット")
                .color(TEXT_MUTED)
                .small(),
        );
    }

    fn ui_tone_curve_tab(&mut self, ui: &mut egui::Ui) {
        let en = self.lang == Lang::En;
        let Some(l) = self.doc.active_layer_ref() else {
            ui.label(
                RichText::new(
                    self.lang
                        .t("画像を読み込んでください", "Open an image first"),
                )
                .color(TEXT_MUTED),
            );
            return;
        };
        let mut curves = l.adjustments.tone_curves.clone();
        let (changed, started) = tone_curve_widget(
            ui,
            &mut curves,
            &mut self.curve_channel,
            &mut self.curve_drag_idx,
            self.histogram.as_ref(),
            en,
        );
        if started {
            self.doc.push_undo();
        }
        if changed {
            if let Some(l) = self.doc.active_layer_mut() {
                l.adjustments.tone_curves = curves;
                l.bump_dirty();
            }
            self.doc.invalidate_composite();
        }
        ui.label(
            RichText::new(self.lang.t(
                "左クリック/ドラッグで点追加・移動、右クリックで削除",
                "Click/drag to add or move points; right-click to remove",
            ))
            .color(TEXT_MUTED)
            .small(),
        );
    }

    fn ui_tools_tab(&mut self, ui: &mut egui::Ui) {
        let en = self.lang == Lang::En;
        ui.horizontal(|ui| {
            ui.label(self.lang.t("切り抜きエンジン:", "Cutout:"));
            egui::ComboBox::from_id_salt("cutout_mode_cb")
                .selected_text(self.cutout_mode.label(en))
                .width(190.0)
                .show_ui(ui, |ui| {
                    for m in CutoutMode::ALL {
                        ui.selectable_value(&mut self.cutout_mode, m, m.label(en));
                    }
                });
        });
        let inv = &self.model_inventory;
        let mut ready_names: Vec<&str> = Vec::new();
        if inv.has_birefnet() {
            ready_names.push("BiRefNet-lite");
        }
        if inv.has_isnet() {
            ready_names.push("ISNet 1024");
        }
        if inv.has_focalraw_v4() {
            ready_names.push("v4");
        }
        if inv.has_segformer() {
            ready_names.push("SegFormer");
        }
        if inv.has_clipseg() {
            ready_names.push("CLIPSeg");
        }
        if inv.has_sam_click() {
            ready_names.push("MobileSAM");
        }
        if inv.has_lama() {
            ready_names.push("LaMa");
        }
        let mdl_status = if ready_names.is_empty() {
            self.lang
                .t(
                    "AIモデル未配置 → 高速 K-Means 使用",
                    "No ONNX models -> Fast K-Means fallback",
                )
                .to_string()
        } else if en {
            format!(
                "Models ({} ready): {}",
                ready_names.len(),
                ready_names.join(" / ")
            )
        } else {
            format!(
                "検出済AI ({}): {}",
                ready_names.len(),
                ready_names.join(" / ")
            )
        };
        ui.label(RichText::new(mdl_status).size(10.5).color(TEXT_MUTED));
        if ui
            .button(self.lang.t(
                "対象物の自動切り出し（背景透過）",
                "Auto Subject Cutout (Alpha)",
            ))
            .clicked()
        {
            if let Some(l) = self.doc.active_layer_ref() {
                let (mask, used, dt) = run_cutout(&l.image, self.cutout_mode);
                self.doc.push_undo();
                if let Some(l) = self.doc.active_layer_mut() {
                    l.set_mask(Some(mask));
                }
                self.doc.invalidate_composite();
                self.status_msg = if en {
                    format!("Cutout done [{used}] ({dt:.0} ms / export PNG for alpha)")
                } else {
                    format!("自動切り出し完了 [{used}] ({dt:.0} ms / PNG書き出しで背景透過保存)")
                };
            }
        }

        ui.separator();
        ui.label(
            RichText::new(self.lang.t("AIマスク選択・不要物消去", "AI Select & Erase"))
                .strong()
                .color(TEXT),
        );
        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt("seg_class_cb")
                .selected_text(self.seg_class.label(en))
                .width(120.0)
                .show_ui(ui, |ui| {
                    for c in SegClass::ALL {
                        ui.selectable_value(&mut self.seg_class, c, c.label(en));
                    }
                });
            if ui.button(self.lang.t("領域選択", "Select")).clicked() {
                if let Some(l) = self.doc.active_layer_ref() {
                    self.status_msg = match run_segformer_class(&l.image, self.seg_class) {
                        Ok((mask, pct, ms)) => {
                            self.doc.push_undo();
                            if let Some(lm) = self.doc.active_layer_mut() {
                                lm.set_mask(Some(mask));
                            }
                            self.doc.invalidate_composite();
                            format!(
                                "{}: {} ({pct:.1}%, {ms:.0} ms)",
                                self.lang.t("領域選択完了", "Selected"),
                                self.seg_class.label(en)
                            )
                        }
                        Err(e) => format!("SegFormer error: {e}"),
                    };
                }
            }
        });
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.clip_prompt)
                    .desired_width(125.0)
                    .hint_text(self.lang.t("英語語句 (sky等)", "prompt (e.g. sky)")),
            );
            if ui.button(self.lang.t("文字選択", "Text Mask")).clicked() {
                let prompt = self.clip_prompt.clone();
                if let Some(l) = self.doc.active_layer_ref() {
                    self.status_msg = match run_clipseg_text(&l.image, &prompt) {
                        Ok((mask, pct, ms)) => {
                            self.doc.push_undo();
                            if let Some(lm) = self.doc.active_layer_mut() {
                                lm.set_mask(Some(mask));
                            }
                            self.doc.invalidate_composite();
                            format!(
                                "{}: \"{prompt}\" ({pct:.1}%, {ms:.0} ms)",
                                self.lang.t("文字選択完了", "Text mask")
                            )
                        }
                        Err(e) => format!("CLIPSeg error: {e}"),
                    };
                }
            }
        });
        ui.horizontal(|ui| {
            let sam_on = self.active_tool == ActiveTool::SamSelect;
            if ui
                .add(
                    egui::Button::new(
                        RichText::new(self.lang.t("クリック選択(SAM)", "Click Select (SAM)"))
                            .color(if sam_on { BG_BASE } else { TEXT }),
                    )
                    .fill(if sam_on { ACCENT } else { BG_WIDGET }),
                )
                .clicked()
            {
                self.active_tool = if sam_on {
                    ActiveTool::None
                } else {
                    ActiveTool::SamSelect
                };
            }
            if ui.button(self.lang.t("点クリア", "Clear Pts")).clicked() {
                self.sam_points.clear();
                clear_sam_mask_cache();
            }
        });
        ui.add_space(2.0);
        ui.label(
            RichText::new(self.lang.t("マスク境界補正 (Refine)", "Mask Edge Refine"))
                .size(11.5)
                .color(TEXT_MUTED),
        );
        ui.add(
            egui::Slider::new(&mut self.mask_shift, -0.4..=0.4)
                .text(self.lang.t("境界シフト", "Edge Shift"))
                .fixed_decimals(2),
        );
        ui.add(
            egui::Slider::new(&mut self.mask_softness, 0.4..=3.0)
                .text(self.lang.t("ぼかし幅", "Softness"))
                .fixed_decimals(2),
        );
        ui.checkbox(
            &mut self.mask_clean_islands,
            self.lang.t("孤立ノイズ除去", "Remove Small Islands"),
        );
        ui.horizontal(|ui| {
            if ui
                .button(self.lang.t("境界補正適用", "Refine Mask"))
                .clicked()
            {
                let msk = self.doc.active_layer_ref().and_then(|l| l.mask.clone());
                if let (Some(l), Some(m)) = (self.doc.active_layer_ref(), msk) {
                    let t0 = Instant::now();
                    let refined = refine_mask_guided(
                        &l.image,
                        &m,
                        4,
                        1.5e-3,
                        self.mask_shift,
                        self.mask_softness,
                        self.mask_clean_islands,
                    );
                    self.doc.push_undo();
                    if let Some(lm) = self.doc.active_layer_mut() {
                        lm.set_mask(Some(refined));
                    }
                    self.doc.invalidate_composite();
                    self.status_msg = format!(
                        "{} ({:.0} ms)",
                        self.lang.t("マスク境界補正完了", "Mask refined"),
                        t0.elapsed().as_secs_f32() * 1000.0
                    );
                } else {
                    self.status_msg = self
                        .lang
                        .t("先にマスクを作成してください", "Create a mask first")
                        .into();
                }
            }
            if ui.button(self.lang.t("色かぶり除去", "De-halo")).clicked() {
                let msk = self.doc.active_layer_ref().and_then(|l| l.mask.clone());
                if let (Some(l), Some(m)) = (self.doc.active_layer_ref(), msk) {
                    let t0 = Instant::now();
                    let cleaned = decontaminate_edges(&l.image, &m, 3);
                    self.doc.push_undo();
                    if let Some(lm) = self.doc.active_layer_mut() {
                        lm.image = cleaned;
                        lm.refresh_preview();
                        lm.bump_dirty();
                    }
                    self.doc.invalidate_composite();
                    self.status_msg = format!(
                        "{} ({:.0} ms)",
                        self.lang.t("エッジ色かぶり除去完了", "Edge de-halo done"),
                        t0.elapsed().as_secs_f32() * 1000.0
                    );
                } else {
                    self.status_msg = self
                        .lang
                        .t("先にマスクを作成してください", "Create a mask first")
                        .into();
                }
            }
        });
        if ui
            .button(
                self.lang
                    .t("マスク範囲をAI消去 (LaMa)", "AI Erase Mask Area (LaMa)"),
            )
            .clicked()
        {
            let msk = self.doc.active_layer_ref().and_then(|l| l.mask.clone());
            if let (Some(l), Some(m)) = (self.doc.active_layer_ref(), msk) {
                self.status_msg = match run_lama_inpaint(&l.image, &m) {
                    Ok((cleaned, ms)) => {
                        self.doc.push_undo();
                        if let Some(lm) = self.doc.active_layer_mut() {
                            lm.image = cleaned;
                            lm.set_mask(None);
                            lm.refresh_preview();
                            lm.bump_dirty();
                        }
                        self.doc.invalidate_composite();
                        format!(
                            "{} ({ms:.0} ms)",
                            self.lang.t("LaMa 不要物消去完了", "LaMa erase done")
                        )
                    }
                    Err(e) => format!("LaMa error: {e}"),
                };
            } else {
                self.status_msg = self
                    .lang
                    .t("先にマスクを作成してください", "Create a mask first")
                    .into();
            }
        }

        ui.separator();
        ui.label(
            RichText::new(self.lang.t("変形・トリミング", "Transform & Crop"))
                .strong()
                .color(TEXT),
        );
        ui.horizontal(|ui| {
            let crop_on = self.active_tool == ActiveTool::Crop;
            if ui
                .add(
                    egui::Button::new(
                        RichText::new(self.lang.t("トリミング", "Crop")).color(if crop_on {
                            BG_BASE
                        } else {
                            TEXT
                        }),
                    )
                    .fill(if crop_on { ACCENT } else { BG_WIDGET }),
                )
                .clicked()
            {
                self.active_tool = if crop_on {
                    ActiveTool::None
                } else {
                    ActiveTool::Crop
                };
            }
            for (lbl, ar) in [
                (self.lang.t("自由", "Free"), None),
                ("16:9", Some(16.0 / 9.0)),
                ("3:2", Some(1.5)),
                ("4:3", Some(4.0 / 3.0)),
                ("1:1", Some(1.0)),
            ] {
                let on = self.crop_aspect == ar;
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(lbl)
                                .color(if on { BG_BASE } else { TEXT })
                                .small(),
                        )
                        .fill(if on { ACCENT } else { BG_WIDGET }),
                    )
                    .clicked()
                {
                    self.crop_aspect = ar;
                }
            }
        });
        ui.horizontal(|ui| {
            if ui.button(self.lang.t("左90°", "Rot -90°")).clicked() {
                rotate_doc(&mut self.doc, -90);
            }
            if ui.button(self.lang.t("右90°", "Rot +90°")).clicked() {
                rotate_doc(&mut self.doc, 90);
            }
            if ui.button("180°").clicked() {
                rotate_doc(&mut self.doc, 180);
            }
        });
        ui.horizontal(|ui| {
            if ui.button(self.lang.t("左右反転", "Flip H")).clicked() {
                flip_doc(&mut self.doc, true);
            }
            if ui.button(self.lang.t("上下反転", "Flip V")).clicked() {
                flip_doc(&mut self.doc, false);
            }
        });
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut self.resize_w).range(16..=16000));
            ui.label("×");
            ui.add(egui::DragValue::new(&mut self.resize_h).range(16..=16000));
            if ui.button(self.lang.t("リサイズ", "Resize")).clicked() {
                resize_doc(&mut self.doc, self.resize_w, self.resize_h);
            }
        });

        ui.separator();
        ui.label(
            RichText::new(self.lang.t("選択範囲", "Selection"))
                .strong()
                .color(TEXT),
        );
        ui.horizontal(|ui| {
            let r_on = self.active_tool == ActiveTool::RectSelect;
            let e_on = self.active_tool == ActiveTool::EllipseSelect;
            if ui
                .add(
                    egui::Button::new(RichText::new(self.lang.t("矩形", "Rect")).color(if r_on {
                        BG_BASE
                    } else {
                        TEXT
                    }))
                    .fill(if r_on { ACCENT } else { BG_WIDGET }),
                )
                .clicked()
            {
                self.active_tool = if r_on {
                    ActiveTool::None
                } else {
                    ActiveTool::RectSelect
                };
            }
            if ui
                .add(
                    egui::Button::new(
                        RichText::new(self.lang.t("楕円", "Ellipse")).color(if e_on {
                            BG_BASE
                        } else {
                            TEXT
                        }),
                    )
                    .fill(if e_on { ACCENT } else { BG_WIDGET }),
                )
                .clicked()
            {
                self.active_tool = if e_on {
                    ActiveTool::None
                } else {
                    ActiveTool::EllipseSelect
                };
            }
        });
        let sel_mask = self
            .lang
            .t("マスク化（選択範囲を残す）", "Convert to Mask (Keep)");
        let sel_del = self
            .lang
            .t("選択範囲を削除（透過）", "Delete Selection (Alpha)");
        let sel_fill = self.lang.t("選択範囲を塗りつぶし", "Fill Selection");
        egui::ComboBox::from_id_salt("sel_action")
            .selected_text(match self.select_action {
                "mask" => sel_mask,
                "delete" => sel_del,
                _ => sel_fill,
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.select_action, "mask", sel_mask);
                ui.selectable_value(&mut self.select_action, "delete", sel_del);
                ui.selectable_value(&mut self.select_action, "fill", sel_fill);
            });

        ui.separator();
        ui.label(
            RichText::new(self.lang.t("描画・修復・テキスト", "Paint, Heal & Text"))
                .strong()
                .color(TEXT),
        );
        ui.horizontal_wrapped(|ui| {
            for (t, label) in [
                (ActiveTool::Brush, self.lang.t("ブラシ", "Brush")),
                (ActiveTool::Eraser, self.lang.t("消しゴム", "Eraser")),
                (ActiveTool::Healing, self.lang.t("修復", "Heal")),
                (ActiveTool::ColorPicker, self.lang.t("色スポイト", "Pick")),
            ] {
                let on = self.active_tool == t;
                if ui
                    .add(
                        egui::Button::new(RichText::new(label).color(if on {
                            BG_BASE
                        } else {
                            TEXT
                        }))
                        .fill(if on { ACCENT } else { BG_WIDGET }),
                    )
                    .clicked()
                {
                    self.active_tool = if on { ActiveTool::None } else { t };
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label(self.lang.t("太さ", "Size"));
            ui.add(egui::Slider::new(&mut self.brush_size, 2.0..=160.0));
        });
        ui.horizontal(|ui| {
            ui.label(self.lang.t("色", "Color"));
            let mut rgb = [
                self.brush_color[0] as f32 / 255.0,
                self.brush_color[1] as f32 / 255.0,
                self.brush_color[2] as f32 / 255.0,
            ];
            if ui.color_edit_button_rgb(&mut rgb).changed() {
                self.brush_color = [
                    (rgb[0] * 255.0).round() as u8,
                    (rgb[1] * 255.0).round() as u8,
                    (rgb[2] * 255.0).round() as u8,
                    255,
                ];
            }
        });
        ui.text_edit_singleline(&mut self.text_input);
        ui.horizontal(|ui| {
            ui.add(
                egui::DragValue::new(&mut self.text_size)
                    .range(12.0..=512.0)
                    .suffix(" px"),
            );
            if ui
                .button(self.lang.t("T テキストレイヤー追加", "T Add Text Layer"))
                .clicked()
                && !self.doc.layers.is_empty()
                && !self.text_input.trim().is_empty()
            {
                self.doc.push_undo();
                let img = render_text_layer(
                    self.doc.base_size,
                    &self.text_input,
                    self.text_size,
                    self.brush_color,
                );
                let prefix = self.lang.t("テキスト", "Text");
                self.doc.layers.insert(
                    0,
                    Layer::new(format!("{prefix}: {}", self.text_input.trim()), img),
                );
                self.doc.active_layer = 0;
                self.doc.invalidate_composite();
            }
        });
    }

    fn ui_canvas(&mut self, ui: &mut egui::Ui, _ctx: &egui::Context) {
        let avail = ui.available_rect_before_wrap();
        let resp = ui.allocate_rect(avail, Sense::click_and_drag());
        let painter = ui.painter_at(avail);
        painter.rect_filled(avail, 0.0, BG_BASE);

        let Some(ref tex) = self.canvas_tex else {
            let msg = if !self.items.is_empty() && self.visible_edit_paths().is_empty() {
                self.lang.t("選択 0", "0 selected")
            } else {
                self.lang.t(
                    "画像を開くか、フォルダを指定してください",
                    "Open an image or folder",
                )
            };
            painter.text(
                avail.center() - Vec2::new(0.0, 14.0),
                egui::Align2::CENTER_CENTER,
                msg,
                egui::FontId::proportional(16.0),
                TEXT_MUTED,
            );
            if !self.items.is_empty() && self.visible_edit_paths().is_empty() {
                let btn_rect = Rect::from_center_size(
                    avail.center() + Vec2::new(0.0, 22.0),
                    Vec2::new(112.0, 32.0),
                );
                let btn_resp = ui.put(
                    btn_rect,
                    egui::Button::new(
                        RichText::new(self.lang.t("① 選別", "1. Cull"))
                            .color(BG_BASE)
                            .strong(),
                    )
                    .fill(ACCENT),
                );
                if btn_resp.clicked() {
                    self.enter_or_exit_cull_mode(_ctx);
                }
            }
            return;
        };

        let img_sz = tex.size_vec2();
        if !self.user_zoomed {
            let zx = (avail.width() - 24.0).max(64.0) / img_sz.x.max(1.0);
            let zy = (avail.height() - 24.0).max(64.0) / img_sz.y.max(1.0);
            self.zoom = zx.min(zy);
        }

        // Scroll wheel Zoom-to-Cursor (anchors exact pixel under mouse pointer!)
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.5 {
                let old_zoom = self.zoom;
                let new_zoom = (old_zoom * (1.0 + scroll * 0.002)).clamp(0.05, 8.0);
                if let Some(mpos) = resp.hover_pos() {
                    let center_before = avail.center() + self.pan;
                    let rel = mpos - center_before;
                    let ratio = new_zoom / old_zoom.max(1e-4);
                    self.pan -= rel * (ratio - 1.0);
                }
                self.user_zoomed = true;
                self.zoom = new_zoom;
            }
        }

        let draw_sz = img_sz * self.zoom;
        let center = avail.center() + self.pan;
        let img_rect = Rect::from_center_size(center, draw_sz);

        draw_checkerboard(&painter, img_rect, 12.0);
        if self.split_mode && !self.show_original {
            if let Some(ref orig_tex) = self.orig_tex {
                let sx = (img_rect.left() + img_rect.width() * self.split_pos)
                    .clamp(img_rect.left() + 4.0, img_rect.right() - 4.0);
                let left_rect = Rect::from_min_max(img_rect.min, Pos2::new(sx, img_rect.max.y));
                let right_rect = Rect::from_min_max(Pos2::new(sx, img_rect.min.y), img_rect.max);
                let uv_left = Rect::from_min_max(Pos2::ZERO, Pos2::new(self.split_pos, 1.0));
                let uv_right =
                    Rect::from_min_max(Pos2::new(self.split_pos, 0.0), Pos2::new(1.0, 1.0));
                painter.image(orig_tex.id(), left_rect, uv_left, Color32::WHITE);
                painter.image(tex.id(), right_rect, uv_right, Color32::WHITE);
                painter.line_segment(
                    [
                        Pos2::new(sx, img_rect.top()),
                        Pos2::new(sx, img_rect.bottom()),
                    ],
                    Stroke::new(2.0_f32, ACCENT),
                );
                painter.circle_filled(Pos2::new(sx, img_rect.center().y), 10.0, ACCENT);
                let tag_bg = Color32::from_rgba_unmultiplied(0x15, 0x17, 0x1b, 200);
                let before_gal = painter.layout_no_wrap(
                    "BEFORE".into(),
                    egui::FontId::proportional(12.0),
                    ACCENT,
                );
                let bpos = Pos2::new(img_rect.left() + 12.0, img_rect.top() + 12.0);
                let br = Rect::from_min_size(bpos, before_gal.size()).expand2(Vec2::new(6.0, 3.0));
                painter.rect_filled(br, 3.0, tag_bg);
                painter.galley(bpos, before_gal, ACCENT);
                let after_gal = painter.layout_no_wrap(
                    "AFTER".into(),
                    egui::FontId::proportional(12.0),
                    ACCENT,
                );
                let apos = Pos2::new(
                    img_rect.right() - 12.0 - after_gal.size().x,
                    img_rect.top() + 12.0,
                );
                let ar = Rect::from_min_size(apos, after_gal.size()).expand2(Vec2::new(6.0, 3.0));
                painter.rect_filled(ar, 3.0, tag_bg);
                painter.galley(apos, after_gal, ACCENT);
            } else {
                painter.image(
                    tex.id(),
                    img_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
        } else {
            painter.image(
                tex.id(),
                img_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        painter.rect_stroke(
            img_rect,
            0.0,
            Stroke::new(1.0_f32, BORDER),
            egui::StrokeKind::Inside,
        );

        let zoom = self.zoom;
        let to_img = |p: Pos2| -> [f32; 2] {
            [
                ((p.x - img_rect.left()) / zoom).clamp(0.0, img_sz.x - 1.0),
                ((p.y - img_rect.top()) / zoom).clamp(0.0, img_sz.y - 1.0),
            ]
        };
        let to_scr = |px: [f32; 2]| -> Pos2 {
            Pos2::new(
                img_rect.left() + px[0] * zoom,
                img_rect.top() + px[1] * zoom,
            )
        };

        if let Some(pos) = resp.hover_pos() {
            if img_rect.contains(pos) {
                self.hover_img_px = Some(to_img(pos));
            }
        }

        // Click handling for Dropper / ColorPicker / Healing source
        if resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                if img_rect.contains(pos) {
                    let pt = to_img(pos);
                    match self.active_tool {
                        ActiveTool::Dropper => {
                            let _ = self.apply_wb_at(pt[0].round() as i32, pt[1].round() as i32);
                            self.active_tool = ActiveTool::None;
                        }
                        ActiveTool::ColorPicker => {
                            if let Some(ref p) = self.last_preview_rgba {
                                let px = p.get_pixel(pt[0].round() as u32, pt[1].round() as u32);
                                self.brush_color = [px[0], px[1], px[2], 255];
                                self.status_msg =
                                    format!("色取得: RGB({}, {}, {})", px[0], px[1], px[2]);
                            }
                            self.active_tool = ActiveTool::None;
                        }
                        ActiveTool::Healing if ui.input(|i| i.modifiers.ctrl) => {
                            self.healing_source = Some(pt);
                            self.status_msg =
                                format!("修復コピー元を設定: ({:.0}, {:.0})", pt[0], pt[1]);
                        }
                        ActiveTool::SamSelect => {
                            let is_bg = ui.input(|i| i.modifiers.shift);
                            let (pw, ph) = self.doc.base_size;
                            if pw > 0 && ph > 0 {
                                let xn = (pt[0] / pw as f32).clamp(0.0, 1.0);
                                let yn = (pt[1] / ph as f32).clamp(0.0, 1.0);
                                self.sam_points.push((xn, yn, if is_bg { 0 } else { 1 }));
                                let pts = self.sam_points.clone();
                                if let Some(l) = self.doc.active_layer_ref() {
                                    self.status_msg = match run_sam_click(&l.image, &pts) {
                                        Ok((mask, iou, ms)) => {
                                            self.doc.push_undo();
                                            if let Some(lm) = self.doc.active_layer_mut() {
                                                lm.set_mask(Some(mask));
                                            }
                                            self.doc.invalidate_composite();
                                            format!(
                                                "MobileSAM: IoU={iou:.3} ({ms:.0} ms, {} pts)",
                                                pts.len()
                                            )
                                        }
                                        Err(e) => format!("SAM error: {e}"),
                                    };
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Drag handling (with interactive Split-Wipe divider & Crop aspect lock)
        if resp.drag_started() {
            if let Some(pos) = resp.interact_pointer_pos() {
                if self.split_mode && !self.show_original {
                    let sx = img_rect.left() + img_rect.width() * self.split_pos;
                    if (pos.x - sx).abs() < 18.0 {
                        self.dragging_split = true;
                    }
                }
                if !self.dragging_split {
                    let pt = to_img(pos);
                    match self.active_tool {
                        ActiveTool::Brush
                        | ActiveTool::Eraser
                        | ActiveTool::Healing
                        | ActiveTool::MaskPaintWhite
                        | ActiveTool::MaskPaintBlack => {
                            self.doc.push_undo();
                        }
                        ActiveTool::Crop | ActiveTool::RectSelect | ActiveTool::EllipseSelect => {
                            self.drag_start_px = Some(pt);
                            self.drag_cur_px = Some(pt);
                        }
                        _ => {}
                    }
                }
            }
        }
        if resp.dragged() {
            if let Some(pos) = resp.interact_pointer_pos() {
                if self.dragging_split {
                    self.split_pos =
                        ((pos.x - img_rect.left()) / img_rect.width().max(1.0)).clamp(0.05, 0.95);
                } else {
                    let mut pt = to_img(pos);
                    match self.active_tool {
                        ActiveTool::None => {
                            self.pan += resp.drag_delta();
                        }
                        ActiveTool::Brush => {
                            apply_brush_dab(
                                &mut self.doc,
                                pt[0],
                                pt[1],
                                self.brush_size,
                                self.brush_color,
                                false,
                            );
                        }
                        ActiveTool::Eraser => {
                            apply_brush_dab(
                                &mut self.doc,
                                pt[0],
                                pt[1],
                                self.brush_size,
                                self.brush_color,
                                true,
                            );
                        }
                        ActiveTool::MaskPaintWhite => {
                            apply_mask_dab(&mut self.doc, pt[0], pt[1], self.brush_size, 255);
                        }
                        ActiveTool::MaskPaintBlack => {
                            apply_mask_dab(&mut self.doc, pt[0], pt[1], self.brush_size, 0);
                        }
                        ActiveTool::Healing => {
                            if let Some(src) = self.healing_source {
                                apply_healing_brush(
                                    &mut self.doc,
                                    pt[0],
                                    pt[1],
                                    src[0],
                                    src[1],
                                    self.brush_size,
                                );
                            }
                        }
                        ActiveTool::Crop => {
                            if let (Some(a), Some(ar)) = (self.drag_start_px, self.crop_aspect) {
                                let dx = pt[0] - a[0];
                                let sign_y = if pt[1] >= a[1] { 1.0 } else { -1.0 };
                                pt[1] = (a[1] + sign_y * dx.abs() / ar).clamp(0.0, img_sz.y - 1.0);
                            }
                            self.drag_cur_px = Some(pt);
                        }
                        ActiveTool::RectSelect | ActiveTool::EllipseSelect => {
                            self.drag_cur_px = Some(pt);
                        }
                        _ => {}
                    }
                }
            }
        }
        if resp.drag_stopped() {
            if self.dragging_split {
                self.dragging_split = false;
            }
            if let (Some(a), Some(b)) = (self.drag_start_px.take(), self.drag_cur_px.take()) {
                match self.active_tool {
                    ActiveTool::Crop => {
                        let ok = crop_doc(&mut self.doc, a[0], a[1], b[0], b[1]);
                        self.resize_w = self.doc.base_size.0;
                        self.resize_h = self.doc.base_size.1;
                        self.status_msg = if ok {
                            "トリミング完了".into()
                        } else {
                            "範囲が小さすぎます".into()
                        };
                        self.active_tool = ActiveTool::None;
                    }
                    ActiveTool::RectSelect | ActiveTool::EllipseSelect => {
                        let ell = self.active_tool == ActiveTool::EllipseSelect;
                        apply_selection_action(
                            &mut self.doc,
                            (a[0], a[1], b[0], b[1]),
                            ell,
                            self.select_action,
                            self.brush_color,
                        );
                        self.status_msg = format!("選択範囲適用: {}", self.select_action);
                        self.active_tool = ActiveTool::None;
                    }
                    _ => {}
                }
            }
        }

        // Rubber-band overlay for Crop / Rect / Ellipse
        if let (Some(a), Some(b)) = (self.drag_start_px, self.drag_cur_px) {
            let r = Rect::from_two_pos(to_scr(a), to_scr(b));
            let st = Stroke::new(2.0_f32, ACCENT);
            if self.active_tool == ActiveTool::EllipseSelect {
                painter.add(egui::Shape::ellipse_stroke(r.center(), r.size() * 0.5, st));
            } else {
                painter.rect_stroke(r, 0.0, st, egui::StrokeKind::Outside);
            }
        }
    }
}

struct ReadyDot {
    col: Color32,
}

impl ReadyDot {
    fn from_state(ready: bool, st: CullStatus) -> Self {
        let col = match st {
            CullStatus::Pick => Color32::from_rgb(0x4d, 0xb8, 0x76),
            CullStatus::Reject => Color32::from_rgb(0xc9, 0x5a, 0x5a),
            CullStatus::Unrated if ready => ACCENT,
            CullStatus::Unrated => BORDER,
        };
        Self { col }
    }
}

fn collect_images_in_dir(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_file() && is_supported_image(&p) {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn prefs_path() -> PathBuf {
    miru_core::style_ai::user_data_dir().join("miru_rs_prefs.json")
}

fn load_prefs() -> (HashSet<PathBuf>, RawMode, u8, Lang) {
    let p = prefs_path();
    let Ok(raw) = fs::read_to_string(p) else {
        return (HashSet::new(), RawMode::CameraSrgb, 95, Lang::Ja);
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return (HashSet::new(), RawMode::CameraSrgb, 95, Lang::Ja);
    };
    let favs = v
        .get("favorites")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|s| s.as_str().map(PathBuf::from))
                .collect()
        })
        .unwrap_or_default();
    let rm = v
        .get("raw_mode")
        .and_then(|s| s.as_str())
        .and_then(RawMode::from_api_str)
        .unwrap_or(RawMode::CameraSrgb);
    let q = v
        .get("jpeg_quality")
        .and_then(|x| x.as_u64())
        .map(|x| x.clamp(60, 100) as u8)
        .unwrap_or(95);
    let lang = v
        .get("lang")
        .and_then(|s| s.as_str())
        .map(Lang::from_code)
        .unwrap_or(Lang::Ja);
    (favs, rm, q, lang)
}

fn save_prefs(favs: &HashSet<PathBuf>, raw_mode: RawMode, jpeg_quality: u8, lang: Lang) {
    use std::io::Write;
    #[cfg(unix)]
    use std::os::unix::fs::OpenOptionsExt;
    let p = prefs_path();
    if let Some(par) = p.parent() {
        let _ = fs::create_dir_all(par);
    }
    let fav_list: Vec<String> = favs
        .iter()
        .map(|x| x.to_string_lossy().into_owned())
        .collect();
    let data = json!({
        "favorites": fav_list,
        "raw_mode": raw_mode.as_api_str(),
        "jpeg_quality": jpeg_quality,
        "lang": lang.code(),
    });
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    opts.mode(0o600);
    if let Ok(mut f) = opts.open(&p) {
        let _ = f.write_all(
            serde_json::to_string_pretty(&data)
                .unwrap_or_default()
                .as_bytes(),
        );
    }
}

fn temp_to_kelvin(temp: i32) -> i32 {
    (6500 + temp.clamp(-100, 100) * 35).clamp(3000, 10000)
}

fn kelvin_to_temp(kelvin: i32) -> i32 {
    (((kelvin.clamp(3000, 10000) - 6500) as f32) / 35.0)
        .round()
        .clamp(-100.0, 100.0) as i32
}

fn default_shot_path() -> PathBuf {
    miru_core::style_ai::user_data_dir()
        .join("agent_shots")
        .join("latest_rs.png")
}

#[cfg(test)]
mod kelvin_tests {
    use super::*;

    #[test]
    fn kelvin_round_trips_and_clamps() {
        assert_eq!(temp_to_kelvin(0), 6500);
        assert_eq!(kelvin_to_temp(6500), 0);
        assert_eq!(temp_to_kelvin(-100), 3000);
        assert_eq!(kelvin_to_temp(3000), -100);
        assert_eq!(temp_to_kelvin(100), 10000);
        assert_eq!(kelvin_to_temp(10000), 100);
        assert_eq!(kelvin_to_temp(1000), -100);
        assert_eq!(kelvin_to_temp(25000), 100);
        assert_eq!(temp_to_kelvin(kelvin_to_temp(5500)), 5485);
    }
}
