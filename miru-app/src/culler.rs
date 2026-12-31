use egui::{ColorImage, TextureHandle, TextureOptions};
use image::RgbaImage;
use miru_core::culling::{cmp_order, fast_capture_timestamp_with_offset, SortOrder};
use miru_core::raw::{decode_fast_preview, is_supported_image};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

pub struct ScannedEntry {
    pub path: PathBuf,
    pub ts_secs: i64,
    pub is_exif: bool,
    pub tz_offset_secs: Option<i64>,
}

pub enum ScanEvent {
    Batch {
        entries: Vec<ScannedEntry>,
        done: usize,
        total: usize,
    },
    Finished {
        total: usize,
    },
}

/// Non-blocking progressive directory scanner that extracts only <=64 KB EXIF headers
/// (or mtime fallback) so users can start culling photos as soon as the first ones arrive.
pub struct DirScanHandle {
    cancel: Arc<AtomicBool>,
    pub rx: Receiver<ScanEvent>,
    pub done: usize,
    pub total: usize,
    pub finished: bool,
}

impl DirScanHandle {
    pub fn start(dir: PathBuf, order: SortOrder, ctx: egui::Context) -> Self {
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut paths = Vec::new();
            if let Ok(rd) = fs::read_dir(&dir) {
                for e in rd.flatten() {
                    if cancel_bg.load(Ordering::Relaxed) {
                        return;
                    }
                    let p = e.path();
                    if p.is_file() && is_supported_image(&p) {
                        paths.push(p);
                    }
                }
            }
            let total = paths.len();
            if total == 0 {
                let _ = tx.send(ScanEvent::Finished { total: 0 });
                ctx.request_repaint();
                return;
            }
            // Pre-order by filename descending when ChronoDesc/NameAsc so even early arrivals
            // start close to the requested direction on typical camera numbering (DSC_0001..).
            paths.sort_by(|a, b| {
                let an = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let bn = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
                match order {
                    SortOrder::ChronoDesc => bn.cmp(an),
                    SortOrder::ChronoAsc | SortOrder::NameAsc => an.cmp(bn),
                }
            });

            let mut batch = Vec::with_capacity(16);
            let mut done = 0usize;
            for p in paths {
                if cancel_bg.load(Ordering::Relaxed) {
                    return;
                }
                let (ts_secs, is_exif, tz_offset_secs) = fast_capture_timestamp_with_offset(&p);
                batch.push(ScannedEntry {
                    path: p,
                    ts_secs,
                    is_exif,
                    tz_offset_secs,
                });
                done += 1;
                // Deliver the very first 4 items immediately so culling starts with zero wait.
                let flush_now = done <= 4 || batch.len() >= 16 || done == total;
                if flush_now {
                    batch.sort_by(|a, b| {
                        let an = a.path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                        let bn = b.path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                        cmp_order(order, an, a.ts_secs, bn, b.ts_secs)
                    });
                    let send_batch = std::mem::take(&mut batch);
                    if tx
                        .send(ScanEvent::Batch {
                            entries: send_batch,
                            done,
                            total,
                        })
                        .is_err()
                    {
                        return;
                    }
                    ctx.request_repaint();
                }
            }
            let _ = tx.send(ScanEvent::Finished { total });
            ctx.request_repaint();
        });
        Self {
            cancel,
            rx,
            done: 0,
            total: 0,
            finished: false,
        }
    }
}

impl Drop for DirScanHandle {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

pub const CULL_PREVIEW_MAX_EDGE: u32 = 1600;
const MAX_RAM_ENTRIES: usize = 20;
const MAX_TEX_ENTRIES: usize = 8;
const WORKER_THREADS: usize = 2;

struct WorkQueue {
    /// Ordered from highest priority (current photo) to lowest (farther neighbors).
    desired: Vec<PathBuf>,
    in_flight: HashSet<PathBuf>,
    cached: HashSet<PathBuf>,
    failed: HashSet<PathBuf>,
    shutdown: bool,
}

type DecodeMsg = (PathBuf, Result<RgbaImage, String>, f32);

pub enum PreviewHit {
    /// Instant GPU texture hit (0 decode, 0 upload).
    Gpu(TextureHandle, f32),
    /// Fast RAM hit (just uploaded to GPU).
    Ram(TextureHandle),
    /// Not ready yet; background priority-0 decode dispatched.
    Pending,
}

struct SharedQueue {
    inner: Mutex<WorkQueue>,
    cv: Condvar,
}

/// Non-blocking, priority-ordered bidirectional preview prefetcher & bounded cache
/// designed for near-instant Pick/Reject culling.
pub struct FastPreviewCache {
    shared: Arc<SharedQueue>,
    rx: Receiver<DecodeMsg>,
    ram_cache: HashMap<PathBuf, RgbaImage>,
    ram_order: VecDeque<PathBuf>,
    tex_cache: HashMap<PathBuf, TextureHandle>,
    tex_order: VecDeque<PathBuf>,
    failed: HashSet<PathBuf>,
    pub last_switch_ms: f32,
    pub last_source: &'static str,
    pending_target: Option<(PathBuf, Instant)>,
}

impl FastPreviewCache {
    pub fn new(ctx: egui::Context) -> Self {
        let shared = Arc::new(SharedQueue {
            inner: Mutex::new(WorkQueue {
                desired: Vec::new(),
                in_flight: HashSet::new(),
                cached: HashSet::new(),
                failed: HashSet::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
        });
        let (tx, rx): (Sender<DecodeMsg>, Receiver<DecodeMsg>) = mpsc::channel();

        for _ in 0..WORKER_THREADS {
            let sq = Arc::clone(&shared);
            let tx_c = tx.clone();
            let ctx_c = ctx.clone();
            thread::spawn(move || loop {
                let path = {
                    let mut g = match sq.inner.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    loop {
                        if g.shutdown {
                            return;
                        }
                        if let Some(pos) = g.desired.iter().position(|p| {
                            !g.in_flight.contains(p)
                                && !g.cached.contains(p)
                                && !g.failed.contains(p)
                        }) {
                            let p = g.desired[pos].clone();
                            g.in_flight.insert(p.clone());
                            break p;
                        }
                        g = match sq.cv.wait(g) {
                            Ok(g) => g,
                            Err(p) => p.into_inner(),
                        };
                    }
                };
                let t0 = Instant::now();
                let res = decode_fast_preview(&path, CULL_PREVIEW_MAX_EDGE)
                    .map(|img| img.to_rgba8())
                    .map_err(|e| e.to_string());
                let dt_ms = t0.elapsed().as_secs_f32() * 1000.0;
                {
                    let mut g = match sq.inner.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    g.in_flight.remove(&path);
                    if res.is_ok() {
                        g.failed.remove(&path);
                        g.cached.insert(path.clone());
                    } else {
                        g.failed.insert(path.clone());
                    }
                }
                let _ = tx_c.send((path, res, dt_ms));
                ctx_c.request_repaint();
            });
        }

        Self {
            shared,
            rx,
            ram_cache: HashMap::new(),
            ram_order: VecDeque::new(),
            tex_cache: HashMap::new(),
            tex_order: VecDeque::new(),
            failed: HashSet::new(),
            last_switch_ms: 0.0,
            last_source: "-",
            pending_target: None,
        }
    }

    pub fn drain_ready(&mut self, ctx: &egui::Context) {
        while let Ok((path, res, decode_ms)) = self.rx.try_recv() {
            match res {
                Ok(rgba) => {
                    self.failed.remove(&path);
                    if let Some((ref target, _)) = self.pending_target {
                        if target == &path {
                            let tex = upload_rgba_tex(ctx, &path, &rgba);
                            self.touch_tex(&path, tex);
                            self.last_switch_ms = decode_ms;
                            self.last_source = "preview";
                            self.pending_target = None;
                        }
                    }
                    self.insert_ram(path, rgba);
                }
                Err(_) => {
                    self.failed.insert(path.clone());
                    if let Some((ref target, _)) = self.pending_target {
                        if target == &path {
                            self.pending_target = None;
                        }
                    }
                }
            }
        }
    }

    fn insert_ram(&mut self, path: PathBuf, rgba: RgbaImage) {
        if self.ram_cache.contains_key(&path) {
            self.ram_order.retain(|p| p != &path);
        }
        self.ram_cache.insert(path.clone(), rgba);
        self.ram_order.push_back(path);
        while self.ram_order.len() > MAX_RAM_ENTRIES {
            if let Some(evicted) = self.ram_order.pop_front() {
                self.ram_cache.remove(&evicted);
                if let Ok(mut g) = self.shared.inner.lock() {
                    g.cached.remove(&evicted);
                }
            }
        }
    }

    fn touch_ram(&mut self, path: &Path) {
        if self.ram_cache.contains_key(path) {
            self.ram_order.retain(|p| p != path);
            self.ram_order.push_back(path.to_path_buf());
        }
    }

    fn touch_tex(&mut self, path: &Path, tex: TextureHandle) {
        if self.tex_cache.contains_key(path) {
            self.tex_order.retain(|p| p != path);
        }
        self.tex_cache.insert(path.to_path_buf(), tex);
        self.tex_order.push_back(path.to_path_buf());
        while self.tex_order.len() > MAX_TEX_ENTRIES {
            if let Some(evicted) = self.tex_order.pop_front() {
                self.tex_cache.remove(&evicted);
            }
        }
    }

    pub fn is_failed(&self, path: &Path) -> bool {
        self.failed.contains(path)
    }

    pub fn is_ready(&self, path: &Path) -> bool {
        self.tex_cache.contains_key(path) || self.ram_cache.contains_key(path)
    }

    /// Update the priority prefetch window around `current` inside `visible`.
    /// Order: current (0), +1, +2, +3, +4, -1, -2.
    pub fn set_window(&mut self, visible: &[PathBuf], current: &Path) {
        let Some(idx) = visible.iter().position(|p| p == current) else {
            return;
        };
        let mut desired = Vec::with_capacity(7);
        desired.push(visible[idx].clone());
        for off in [1usize, 2, 3, 4] {
            if idx + off < visible.len() {
                desired.push(visible[idx + off].clone());
            }
        }
        for off in [1usize, 2] {
            if idx >= off {
                desired.push(visible[idx - off].clone());
            }
        }
        let mut g = match self.shared.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        g.desired = desired;
        self.shared.cv.notify_all();
    }

    /// Request texture for `path` without blocking the UI thread.
    /// Also proactively uploads the immediate `+1` neighbor if present in RAM cache!
    pub fn request(&mut self, ctx: &egui::Context, visible: &[PathBuf], path: &Path) -> PreviewHit {
        self.set_window(visible, path);

        // Warm GPU texture for next photo from RAM cache so next keypress is <0.2ms
        if let Some(idx) = visible.iter().position(|p| p == path) {
            if idx + 1 < visible.len() {
                let next_p = visible[idx + 1].clone();
                if !self.tex_cache.contains_key(&next_p) {
                    if let Some(rgba) = self.ram_cache.get(&next_p).cloned() {
                        let tex = upload_rgba_tex(ctx, &next_p, &rgba);
                        self.touch_tex(&next_p, tex);
                    }
                }
            }
        }

        if let Some(tex) = self.tex_cache.get(path).cloned() {
            self.tex_order.retain(|p| p != path);
            self.tex_order.push_back(path.to_path_buf());
            self.touch_ram(path);
            self.pending_target = None;
            return PreviewHit::Gpu(tex, 0.1);
        }
        if let Some(rgba) = self.ram_cache.get(path).cloned() {
            let t0 = Instant::now();
            let tex = upload_rgba_tex(ctx, path, &rgba);
            let ms = t0.elapsed().as_secs_f32() * 1000.0;
            self.touch_tex(path, tex.clone());
            self.touch_ram(path);
            self.last_switch_ms = ms;
            self.last_source = "RAM";
            self.pending_target = None;
            return PreviewHit::Ram(tex);
        }
        if self.pending_target.as_ref().is_none_or(|(p, _)| p != path) {
            self.pending_target = Some((path.to_path_buf(), Instant::now()));
        }
        PreviewHit::Pending
    }

    pub fn record_gpu_hit(&mut self, ms: f32) {
        self.last_switch_ms = ms;
        self.last_source = "GPU cache";
    }
}

impl Drop for FastPreviewCache {
    fn drop(&mut self) {
        if let Ok(mut g) = self.shared.inner.lock() {
            g.shutdown = true;
            self.shared.cv.notify_all();
        }
    }
}

fn upload_rgba_tex(ctx: &egui::Context, path: &Path, rgba: &RgbaImage) -> TextureHandle {
    let (w, h) = rgba.dimensions();
    let ci = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
    ctx.load_texture(
        format!("cull_prev_{}", path.display()),
        ci,
        TextureOptions::LINEAR,
    )
}
