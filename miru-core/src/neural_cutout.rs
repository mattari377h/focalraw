use crate::cutout::auto_cutout_subject;
use image::{imageops::FilterType, GrayImage, Luma, RgbaImage};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
const GF_MAX_PIXELS: usize = 2400 * 1600;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegClass {
    Sky,
    Person,
    Tree,
    Building,
    Road,
    Grass,
    Mountain,
    Car,
    Water,
}

impl SegClass {
    pub const ALL: [Self; 9] = [
        Self::Sky,
        Self::Person,
        Self::Tree,
        Self::Building,
        Self::Road,
        Self::Grass,
        Self::Mountain,
        Self::Car,
        Self::Water,
    ];

    /// ADE20K class IDs (verified against `segformer_config.json`).
    pub fn ade_id(self) -> usize {
        match self {
            Self::Sky => 2,
            Self::Person => 12,
            Self::Tree => 4,
            Self::Building => 1,
            Self::Road => 6,
            Self::Grass => 9,
            Self::Mountain => 16,
            Self::Car => 20,
            Self::Water => 21,
        }
    }

    pub fn api_str(self) -> &'static str {
        match self {
            Self::Sky => "sky",
            Self::Person => "person",
            Self::Tree => "tree",
            Self::Building => "building",
            Self::Road => "road",
            Self::Grass => "grass",
            Self::Mountain => "mountain",
            Self::Car => "car",
            Self::Water => "water",
        }
    }

    pub fn from_api_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sky" => Some(Self::Sky),
            "person" | "people" => Some(Self::Person),
            "tree" | "trees" | "foliage" => Some(Self::Tree),
            "building" | "buildings" => Some(Self::Building),
            "road" | "street" => Some(Self::Road),
            "grass" | "lawn" => Some(Self::Grass),
            "mountain" | "mountains" => Some(Self::Mountain),
            "car" | "vehicle" => Some(Self::Car),
            "water" | "sea" | "lake" | "river" => Some(Self::Water),
            _ => None,
        }
    }

    pub fn label(self, en: bool) -> &'static str {
        match (en, self) {
            (true, Self::Sky) => "Sky",
            (true, Self::Person) => "Person",
            (true, Self::Tree) => "Tree",
            (true, Self::Building) => "Building",
            (true, Self::Road) => "Road",
            (true, Self::Grass) => "Grass",
            (true, Self::Mountain) => "Mountain",
            (true, Self::Car) => "Car",
            (true, Self::Water) => "Water",
            (false, Self::Sky) => "空",
            (false, Self::Person) => "人物",
            (false, Self::Tree) => "木・緑",
            (false, Self::Building) => "建物",
            (false, Self::Road) => "道路",
            (false, Self::Grass) => "芝・草",
            (false, Self::Mountain) => "山",
            (false, Self::Car) => "車",
            (false, Self::Water) => "水辺",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutoutMode {
    /// Automatically picks BiRefNet HQ -> ISNet 1024 -> FocalRAW v4 -> Fast K-Means.
    Auto,
    /// BiRefNet-lite 1024x1024 (highest boundary quality on hair, feathers, fur, wires, lenses).
    BiRefNetHQ,
    /// ISNet-general-use 1024x1024 directly (fast high-resolution fine-structure cutout; +0.077 BF1 vs v4 on DIS5K-TE1).
    ISNetFast,
    /// FocalRAW v4 custom-trained spatial refiner (ISNet + MobileSAM + decoder_v4 + Guided Filter).
    FocalRawV4,
    /// Zero-model border-color K-Means (~50ms fallback for simple backgrounds).
    FastKMeans,
}

impl CutoutMode {
    pub const ALL: [Self; 5] = [
        Self::Auto,
        Self::BiRefNetHQ,
        Self::ISNetFast,
        Self::FocalRawV4,
        Self::FastKMeans,
    ];

    pub fn api_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::BiRefNetHQ => "birefnet_hq",
            Self::ISNetFast => "isnet_fast",
            Self::FocalRawV4 => "focalraw_v4",
            Self::FastKMeans => "fast_kmeans",
        }
    }

    pub fn from_api_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "birefnet" | "birefnet_hq" | "hq" => Some(Self::BiRefNetHQ),
            "isnet" | "isnet_fast" | "fast_hq" => Some(Self::ISNetFast),
            "focalraw" | "focalraw_v4" | "v4" => Some(Self::FocalRawV4),
            "fast" | "fast_kmeans" | "kmeans" => Some(Self::FastKMeans),
            _ => None,
        }
    }

    pub fn label(self, en: bool) -> &'static str {
        match (en, self) {
            (true, Self::Auto) => "Auto (Best Available)",
            (true, Self::BiRefNetHQ) => "HQ (BiRefNet-lite)",
            (true, Self::ISNetFast) => "Fast HQ (ISNet 1024)",
            (true, Self::FocalRawV4) => "FocalRAW v4 (Refiner+GF)",
            (true, Self::FastKMeans) => "Fast (K-Means)",
            (false, Self::Auto) => "自動（最高品質優先）",
            (false, Self::BiRefNetHQ) => "高精細 (BiRefNet-lite)",
            (false, Self::ISNetFast) => "高速高精細 (ISNet 1024)",
            (false, Self::FocalRawV4) => "FocalRAW v4 (補正+GF)",
            (false, Self::FastKMeans) => "高速 (K-Means)",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ModelInventory {
    pub dir: Option<PathBuf>,
    pub birefnet: Option<PathBuf>,
    pub isnet: Option<PathBuf>,
    pub sam_encoder: Option<PathBuf>,
    pub sam_decoder: Option<PathBuf>,
    pub focalraw_v4: Option<PathBuf>,
    pub segformer: Option<PathBuf>,
    pub lama: Option<PathBuf>,
    pub clipseg: Option<PathBuf>,
    pub clipseg_tok: Option<PathBuf>,
}

impl ModelInventory {
    pub fn has_birefnet(&self) -> bool {
        self.birefnet.is_some()
    }

    pub fn has_isnet(&self) -> bool {
        self.isnet.is_some()
    }

    pub fn has_focalraw_v4(&self) -> bool {
        self.isnet.is_some() && self.sam_encoder.is_some() && self.focalraw_v4.is_some()
    }

    pub fn has_segformer(&self) -> bool {
        self.segformer.is_some()
    }

    pub fn has_lama(&self) -> bool {
        self.lama.is_some()
    }

    pub fn has_sam_click(&self) -> bool {
        self.sam_encoder.is_some() && self.sam_decoder.is_some()
    }

    pub fn has_clipseg(&self) -> bool {
        self.clipseg.is_some() && self.clipseg_tok.is_some()
    }
}

pub fn candidate_model_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_d) = std::env::var("FOCALRAW_MODELS_DIR") {
        let p = PathBuf::from(env_d);
        if !p.as_os_str().is_empty() {
            dirs.push(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(parent.join("models"));
        }
    }
    dirs.push(crate::style_ai::user_data_dir().join("models"));
    dirs
}

fn find_model_file(dirs: &[PathBuf], name: &str) -> Option<PathBuf> {
    for d in dirs {
        let cand = d.join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

pub fn discover_models() -> ModelInventory {
    let dirs = candidate_model_dirs();
    let birefnet = find_model_file(&dirs, "birefnet_lite.onnx");
    let isnet = find_model_file(&dirs, "isnet-general-use.onnx");
    let sam_encoder = find_model_file(&dirs, "mobile_sam_encoder.onnx");
    let sam_decoder = find_model_file(&dirs, "mobile_sam_decoder.onnx");
    let focalraw_v4 = find_model_file(&dirs, "focalraw_decoder_v4.onnx");
    let segformer = find_model_file(&dirs, "segformer_b2_ade_q.onnx");
    let lama = find_model_file(&dirs, "lama_fp32.onnx");
    let clipseg = find_model_file(&dirs, "clipseg_q.onnx");
    let clipseg_tok = find_model_file(&dirs, "clipseg_tokenizer.json");
    let dir = dirs.into_iter().find(|d| d.is_dir());
    ModelInventory {
        dir,
        birefnet,
        isnet,
        sam_encoder,
        sam_decoder,
        focalraw_v4,
        segformer,
        lama,
        clipseg,
        clipseg_tok,
    }
}

type CachedSamEmb = (u64, u32, u32, Vec<f32>);
type CachedSamLowRes = (u64, u32, u32, Vec<(f32, f32, i32)>, Vec<f32>);

struct SessionCache {
    birefnet: Option<(PathBuf, Session)>,
    isnet: Option<(PathBuf, Session)>,
    sam_enc: Option<(PathBuf, Session)>,
    sam_dec: Option<(PathBuf, Session)>,
    dec_v4: Option<(PathBuf, Session)>,
    segformer: Option<(PathBuf, Session)>,
    lama: Option<(PathBuf, Session)>,
    clipseg: Option<(PathBuf, Session)>,
    sam_emb_cache: Option<CachedSamEmb>,
    sam_lowres_cache: Option<CachedSamLowRes>,
}

fn cache() -> &'static Mutex<SessionCache> {
    static CACHE: OnceLock<Mutex<SessionCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(SessionCache {
            birefnet: None,
            isnet: None,
            sam_enc: None,
            sam_dec: None,
            dec_v4: None,
            segformer: None,
            lama: None,
            clipseg: None,
            sam_emb_cache: None,
            sam_lowres_cache: None,
        })
    })
}

/// Clear cached MobileSAM interactive mask state (call on Clear Pts / new image).
pub fn clear_sam_mask_cache() {
    let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
    guard.sam_lowres_cache = None;
}

fn ort_env() -> Result<&'static Environment, String> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        ort::init()
            .with_name("focalraw")
            .with_telemetry(false)
            .build()
            .map_err(|e| format!("ort env: {e}"))
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn load_session(path: &Path) -> Result<Session, String> {
    let env = ort_env()?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);
    Session::builder(env)
        .map_err(|e| format!("ort builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("ort opt: {e}"))?
        .with_intra_threads(threads)
        .map_err(|e| format!("ort threads: {e}"))?
        .commit_from_file(path)
        .map_err(|e| format!("ort load {}: {e}", path.display()))
}

fn ensure_slot<'a>(
    slot: &'a mut Option<(PathBuf, Session)>,
    path: &Path,
) -> Result<&'a mut Session, String> {
    let needs_load = match slot {
        Some((p, _)) => p != path,
        None => true,
    };
    if needs_load {
        *slot = Some((path.to_path_buf(), load_session(path)?));
    }
    Ok(&mut slot.as_mut().unwrap().1)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-25.0, 25.0)).exp())
}

/// Bilinear resize of a single-channel f32 plane `[sh, sw]` -> `[dh, dw]`.
fn resize_plane_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut dst = vec![0.0f32; dw * dh];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let v00 = src[y0 * sw + x0];
            let v01 = src[y0 * sw + x1];
            let v10 = src[y1 * sw + x0];
            let v11 = src[y1 * sw + x1];
            let top = v00 * (1.0 - wx) + v01 * wx;
            let bot = v10 * (1.0 - wx) + v11 * wx;
            dst[y * dw + x] = top * (1.0 - wy) + bot * wy;
        }
    }
    dst
}

/// Fast separable box mean filter (`radius` half-width) for pure-Rust Guided Filter.
fn box_filter_f32(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    // Horizontal pass
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let mut acc = 0.0f32;
        let mut cnt = 0usize;
        let init_end = radius.min(w - 1);
        for &v in row.iter().take(init_end + 1) {
            acc += v;
            cnt += 1;
        }
        for x in 0..w {
            tmp[y * w + x] = acc / cnt as f32;
            let add_x = x + radius + 1;
            if add_x < w {
                acc += row[add_x];
                cnt += 1;
            }
            if x >= radius {
                acc -= row[x - radius];
                cnt -= 1;
            }
        }
    }
    // Vertical pass
    for x in 0..w {
        let mut acc = 0.0f32;
        let mut cnt = 0usize;
        let init_end = radius.min(h - 1);
        for y in 0..=init_end {
            acc += tmp[y * w + x];
            cnt += 1;
        }
        for y in 0..h {
            dst[y * w + x] = acc / cnt as f32;
            let add_y = y + radius + 1;
            if add_y < h {
                acc += tmp[add_y * w + x];
                cnt += 1;
            }
            if y >= radius {
                acc -= tmp[(y - radius) * w + x];
                cnt -= 1;
            }
        }
    }
    dst
}

/// Edge-preserving grayscale Guided Filter (He et al.) snapping upsampled alpha masks to crisp RGB edges.
/// Automatically downsamples very high-resolution images (> ~3.8 MP) to bound peak RAM usage.
pub fn fast_guided_filter(
    guide: &RgbaImage,
    src_prob: &[f32],
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    let (w_u, h_u) = guide.dimensions();
    let (w, h) = (w_u as usize, h_u as usize);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let n = w * h;
    if n > GF_MAX_PIXELS {
        let scale = (GF_MAX_PIXELS as f32 / n as f32).sqrt();
        let sw = ((w as f32 * scale).round() as usize).max(1);
        let sh = ((h as f32 * scale).round() as usize).max(1);
        let small_guide =
            image::imageops::resize(guide, sw as u32, sh as u32, FilterType::Triangle);
        let small_prob = resize_plane_bilinear(src_prob, w, h, sw, sh);
        let small_r = ((radius as f32 * scale).round() as usize).max(2);
        let small_out = fast_guided_filter_raw(&small_guide, &small_prob, small_r, eps);
        return resize_plane_bilinear(&small_out, sw, sh, w, h);
    }
    fast_guided_filter_raw(guide, src_prob, radius, eps)
}

fn fast_guided_filter_raw(
    guide: &RgbaImage,
    src_prob: &[f32],
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    let (w_u, h_u) = guide.dimensions();
    let (w, h) = (w_u as usize, h_u as usize);
    let n = w * h;
    let mut g = vec![0.0f32; n];
    let mut gi = vec![0.0f32; n];
    let mut gp = vec![0.0f32; n];
    for (i, p) in guide.pixels().enumerate() {
        let lum = (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0;
        g[i] = lum;
        gi[i] = lum * lum;
        gp[i] = lum * src_prob[i];
    }
    let m_i = box_filter_f32(&g, w, h, radius);
    let m_p = box_filter_f32(src_prob, w, h, radius);
    let m_ii = box_filter_f32(&gi, w, h, radius);
    let m_ip = box_filter_f32(&gp, w, h, radius);
    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for i in 0..n {
        let var_i = (m_ii[i] - m_i[i] * m_i[i]).max(0.0);
        let cov_ip = m_ip[i] - m_i[i] * m_p[i];
        a[i] = cov_ip / (var_i + eps);
        b[i] = m_p[i] - a[i] * m_i[i];
    }
    let m_a = box_filter_f32(&a, w, h, radius);
    let m_b = box_filter_f32(&b, w, h, radius);
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = (m_a[i] * g[i] + m_b[i]).clamp(0.0, 1.0);
    }
    out
}

fn plane_to_gray_u8(plane: &[f32], w: u32, h: u32) -> GrayImage {
    let mut out = GrayImage::new(w, h);
    for (i, p) in out.pixels_mut().enumerate() {
        *p = Luma([(plane[i].clamp(0.0, 1.0) * 255.0).round() as u8]);
    }
    out
}

fn preprocess_nchw(img: &RgbaImage, size: u32, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let rsz = image::imageops::resize(img, size, size, FilterType::Triangle);
    let s = size as usize;
    let hw = s * s;
    let mut out = vec![0.0f32; 3 * hw];
    for (i, px) in rsz.pixels().enumerate() {
        out[i] = (px[0] as f32 / 255.0 - mean[0]) / std[0];
        out[hw + i] = (px[1] as f32 / 255.0 - mean[1]) / std[1];
        out[2 * hw + i] = (px[2] as f32 / 255.0 - mean[2]) / std[2];
    }
    out
}

fn sobel_mag_256(rgb256: &RgbaImage) -> Vec<f32> {
    let (w, h) = (256usize, 256usize);
    let mut gray = vec![0.0f32; w * h];
    for (i, px) in rgb256.pixels().enumerate() {
        gray[i] = (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32) / 255.0;
    }
    let at = |x: isize, y: isize| -> f32 {
        let cx = x.clamp(0, (w - 1) as isize) as usize;
        let cy = y.clamp(0, (h - 1) as isize) as usize;
        gray[cy * w + cx]
    };
    let mut mag = vec![0.0f32; w * h];
    for y in 0..h as isize {
        for x in 0..w as isize {
            let gx = -at(x - 1, y - 1) + at(x + 1, y - 1) - 2.0 * at(x - 1, y) + 2.0 * at(x + 1, y)
                - at(x - 1, y + 1)
                + at(x + 1, y + 1);
            let gy = -at(x - 1, y - 1) - 2.0 * at(x, y - 1) - at(x + 1, y - 1)
                + at(x - 1, y + 1)
                + 2.0 * at(x, y + 1)
                + at(x + 1, y + 1);
            mag[y as usize * w + x as usize] = (gx * gx + gy * gy).sqrt().clamp(0.0, 2.0);
        }
    }
    mag
}

fn run_birefnet(src: &RgbaImage, model_path: &Path) -> Result<GrayImage, String> {
    let (ow, oh) = src.dimensions();
    let inp = preprocess_nchw(src, 1024, IMAGENET_MEAN, IMAGENET_STD);
    let tensor = Tensor::from_array(([1usize, 3, 1024, 1024], inp))
        .map_err(|e| format!("birefnet tensor: {e}"))?;
    let prob1024: Vec<f32> = {
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        let sess = ensure_slot(&mut guard.birefnet, model_path)?;
        let outs = sess
            .run(ort::inputs!["input_image" => tensor])
            .map_err(|e| format!("birefnet run: {e}"))?;
        let (_, slice) = outs["output_image"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("birefnet extract: {e}"))?;
        let mut mn = f32::MAX;
        let mut mx = f32::MIN;
        for &v in slice {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        let need_sig = mn < -0.05 || mx > 1.05;
        if need_sig {
            slice.iter().map(|&v| sigmoid(v)).collect()
        } else {
            slice.iter().map(|&v| v.clamp(0.0, 1.0)).collect()
        }
    };
    let full = resize_plane_bilinear(&prob1024, 1024, 1024, ow as usize, oh as usize);
    Ok(plane_to_gray_u8(&full, ow, oh))
}

fn run_focalraw_v4(src: &RgbaImage, inv: &ModelInventory) -> Result<GrayImage, String> {
    let isnet_p = inv
        .isnet
        .as_deref()
        .ok_or("missing isnet-general-use.onnx")?;
    let sam_p = inv
        .sam_encoder
        .as_deref()
        .ok_or("missing mobile_sam_encoder.onnx")?;
    let dec_p = inv
        .focalraw_v4
        .as_deref()
        .ok_or("missing focalraw_decoder_v4.onnx")?;
    let (ow, oh) = src.dimensions();

    // 1. ISNet base mask (1024x1024, mean=[0.485,0.456,0.406], std=[1,1,1])
    let is_inp = preprocess_nchw(src, 1024, IMAGENET_MEAN, [1.0, 1.0, 1.0]);
    let is_tensor = Tensor::from_array(([1usize, 3, 1024, 1024], is_inp))
        .map_err(|e| format!("isnet tensor: {e}"))?;
    let is_1024: Vec<f32> = {
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        let sess = ensure_slot(&mut guard.isnet, isnet_p)?;
        let outs = sess
            .run(ort::inputs!["input_image" => is_tensor])
            .map_err(|e| format!("isnet run: {e}"))?;
        let (_, slice) = outs["output_image"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("isnet extract: {e}"))?;
        let mut mn = f32::MAX;
        let mut mx = f32::MIN;
        for &v in slice {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        let span = (mx - mn).max(1e-6);
        slice
            .iter()
            .map(|&v| ((v - mn) / span).clamp(0.0, 1.0))
            .collect()
    };

    // 2. MobileSAM image encoder (longest side 1024, HWC float32 [0..255])
    let scale = 1024.0 / ow.max(oh).max(1) as f32;
    let sw = (ow as f32 * scale).round().max(1.0) as u32;
    let sh = (oh as f32 * scale).round().max(1.0) as u32;
    let sam_img = image::imageops::resize(src, sw, sh, FilterType::Triangle);
    let mut sam_hwc = Vec::with_capacity((sw * sh * 3) as usize);
    for px in sam_img.pixels() {
        sam_hwc.push(px[0] as f32);
        sam_hwc.push(px[1] as f32);
        sam_hwc.push(px[2] as f32);
    }
    let sam_tensor = Tensor::from_array(([sh as usize, sw as usize, 3], sam_hwc))
        .map_err(|e| format!("sam tensor: {e}"))?;
    let emb: Vec<f32> = {
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        let sess = ensure_slot(&mut guard.sam_enc, sam_p)?;
        let outs = sess
            .run(ort::inputs!["input_image" => sam_tensor])
            .map_err(|e| format!("sam run: {e}"))?;
        let (_, slice) = outs["image_embeddings"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("sam extract: {e}"))?;
        slice.to_vec()
    };

    // 3. Build img5_256 = [R, G, B, Sobel, ISNet] and base_logit_256
    let rgb256 = image::imageops::resize(src, 256, 256, FilterType::Triangle);
    let sobel = sobel_mag_256(&rgb256);
    let is256 = resize_plane_bilinear(&is_1024, 1024, 1024, 256, 256);
    let hw = 256 * 256;
    let mut img5 = vec![0.0f32; 5 * hw];
    let mut base_logit = vec![0.0f32; hw];
    for (i, px) in rgb256.pixels().enumerate() {
        img5[i] = px[0] as f32 / 255.0;
        img5[hw + i] = px[1] as f32 / 255.0;
        img5[2 * hw + i] = px[2] as f32 / 255.0;
        img5[3 * hw + i] = sobel[i];
        img5[4 * hw + i] = is256[i];
        let p = is256[i].clamp(1e-4, 1.0 - 1e-4);
        base_logit[i] = (p / (1.0 - p)).ln();
    }

    let t_emb =
        Tensor::from_array(([1usize, 256, 64, 64], emb)).map_err(|e| format!("dec emb: {e}"))?;
    let t_img5 =
        Tensor::from_array(([1usize, 5, 256, 256], img5)).map_err(|e| format!("dec img5: {e}"))?;
    let t_bl = Tensor::from_array(([1usize, 1, 256, 256], base_logit))
        .map_err(|e| format!("dec bl: {e}"))?;

    let prob256: Vec<f32> = {
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        let sess = ensure_slot(&mut guard.dec_v4, dec_p)?;
        let outs = sess
            .run(ort::inputs!["sam_emb" => t_emb, "img5_256" => t_img5, "base_logit_256" => t_bl])
            .map_err(|e| format!("dec run: {e}"))?;
        let (_, slice) = outs["refined_logit_256"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("dec extract: {e}"))?;
        slice.iter().map(|&v| sigmoid(v)).collect()
    };

    // 4. Upsample + edge-preserving Guided Filter at native resolution (bounded RAM)
    let up = resize_plane_bilinear(&prob256, 256, 256, ow as usize, oh as usize);
    let refined = fast_guided_filter(src, &up, 4, 1e-3);
    Ok(plane_to_gray_u8(&refined, ow, oh))
}

fn img_fingerprint(src: &RgbaImage) -> u64 {
    let (w, h) = src.dimensions();
    let mut hsh: u64 = 0xcbf2_9ce4_8422_2325 ^ ((w as u64) << 32) ^ (h as u64);
    let raw = src.as_raw();
    let step = (raw.len() / 256).max(1);
    for &b in raw.iter().step_by(step) {
        hsh ^= b as u64;
        hsh = hsh.wrapping_mul(0x0100_0000_01b3);
    }
    hsh
}

fn get_or_compute_sam_emb(src: &RgbaImage, sam_p: &Path) -> Result<Vec<f32>, String> {
    let (ow, oh) = src.dimensions();
    let fp = img_fingerprint(src);
    {
        let guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cfp, cw, ch, ref emb)) = guard.sam_emb_cache {
            if cfp == fp && cw == ow && ch == oh {
                return Ok(emb.clone());
            }
        }
    }
    let scale = 1024.0 / ow.max(oh).max(1) as f32;
    let sw = (ow as f32 * scale).round().max(1.0) as u32;
    let sh = (oh as f32 * scale).round().max(1.0) as u32;
    let sam_img = image::imageops::resize(src, sw, sh, FilterType::Triangle);
    let mut sam_hwc = Vec::with_capacity((sw * sh * 3) as usize);
    for px in sam_img.pixels() {
        sam_hwc.push(px[0] as f32);
        sam_hwc.push(px[1] as f32);
        sam_hwc.push(px[2] as f32);
    }
    let sam_tensor = Tensor::from_array(([sh as usize, sw as usize, 3], sam_hwc))
        .map_err(|e| format!("sam tensor: {e}"))?;
    let emb: Vec<f32> = {
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        let v: Vec<f32> = {
            let sess = ensure_slot(&mut guard.sam_enc, sam_p)?;
            let outs = sess
                .run(ort::inputs!["input_image" => sam_tensor])
                .map_err(|e| format!("sam run: {e}"))?;
            let (_, slice) = outs["image_embeddings"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("sam extract: {e}"))?;
            slice.to_vec()
        };
        guard.sam_emb_cache = Some((fp, ow, oh, v.clone()));
        v
    };
    Ok(emb)
}

/// ADE20K semantic class mask selection via SegFormer-B2 (`segformer_b2_ade_q.onnx`).
/// Returns `(mask, area_pct, elapsed_ms)`.
pub fn run_segformer_class(
    src: &RgbaImage,
    class: SegClass,
) -> Result<(GrayImage, f32, f32), String> {
    let t0 = Instant::now();
    let inv = discover_models();
    let p = inv
        .segformer
        .as_deref()
        .ok_or("segformer_b2_ade_q.onnx not found")?;
    let (ow, oh) = src.dimensions();
    let inp = preprocess_nchw(src, 512, IMAGENET_MEAN, IMAGENET_STD);
    let tensor = Tensor::from_array(([1usize, 3, 512, 512], inp))
        .map_err(|e| format!("segformer tensor: {e}"))?;
    let target_id = class.ade_id();
    let (lh, lw, prob_small): (usize, usize, Vec<f32>) = {
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        let sess = ensure_slot(&mut guard.segformer, p)?;
        let outs = sess
            .run(ort::inputs!["pixel_values" => tensor])
            .map_err(|e| format!("segformer run: {e}"))?;
        let (shape, slice) = outs["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("segformer extract: {e}"))?;
        if shape.len() != 4 {
            return Err(format!("segformer unexpected shape: {shape:?}"));
        }
        let num_cls = shape[1] as usize;
        let lh = shape[2] as usize;
        let lw = shape[3] as usize;
        if target_id >= num_cls {
            return Err(format!("segformer class {target_id} >= {num_cls}"));
        }
        let hw = lh * lw;
        let mut prob = vec![0.0f32; hw];
        for i in 0..hw {
            let mut mx = f32::NEG_INFINITY;
            for c in 0..num_cls {
                let v = slice[c * hw + i];
                if v > mx {
                    mx = v;
                }
            }
            let mut denom = 0.0f32;
            for c in 0..num_cls {
                denom += (slice[c * hw + i] - mx).exp();
            }
            let num = (slice[target_id * hw + i] - mx).exp();
            prob[i] = (num / denom.max(1e-9)).clamp(0.0, 1.0);
        }
        (lh, lw, prob)
    };
    let up = resize_plane_bilinear(&prob_small, lw, lh, ow as usize, oh as usize);
    let smooth = box_filter_f32(&up, ow as usize, oh as usize, 2);
    let guided = fast_guided_filter(src, &smooth, 5, 1.5e-3);
    let refined = remove_small_islands_f32(&guided, ow as usize, oh as usize, 48, &[]);
    let mask = plane_to_gray_u8(&refined, ow, oh);
    let fg = mask.pixels().filter(|px| px[0] >= 128).count();
    let pct = fg as f32 * 100.0 / (ow.max(1) * oh.max(1)) as f32;
    Ok((mask, pct, t0.elapsed().as_secs_f32() * 1000.0))
}

/// Offline object removal via LaMa ONNX (`lama_fp32.onnx`).
/// Erase pixels where `erase_mask >= 128`; unmasked pixels remain exact with a soft feathered seam.
pub fn run_lama_inpaint(
    src: &RgbaImage,
    erase_mask: &GrayImage,
) -> Result<(RgbaImage, f32), String> {
    let t0 = Instant::now();
    let inv = discover_models();
    let p = inv.lama.as_deref().ok_or("lama_fp32.onnx not found")?;
    let (ow, oh) = src.dimensions();
    if erase_mask.dimensions() != (ow, oh) {
        return Err("erase mask size does not match image".into());
    }
    let img_512 = image::imageops::resize(src, 512, 512, FilterType::Triangle);
    let msk_512 = image::imageops::resize(erase_mask, 512, 512, FilterType::Nearest);
    let hw = 512 * 512;
    let mut x_img = vec![0.0f32; 3 * hw];
    let mut x_msk = vec![0.0f32; hw];
    for (i, px) in img_512.pixels().enumerate() {
        x_img[i] = px[0] as f32 / 255.0;
        x_img[hw + i] = px[1] as f32 / 255.0;
        x_img[2 * hw + i] = px[2] as f32 / 255.0;
    }
    for (i, px) in msk_512.pixels().enumerate() {
        x_msk[i] = if px[0] >= 128 { 1.0 } else { 0.0 };
    }
    let t_img = Tensor::from_array(([1usize, 3, 512, 512], x_img))
        .map_err(|e| format!("lama img tensor: {e}"))?;
    let t_msk = Tensor::from_array(([1usize, 1, 512, 512], x_msk))
        .map_err(|e| format!("lama mask tensor: {e}"))?;
    let out_planes: [Vec<f32>; 3] = {
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        let sess = ensure_slot(&mut guard.lama, p)?;
        let outs = sess
            .run(ort::inputs!["image" => t_img, "mask" => t_msk])
            .map_err(|e| format!("lama run: {e}"))?;
        let (_, slice) = outs["output"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("lama extract: {e}"))?;
        let vmax = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let scale = if vmax <= 1.5 { 255.0 } else { 1.0 };
        let r = slice[0..hw]
            .iter()
            .map(|&v| (v * scale).clamp(0.0, 255.0))
            .collect();
        let g = slice[hw..2 * hw]
            .iter()
            .map(|&v| (v * scale).clamp(0.0, 255.0))
            .collect();
        let b = slice[2 * hw..3 * hw]
            .iter()
            .map(|&v| (v * scale).clamp(0.0, 255.0))
            .collect();
        [r, g, b]
    };
    let r_full = resize_plane_bilinear(&out_planes[0], 512, 512, ow as usize, oh as usize);
    let g_full = resize_plane_bilinear(&out_planes[1], 512, 512, ow as usize, oh as usize);
    let b_full = resize_plane_bilinear(&out_planes[2], 512, 512, ow as usize, oh as usize);
    let alpha_raw: Vec<f32> = erase_mask
        .pixels()
        .map(|px| if px[0] >= 128 { 1.0 } else { 0.0 })
        .collect();
    let alpha_soft = box_filter_f32(&alpha_raw, ow as usize, oh as usize, 3);
    let mut out = src.clone();
    for (i, px) in out.pixels_mut().enumerate() {
        let a = alpha_soft[i].clamp(0.0, 1.0);
        if a > 0.001 {
            px[0] = (px[0] as f32 * (1.0 - a) + r_full[i] * a)
                .round()
                .clamp(0.0, 255.0) as u8;
            px[1] = (px[1] as f32 * (1.0 - a) + g_full[i] * a)
                .round()
                .clamp(0.0, 255.0) as u8;
            px[2] = (px[2] as f32 * (1.0 - a) + b_full[i] * a)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
    Ok((out, t0.elapsed().as_secs_f32() * 1000.0))
}

/// Interactive click-prompt object selection via MobileSAM (`mobile_sam_encoder` + `mobile_sam_decoder`).
/// `points`: normalized `(x_01, y_01, label)` where `label == 1` is foreground, `0` is background.
/// Reuses cached encoder embedding on repeated clicks for the same image.
/// Check if `prev` is a strict non-empty prefix of `cur` (safe interactive SAM mask reuse).
fn is_strict_point_prefix(prev: &[(f32, f32, i32)], cur: &[(f32, f32, i32)]) -> bool {
    if prev.is_empty() || cur.len() <= prev.len() {
        return false;
    }
    prev.iter()
        .zip(cur.iter())
        .all(|(a, b)| (a.0 - b.0).abs() < 1e-5 && (a.1 - b.1).abs() < 1e-5 && a.2 == b.2)
}

/// Remove tiny disconnected foreground islands via 4-connected BFS.
/// - Components containing any positive click point (`label == 1`) are always preserved.
/// - Components containing negative click points (`label == 0`) with no positive point are removed.
/// - Otherwise, components smaller than `min_px` are zeroed out (both probability & alpha).
pub fn remove_small_islands_f32(
    prob: &[f32],
    w: usize,
    h: usize,
    min_px: usize,
    points: &[(f32, f32, i32)],
) -> Vec<f32> {
    let n = w * h;
    if n == 0 || prob.len() < n {
        return prob.to_vec();
    }
    let mut visited = vec![false; n];
    let mut out = prob.to_vec();
    let mut queue = Vec::new();
    let mut comp = Vec::new();

    // Map click points to pixel indices
    let mut pos_idx = vec![false; n];
    let mut neg_idx = vec![false; n];
    for &(xn, yn, lbl) in points {
        let px = (xn.clamp(0.0, 1.0) * (w.saturating_sub(1) as f32)).round() as usize;
        let py = (yn.clamp(0.0, 1.0) * (h.saturating_sub(1) as f32)).round() as usize;
        let idx = py.min(h - 1) * w + px.min(w - 1);
        if lbl == 0 {
            neg_idx[idx] = true;
        } else {
            pos_idx[idx] = true;
        }
    }

    let has_pos_pts = points.iter().any(|p| p.2 != 0);
    let mut best_comp_size = 0usize;
    let mut comps_meta: Vec<(Vec<usize>, bool, bool)> = Vec::new();

    for i in 0..n {
        if visited[i] || prob[i] < 0.5 {
            continue;
        }
        queue.clear();
        comp.clear();
        visited[i] = true;
        queue.push(i);
        let mut head = 0;
        let mut has_pos = false;
        let mut has_neg = false;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            comp.push(u);
            if pos_idx[u] {
                has_pos = true;
            }
            if neg_idx[u] {
                has_neg = true;
            }
            let x = u % w;
            let y = u / w;
            if x > 0 {
                let v = u - 1;
                if !visited[v] && prob[v] >= 0.5 {
                    visited[v] = true;
                    queue.push(v);
                }
            }
            if x + 1 < w {
                let v = u + 1;
                if !visited[v] && prob[v] >= 0.5 {
                    visited[v] = true;
                    queue.push(v);
                }
            }
            if y > 0 {
                let v = u - w;
                if !visited[v] && prob[v] >= 0.5 {
                    visited[v] = true;
                    queue.push(v);
                }
            }
            if y + 1 < h {
                let v = u + w;
                if !visited[v] && prob[v] >= 0.5 {
                    visited[v] = true;
                    queue.push(v);
                }
            }
        }
        if comp.len() > best_comp_size {
            best_comp_size = comp.len();
        }
        comps_meta.push((comp.clone(), has_pos, has_neg));
    }

    for (pixels, has_pos, has_neg) in comps_meta {
        let drop = if has_pos {
            false
        } else if has_pos_pts {
            // Positive clicks were provided: drop components containing negative click or tiny disconnected specks
            has_neg || pixels.len() < min_px.max(best_comp_size / 250)
        } else {
            has_neg || pixels.len() < min_px
        };
        if drop {
            for idx in pixels {
                out[idx] = 0.0;
            }
        }
    }
    out
}

fn smoothstep01(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Interactive mask refinement (edge-preserving Guided Filter + threshold shift + edge softness + island cleanup).
/// - `shift`: `-0.4..=0.4` (positive expands mask, negative tightens mask).
/// - `softness`: `0.5..=3.0` (smaller = crisper edge, larger = softer feather).
pub fn refine_mask_guided(
    src: &RgbaImage,
    raw_mask: &GrayImage,
    radius: usize,
    eps: f32,
    shift: f32,
    softness: f32,
    clean_islands: bool,
) -> GrayImage {
    let (ow, oh) = src.dimensions();
    let (mw, mh) = raw_mask.dimensions();
    if ow == 0 || oh == 0 {
        return raw_mask.clone();
    }
    let prob: Vec<f32> = if mw == ow && mh == oh {
        raw_mask.pixels().map(|p| p[0] as f32 / 255.0).collect()
    } else {
        let src_p: Vec<f32> = raw_mask.pixels().map(|p| p[0] as f32 / 255.0).collect();
        resize_plane_bilinear(&src_p, mw as usize, mh as usize, ow as usize, oh as usize)
    };
    let smooth = box_filter_f32(&prob, ow as usize, oh as usize, 1);
    let r = radius.clamp(1, 16);
    let e = eps.clamp(1e-5, 0.05);
    let guided = fast_guided_filter(src, &smooth, r, e);

    let half = (0.12 * softness.clamp(0.3, 4.0)).clamp(0.03, 0.48);
    let center = (0.5 - shift.clamp(-0.4, 0.4)).clamp(0.05, 0.95);
    let lo = (center - half).clamp(0.0, 0.98);
    let hi = (center + half).clamp(lo + 0.01, 1.0);
    let inv = 1.0 / (hi - lo);

    let mut adj: Vec<f32> = guided
        .iter()
        .map(|&p| smoothstep01((p - lo) * inv))
        .collect();
    if clean_islands {
        let min_px = ((ow as usize * oh as usize) / 20_000).clamp(32, 400);
        adj = remove_small_islands_f32(&adj, ow as usize, oh as usize, min_px, &[]);
    }
    plane_to_gray_u8(&adj, ow, oh)
}

/// Edge color decontamination (de-halo): pulls RGB from opaque foreground pixels (`alpha >= 245`)
/// into semi-transparent boundary pixels (`8 < alpha < 245`) over `passes` iterations.
/// Interior opaque pixels remain bit-exact.
pub fn decontaminate_edges(src: &RgbaImage, mask: &GrayImage, passes: usize) -> RgbaImage {
    let (ow, oh) = src.dimensions();
    let (w, h) = (ow as usize, oh as usize);
    if w == 0 || h == 0 || mask.dimensions() != (ow, oh) || passes == 0 {
        return src.clone();
    }
    let n = w * h;
    let mut col = vec![[0.0f32; 3]; n];
    let mut valid = vec![false; n];
    let mut alpha_u8 = vec![0u8; n];
    for (i, (px, mp)) in src.pixels().zip(mask.pixels()).enumerate() {
        alpha_u8[i] = mp[0];
        col[i] = [px[0] as f32, px[1] as f32, px[2] as f32];
        valid[i] = mp[0] >= 245;
    }
    let mut next_col = col.clone();
    let mut next_valid = valid.clone();
    for _ in 0..passes.clamp(1, 6) {
        let mut changed = false;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if valid[i] || alpha_u8[i] <= 4 {
                    continue;
                }
                let mut sr = 0.0f32;
                let mut sg = 0.0f32;
                let mut sb = 0.0f32;
                let mut cnt = 0.0f32;
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(h - 1);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let ni = ny * w + nx;
                        if valid[ni] {
                            sr += col[ni][0];
                            sg += col[ni][1];
                            sb += col[ni][2];
                            cnt += 1.0;
                        }
                    }
                }
                if cnt > 0.0 {
                    next_col[i] = [sr / cnt, sg / cnt, sb / cnt];
                    next_valid[i] = true;
                    changed = true;
                }
            }
        }
        col.copy_from_slice(&next_col);
        valid.copy_from_slice(&next_valid);
        if !changed {
            break;
        }
    }
    let mut out = src.clone();
    for (i, px) in out.pixels_mut().enumerate() {
        let a = alpha_u8[i];
        if a > 8 && a < 245 && valid[i] {
            let blend = ((245.0 - a as f32) / 237.0).clamp(0.0, 1.0);
            px[0] = (px[0] as f32 * (1.0 - blend) + col[i][0] * blend)
                .round()
                .clamp(0.0, 255.0) as u8;
            px[1] = (px[1] as f32 * (1.0 - blend) + col[i][1] * blend)
                .round()
                .clamp(0.0, 255.0) as u8;
            px[2] = (px[2] as f32 * (1.0 - blend) + col[i][2] * blend)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
    out
}

pub fn run_sam_click(
    src: &RgbaImage,
    points: &[(f32, f32, i32)],
) -> Result<(GrayImage, f32, f32), String> {
    if points.is_empty() {
        return Err("at least one click point is required".into());
    }
    let t0 = Instant::now();
    let inv = discover_models();
    let enc_p = inv
        .sam_encoder
        .as_deref()
        .ok_or("mobile_sam_encoder.onnx not found")?;
    let dec_p = inv
        .sam_decoder
        .as_deref()
        .ok_or("mobile_sam_decoder.onnx not found")?;
    let (ow, oh) = src.dimensions();
    let fp = img_fingerprint(src);
    let emb = get_or_compute_sam_emb(src, enc_p)?;

    // Reuse cached 256x256 low-res mask logits ONLY when prev_points is a strict prefix on the same image
    let prev_lowres: Option<Vec<f32>> = {
        let guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        match guard.sam_lowres_cache {
            Some((cfp, cw, ch, ref prev_pts, ref lr))
                if cfp == fp
                    && cw == ow
                    && ch == oh
                    && lr.len() == 256 * 256
                    && is_strict_point_prefix(prev_pts, points) =>
            {
                Some(lr.clone())
            }
            _ => None,
        }
    };
    let has_prev = if prev_lowres.is_some() {
        1.0f32
    } else {
        0.0f32
    };
    let mask_in_vec = prev_lowres.unwrap_or_else(|| vec![0.0f32; 256 * 256]);

    let scale = 1024.0 / ow.max(oh).max(1) as f32;
    let n = points.len() + 1;
    let mut coords = Vec::with_capacity(n * 2);
    let mut labels = Vec::with_capacity(n);
    for &(xn, yn, lbl) in points {
        coords.push(xn.clamp(0.0, 1.0) * ow as f32 * scale);
        coords.push(yn.clamp(0.0, 1.0) * oh as f32 * scale);
        labels.push(if lbl == 0 { 0.0f32 } else { 1.0f32 });
    }
    coords.push(0.0);
    coords.push(0.0);
    labels.push(-1.0);

    let t_emb =
        Tensor::from_array(([1usize, 256, 64, 64], emb)).map_err(|e| format!("sam emb: {e}"))?;
    let t_pts =
        Tensor::from_array(([1usize, n, 2], coords)).map_err(|e| format!("sam pts: {e}"))?;
    let t_lbl = Tensor::from_array(([1usize, n], labels)).map_err(|e| format!("sam lbl: {e}"))?;
    let t_msk_in = Tensor::from_array(([1usize, 1, 256, 256], mask_in_vec))
        .map_err(|e| format!("sam msk_in: {e}"))?;
    let t_has =
        Tensor::from_array(([1usize], vec![has_prev])).map_err(|e| format!("sam has: {e}"))?;
    let t_sz = Tensor::from_array(([2usize], vec![oh as f32, ow as f32]))
        .map_err(|e| format!("sam orig_sz: {e}"))?;

    let (mask_vec, iou_pred, lowres_out): (Vec<f32>, f32, Vec<f32>) = {
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        let sess = ensure_slot(&mut guard.sam_dec, dec_p)?;
        let outs = sess
            .run(ort::inputs![
                "image_embeddings" => t_emb,
                "point_coords" => t_pts,
                "point_labels" => t_lbl,
                "mask_input" => t_msk_in,
                "has_mask_input" => t_has,
                "orig_im_size" => t_sz
            ])
            .map_err(|e| format!("sam dec run: {e}"))?;
        let (_, i_slice) = outs["iou_predictions"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("sam dec iou: {e}"))?;
        let mut best_k = 0usize;
        let mut best_iou = f32::NEG_INFINITY;
        for (k, &sc) in i_slice.iter().enumerate() {
            if sc > best_iou {
                best_iou = sc;
                best_k = k;
            }
        }
        let iou = if best_iou.is_finite() { best_iou } else { 0.0 };
        let hw = (ow * oh) as usize;
        let (_, m_slice) = outs["masks"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("sam dec masks: {e}"))?;
        let off = best_k * hw;
        let m = if off + hw <= m_slice.len() {
            m_slice[off..off + hw].to_vec()
        } else {
            m_slice.iter().take(hw).copied().collect()
        };
        let lr = outs
            .get("low_res_masks")
            .and_then(|v| v.try_extract_tensor::<f32>().ok())
            .and_then(|(_, ls)| {
                let lhw = 256 * 256;
                let loff = best_k * lhw;
                if loff + lhw <= ls.len() {
                    Some(ls[loff..loff + lhw].to_vec())
                } else if ls.len() >= lhw {
                    Some(ls[..lhw].to_vec())
                } else {
                    None
                }
            })
            .unwrap_or_default();
        (m, iou, lr)
    };
    if lowres_out.len() == 256 * 256 {
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        guard.sam_lowres_cache = Some((fp, ow, oh, points.to_vec(), lowres_out));
    }
    let prob: Vec<f32> = mask_vec.iter().map(|&v| sigmoid(v)).collect();
    let guided = fast_guided_filter(src, &prob, 4, 1e-3);
    let min_px = ((ow as usize * oh as usize) / 15_000).clamp(48, 500);
    let cleaned = remove_small_islands_f32(&guided, ow as usize, oh as usize, min_px, points);
    let mask = plane_to_gray_u8(&cleaned, ow, oh);
    Ok((mask, iou_pred, t0.elapsed().as_secs_f32() * 1000.0))
}

struct ClipBpe {
    vocab: std::collections::HashMap<String, i64>,
    ranks: std::collections::HashMap<(String, String), usize>,
    bos: i64,
    eos: i64,
}

impl ClipBpe {
    fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("clip tok read: {e}"))?;
        let v: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| format!("clip tok json: {e}"))?;
        let vocab_obj = v
            .pointer("/model/vocab")
            .and_then(|x| x.as_object())
            .ok_or("missing /model/vocab")?;
        let mut vocab = std::collections::HashMap::with_capacity(vocab_obj.len());
        for (k, id) in vocab_obj {
            if let Some(n) = id.as_i64() {
                vocab.insert(k.clone(), n);
            }
        }
        let merges_arr = v
            .pointer("/model/merges")
            .and_then(|x| x.as_array())
            .ok_or("missing /model/merges")?;
        let mut ranks = std::collections::HashMap::with_capacity(merges_arr.len());
        for (idx, item) in merges_arr.iter().enumerate() {
            if let Some(s) = item.as_str() {
                let mut parts = s.split_whitespace();
                if let (Some(a), Some(b)) = (parts.next(), parts.next()) {
                    ranks.insert((a.to_string(), b.to_string()), idx);
                }
            } else if let Some(pair) = item.as_array() {
                if pair.len() == 2 {
                    if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                        ranks.insert((a.to_string(), b.to_string()), idx);
                    }
                }
            }
        }
        let bos = *vocab
            .get("<|startoftext|>")
            .ok_or("missing <|startoftext|>")?;
        let eos = *vocab.get("<|endoftext|>").ok_or("missing <|endoftext|>")?;
        Ok(Self {
            vocab,
            ranks,
            bos,
            eos,
        })
    }

    fn bpe(&self, word: &str) -> Vec<String> {
        let chars: Vec<char> = word.chars().collect();
        if chars.is_empty() {
            return Vec::new();
        }
        let mut toks: Vec<String> = chars[..chars.len() - 1]
            .iter()
            .map(|c| c.to_string())
            .collect();
        toks.push(format!("{}</w>", chars[chars.len() - 1]));
        while toks.len() > 1 {
            let mut best_idx = None;
            let mut best_rank = usize::MAX;
            for i in 0..toks.len() - 1 {
                if let Some(&r) = self.ranks.get(&(toks[i].clone(), toks[i + 1].clone())) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(bi) = best_idx else { break };
            let merged = format!("{}{}", toks[bi], toks[bi + 1]);
            toks.splice(bi..=bi + 1, [merged]);
        }
        toks
    }

    fn encode(&self, text: &str, max_len: usize) -> (Vec<i64>, Vec<i64>) {
        let mut ids = vec![self.bos];
        for raw_w in text
            .to_ascii_lowercase()
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
        {
            if raw_w.is_empty() {
                continue;
            }
            for t in self.bpe(raw_w) {
                if let Some(&id) = self.vocab.get(&t) {
                    ids.push(id);
                }
            }
        }
        ids.push(self.eos);
        if ids.len() > max_len {
            ids.truncate(max_len);
            if let Some(last) = ids.last_mut() {
                *last = self.eos;
            }
        }
        let att_len = ids.len();
        let mut mask = vec![1i64; att_len];
        while ids.len() < max_len {
            ids.push(0);
            mask.push(0);
        }
        (ids, mask)
    }
}

fn clip_tok(path: &Path) -> Result<&'static ClipBpe, String> {
    static TOK: OnceLock<Result<ClipBpe, String>> = OnceLock::new();
    TOK.get_or_init(|| ClipBpe::load(path))
        .as_ref()
        .map_err(Clone::clone)
}

/// Open-vocabulary text-prompt mask selection via CLIPSeg (`clipseg_q.onnx` + `clipseg_tokenizer.json`).
/// Returns `(mask, area_pct, elapsed_ms)`.
pub fn run_clipseg_text(src: &RgbaImage, prompt: &str) -> Result<(GrayImage, f32, f32), String> {
    let clean = prompt.trim();
    if clean.is_empty() {
        return Err("prompt is empty".into());
    }
    let t0 = Instant::now();
    let inv = discover_models();
    let m_p = inv.clipseg.as_deref().ok_or("clipseg_q.onnx not found")?;
    let tok_p = inv
        .clipseg_tok
        .as_deref()
        .ok_or("clipseg_tokenizer.json not found")?;
    let tok = clip_tok(tok_p)?;
    let (ids, att) = tok.encode(clean, 16);
    let (ow, oh) = src.dimensions();
    let pv = preprocess_nchw(src, 352, CLIP_MEAN, CLIP_STD);
    let t_ids = Tensor::from_array(([1usize, 16], ids)).map_err(|e| format!("clip ids: {e}"))?;
    let t_att = Tensor::from_array(([1usize, 16], att)).map_err(|e| format!("clip att: {e}"))?;
    let t_pv =
        Tensor::from_array(([1usize, 3, 352, 352], pv)).map_err(|e| format!("clip pv: {e}"))?;
    let prob352: Vec<f32> = {
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        let sess = ensure_slot(&mut guard.clipseg, m_p)?;
        let outs = sess
            .run(ort::inputs![
                "input_ids" => t_ids,
                "pixel_values" => t_pv,
                "attention_mask" => t_att
            ])
            .map_err(|e| format!("clipseg run: {e}"))?;
        let (_, slice) = outs["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("clipseg extract: {e}"))?;
        slice.iter().take(352 * 352).map(|&v| sigmoid(v)).collect()
    };
    let up = resize_plane_bilinear(&prob352, 352, 352, ow as usize, oh as usize);
    let smooth = box_filter_f32(&up, ow as usize, oh as usize, 2);
    let guided = fast_guided_filter(src, &smooth, 6, 2e-3);
    // Gentle smoothstep suppresses low-confidence background haze without eating feathered edges.
    let tight: Vec<f32> = guided
        .iter()
        .map(|&p| smoothstep01((p - 0.18) / (0.82 - 0.18)))
        .collect();
    let cleaned = remove_small_islands_f32(&tight, ow as usize, oh as usize, 64, &[]);
    let mask = plane_to_gray_u8(&cleaned, ow, oh);
    let fg = mask.pixels().filter(|px| px[0] >= 128).count();
    let pct = fg as f32 * 100.0 / (ow.max(1) * oh.max(1)) as f32;
    Ok((mask, pct, t0.elapsed().as_secs_f32() * 1000.0))
}

/// Run subject cutout using the requested mode (auto-falling back safely to K-Means if models missing).
/// Returns `(mask, effective_mode_api_str, elapsed_ms)`.
fn run_isnet_1024(src: &RgbaImage, model_path: &Path) -> Result<GrayImage, String> {
    let (ow, oh) = src.dimensions();
    let is_inp = preprocess_nchw(src, 1024, IMAGENET_MEAN, [1.0, 1.0, 1.0]);
    let is_tensor = Tensor::from_array(([1usize, 3, 1024, 1024], is_inp))
        .map_err(|e| format!("isnet tensor: {e}"))?;
    let is_1024: Vec<f32> = {
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        let sess = ensure_slot(&mut guard.isnet, model_path)?;
        let outs = sess
            .run(ort::inputs!["input_image" => is_tensor])
            .map_err(|e| format!("isnet run: {e}"))?;
        let (_, slice) = outs["output_image"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("isnet extract: {e}"))?;
        let mut mn = f32::MAX;
        let mut mx = f32::MIN;
        for &v in slice {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        let span = (mx - mn).max(1e-6);
        slice
            .iter()
            .map(|&v| ((v - mn) / span).clamp(0.0, 1.0))
            .collect()
    };
    let full = resize_plane_bilinear(&is_1024, 1024, 1024, ow as usize, oh as usize);
    Ok(plane_to_gray_u8(&full, ow, oh))
}

pub fn run_cutout(src: &RgbaImage, mode: CutoutMode) -> (GrayImage, &'static str, f32) {
    let t0 = Instant::now();
    let inv = discover_models();
    let res = match mode {
        CutoutMode::BiRefNetHQ => inv
            .birefnet
            .as_deref()
            .ok_or_else(|| "birefnet_lite.onnx not found".to_string())
            .and_then(|p| run_birefnet(src, p).map(|m| (m, "birefnet_hq"))),
        CutoutMode::ISNetFast => inv
            .isnet
            .as_deref()
            .ok_or_else(|| "isnet-general-use.onnx not found".to_string())
            .and_then(|p| run_isnet_1024(src, p).map(|m| (m, "isnet_fast"))),
        CutoutMode::FocalRawV4 => run_focalraw_v4(src, &inv).map(|m| (m, "focalraw_v4")),
        CutoutMode::FastKMeans => Ok((auto_cutout_subject(src), "fast_kmeans")),
        CutoutMode::Auto => {
            if let Some(p) = inv.birefnet.as_deref() {
                run_birefnet(src, p).map(|m| (m, "birefnet_hq"))
            } else if let Some(p) = inv.isnet.as_deref() {
                run_isnet_1024(src, p).map(|m| (m, "isnet_fast"))
            } else if inv.has_focalraw_v4() {
                run_focalraw_v4(src, &inv).map(|m| (m, "focalraw_v4"))
            } else {
                Ok((auto_cutout_subject(src), "fast_kmeans"))
            }
        }
    };
    match res {
        Ok((mask, used)) => (mask, used, t0.elapsed().as_secs_f32() * 1000.0),
        Err(e) => {
            eprintln!("[neural_cutout] fallback to fast_kmeans: {e}");
            (
                auto_cutout_subject(src),
                "fast_kmeans",
                t0.elapsed().as_secs_f32() * 1000.0,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn guided_filter_preserves_sharp_edge() {
        let mut img = RgbaImage::new(32, 32);
        let mut prob = vec![0.0f32; 32 * 32];
        for y in 0..32 {
            for x in 0..32 {
                let fg = x >= 16;
                img.put_pixel(
                    x,
                    y,
                    if fg {
                        Rgba([240, 240, 240, 255])
                    } else {
                        Rgba([15, 15, 15, 255])
                    },
                );
                prob[(y * 32 + x) as usize] = if fg { 0.9 } else { 0.1 };
            }
        }
        let out = fast_guided_filter(&img, &prob, 3, 1e-3);
        assert!(out[16 * 32 + 24] > 0.85);
        assert!(out[16 * 32 + 4] < 0.15);
    }

    #[test]
    fn fast_kmeans_fallback_runs_without_models() {
        let img = RgbaImage::from_pixel(64, 64, Rgba([20, 40, 80, 255]));
        let (m, used, _) = run_cutout(&img, CutoutMode::FastKMeans);
        assert_eq!(used, "fast_kmeans");
        assert_eq!(m.dimensions(), (64, 64));
    }

    #[test]
    fn seg_class_roundtrip() {
        for c in SegClass::ALL {
            assert_eq!(SegClass::from_api_str(c.api_str()), Some(c));
        }
        assert_eq!(SegClass::Sky.ade_id(), 2);
        assert_eq!(SegClass::from_api_str("unknown"), None);
    }

    #[test]
    fn clip_bpe_basic_encode() {
        let mut vocab = std::collections::HashMap::new();
        vocab.insert("<|startoftext|>".into(), 49406);
        vocab.insert("<|endoftext|>".into(), 49407);
        vocab.insert("sky</w>".into(), 2390);
        let mut ranks = std::collections::HashMap::new();
        ranks.insert(("s".into(), "k".into()), 0);
        ranks.insert(("sk".into(), "y</w>".into()), 1);
        let tok = ClipBpe {
            vocab,
            ranks,
            bos: 49406,
            eos: 49407,
        };
        let (ids, att) = tok.encode("Sky!", 8);
        assert_eq!(ids[..3], [49406, 2390, 49407]);
        assert_eq!(att[..3], [1, 1, 1]);
        assert_eq!(att[3..], [0, 0, 0, 0, 0]);
    }

    #[test]
    fn sam_prefix_check_is_strict() {
        let p1 = vec![(0.5, 0.5, 1)];
        let p2 = vec![(0.5, 0.5, 1), (0.6, 0.4, 1)];
        let other = vec![(0.2, 0.2, 1), (0.6, 0.4, 1)];
        assert!(is_strict_point_prefix(&p1, &p2));
        assert!(!is_strict_point_prefix(&p2, &p2));
        assert!(!is_strict_point_prefix(&[], &p1));
        assert!(!is_strict_point_prefix(&p1, &other));
    }

    #[test]
    fn remove_small_islands_preserves_positive_click_and_drops_noise_and_neg() {
        let (w, h) = (20usize, 20usize);
        let mut prob = vec![0.0f32; w * h];
        // Tiny component at (1,1) with positive click
        prob[w + 1] = 1.0;
        // Small noise speck at (10,1) with no click
        prob[w + 10] = 1.0;
        // Large component covering (12..18, 12..18) with negative click at (14,14)
        for y in 12..18 {
            for x in 12..18 {
                prob[y * w + x] = 1.0;
            }
        }
        let pts = vec![(1.0 / 19.0, 1.0 / 19.0, 1), (14.0 / 19.0, 14.0 / 19.0, 0)];
        let out = remove_small_islands_f32(&prob, w, h, 8, &pts);
        assert!(out[w + 1] > 0.9, "positive click island must remain");
        assert!(out[w + 10] < 0.1, "unclicked noise island must drop");
        assert!(out[14 * w + 14] < 0.1, "negative click island must drop");
    }

    #[test]
    fn decontaminate_edges_preserves_opaque_interior() {
        let mut src = RgbaImage::from_pixel(16, 16, Rgba([20, 220, 20, 255])); // green bg
        let mut mask = GrayImage::from_pixel(16, 16, Luma([0]));
        for y in 5..11 {
            for x in 5..11 {
                src.put_pixel(x, y, Rgba([220, 40, 40, 255])); // red fg
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        // Semi-transparent edge pixel polluted with green bg
        src.put_pixel(4, 7, Rgba([20, 220, 20, 255]));
        mask.put_pixel(4, 7, Luma([100]));
        let out = decontaminate_edges(&src, &mask, 2);
        assert_eq!(out.get_pixel(7, 7), &Rgba([220, 40, 40, 255]));
        assert!(out.get_pixel(4, 7)[0] > out.get_pixel(4, 7)[1]);
    }

    #[test]
    fn refine_mask_guided_shift_expands_and_tightens() {
        let img = RgbaImage::from_fn(32, 32, |x, _| {
            if x >= 16 {
                Rgba([240, 240, 240, 255])
            } else {
                Rgba([20, 20, 20, 255])
            }
        });
        let raw = GrayImage::from_fn(32, 32, |x, _| {
            let t = (x as f32 / 31.0 * 255.0).round() as u8;
            Luma([t])
        });
        let tight = refine_mask_guided(&img, &raw, 2, 1e-2, -0.25, 1.0, false);
        let expand = refine_mask_guided(&img, &raw, 2, 1e-2, 0.25, 1.0, false);
        let fg_tight = tight.pixels().filter(|p| p[0] >= 128).count();
        let fg_expand = expand.pixels().filter(|p| p[0] >= 128).count();
        assert!(fg_expand > fg_tight);
    }
}
