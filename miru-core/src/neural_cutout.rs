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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutoutMode {
    /// Automatically picks BiRefNet HQ -> FocalRAW v4 -> Fast K-Means based on installed ONNX models.
    Auto,
    /// BiRefNet-lite 1024x1024 (highest boundary quality on hair, feathers, fur, wires, lenses).
    BiRefNetHQ,
    /// FocalRAW v4 custom-trained spatial refiner (ISNet + MobileSAM + decoder_v4 + Guided Filter).
    FocalRawV4,
    /// Zero-model border-color K-Means (~50ms fallback for simple backgrounds).
    FastKMeans,
}

impl CutoutMode {
    pub const ALL: [Self; 4] = [
        Self::Auto,
        Self::BiRefNetHQ,
        Self::FocalRawV4,
        Self::FastKMeans,
    ];

    pub fn api_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::BiRefNetHQ => "birefnet_hq",
            Self::FocalRawV4 => "focalraw_v4",
            Self::FastKMeans => "fast_kmeans",
        }
    }

    pub fn from_api_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "birefnet" | "birefnet_hq" | "hq" => Some(Self::BiRefNetHQ),
            "focalraw" | "focalraw_v4" | "v4" => Some(Self::FocalRawV4),
            "fast" | "fast_kmeans" | "kmeans" => Some(Self::FastKMeans),
            _ => None,
        }
    }

    pub fn label(self, en: bool) -> &'static str {
        match (en, self) {
            (true, Self::Auto) => "Auto (Best Available)",
            (true, Self::BiRefNetHQ) => "HQ (BiRefNet-lite)",
            (true, Self::FocalRawV4) => "FocalRAW v4 (Refiner+GF)",
            (true, Self::FastKMeans) => "Fast (K-Means)",
            (false, Self::Auto) => "自動（最高品質優先）",
            (false, Self::BiRefNetHQ) => "高精細 (BiRefNet-lite)",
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
    pub focalraw_v4: Option<PathBuf>,
}

impl ModelInventory {
    pub fn has_birefnet(&self) -> bool {
        self.birefnet.is_some()
    }

    pub fn has_focalraw_v4(&self) -> bool {
        self.isnet.is_some() && self.sam_encoder.is_some() && self.focalraw_v4.is_some()
    }
}

fn candidate_model_dirs() -> Vec<PathBuf> {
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
    if let Ok(home) = std::env::var("HOME") {
        dirs.push(
            PathBuf::from(home)
                .join(".image_editor_data")
                .join("models"),
        );
    }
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
    let focalraw_v4 = find_model_file(&dirs, "focalraw_decoder_v4.onnx");
    let dir = dirs.into_iter().find(|d| d.is_dir());
    ModelInventory {
        dir,
        birefnet,
        isnet,
        sam_encoder,
        focalraw_v4,
    }
}

struct SessionCache {
    birefnet: Option<(PathBuf, Session)>,
    isnet: Option<(PathBuf, Session)>,
    sam_enc: Option<(PathBuf, Session)>,
    dec_v4: Option<(PathBuf, Session)>,
}

fn cache() -> &'static Mutex<SessionCache> {
    static CACHE: OnceLock<Mutex<SessionCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(SessionCache {
            birefnet: None,
            isnet: None,
            sam_enc: None,
            dec_v4: None,
        })
    })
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
pub fn fast_guided_filter(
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

    // 4. Upsample + edge-preserving Guided Filter at native resolution
    let up = resize_plane_bilinear(&prob256, 256, 256, ow as usize, oh as usize);
    let refined = fast_guided_filter(src, &up, 4, 1e-3);
    Ok(plane_to_gray_u8(&refined, ow, oh))
}

/// Run subject cutout using the requested mode (auto-falling back safely to K-Means if models missing).
/// Returns `(mask, effective_mode_api_str, elapsed_ms)`.
pub fn run_cutout(src: &RgbaImage, mode: CutoutMode) -> (GrayImage, &'static str, f32) {
    let t0 = Instant::now();
    let inv = discover_models();
    let res = match mode {
        CutoutMode::BiRefNetHQ => inv
            .birefnet
            .as_deref()
            .ok_or_else(|| "birefnet_lite.onnx not found".to_string())
            .and_then(|p| run_birefnet(src, p).map(|m| (m, "birefnet_hq"))),
        CutoutMode::FocalRawV4 => run_focalraw_v4(src, &inv).map(|m| (m, "focalraw_v4")),
        CutoutMode::FastKMeans => Ok((auto_cutout_subject(src), "fast_kmeans")),
        CutoutMode::Auto => {
            if let Some(p) = inv.birefnet.as_deref() {
                run_birefnet(src, p).map(|m| (m, "birefnet_hq"))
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
}
