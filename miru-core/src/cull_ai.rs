use crate::culling::CullStatus;
use crate::model_manager::sha256_bytes_hex;
use crate::style_ai::user_data_dir;
use image::RgbaImage;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const CULL_AI_VERSION: u32 = 1;
pub const FEATURE_COUNT: usize = 10;
pub const MIN_SAMPLES_PER_CLASS: usize = 3;
pub const SUGGEST_PICK_PROB: f32 = 0.72;
pub const SUGGEST_REJECT_PROB: f32 = 0.28;

pub const FEATURE_NAMES_JA: [&str; FEATURE_COUNT] = [
    "全体鮮鋭度",
    "中央鮮鋭度",
    "明るさ",
    "コントラスト",
    "彩度",
    "白飛び率",
    "黒潰れ率",
    "暖色傾向",
    "エッジ密度",
    "露出バランス",
];

pub const FEATURE_NAMES_EN: [&str; FEATURE_COUNT] = [
    "Sharpness",
    "Center Sharpness",
    "Brightness",
    "Contrast",
    "Saturation",
    "Highlight Clip",
    "Shadow Clip",
    "Warmth",
    "Edge Density",
    "Exposure Balance",
];

/// Interpretable, deterministic image quality features extracted from a thumbnail/preview.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CullFeatures {
    pub sharpness: f32,
    pub center_sharpness: f32,
    pub brightness: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub highlight_clip: f32,
    pub shadow_clip: f32,
    pub color_warmth: f32,
    pub edge_density: f32,
    pub exposure_balance: f32,
}

impl CullFeatures {
    pub fn as_array(self) -> [f32; FEATURE_COUNT] {
        [
            self.sharpness,
            self.center_sharpness,
            self.brightness,
            self.contrast,
            self.saturation,
            self.highlight_clip,
            self.shadow_clip,
            self.color_warmth,
            self.edge_density,
            self.exposure_balance,
        ]
    }

    /// Human-readable 0..=100 sharpness indicator for grid badges.
    pub fn sharpness_score_100(self) -> u8 {
        ((self.center_sharpness * 0.65 + self.sharpness * 0.35) * 100.0)
            .clamp(0.0, 100.0)
            .round() as u8
    }
}

/// Extract fast culling features directly from an RGBA thumbnail buffer (typically <= 256px).
pub fn extract_features_rgba(img: &RgbaImage) -> CullFeatures {
    let (w, h) = img.dimensions();
    if w < 3 || h < 3 {
        return CullFeatures {
            sharpness: 0.0,
            center_sharpness: 0.0,
            brightness: 0.5,
            contrast: 0.0,
            saturation: 0.0,
            highlight_clip: 0.0,
            shadow_clip: 0.0,
            color_warmth: 0.0,
            edge_density: 0.0,
            exposure_balance: 1.0,
        };
    }

    let n = (w as usize) * (h as usize);
    let raw = img.as_raw();
    let mut luma = Vec::with_capacity(n);
    let mut sum_y = 0.0f64;
    let mut sum_y2 = 0.0f64;
    let mut sum_sat = 0.0f64;
    let mut sum_warm = 0.0f64;
    let mut hi_clip = 0usize;
    let mut lo_clip = 0usize;

    for px in raw.as_chunks::<4>().0 {
        let r = px[0] as f32 / 255.0;
        let g = px[1] as f32 / 255.0;
        let b = px[2] as f32 / 255.0;
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        luma.push(y);
        sum_y += y as f64;
        sum_y2 += (y * y) as f64;
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        if mx > 1e-4 {
            sum_sat += ((mx - mn) / mx) as f64;
        }
        sum_warm += (r - b) as f64;
        if px[0] >= 252 || px[1] >= 252 || px[2] >= 252 {
            hi_clip += 1;
        }
        if px[0] <= 3 && px[1] <= 3 && px[2] <= 3 {
            lo_clip += 1;
        }
    }

    let nf = n as f64;
    let mean_y = (sum_y / nf) as f32;
    let var_y = (sum_y2 / nf - (sum_y / nf).powi(2)).max(0.0);
    let std_y = var_y.sqrt() as f32;

    let cx0 = w / 4;
    let cx1 = (w * 3) / 4;
    let cy0 = h / 4;
    let cy1 = (h * 3) / 4;

    let mut lap_sum = 0.0f64;
    let mut lap_sum2 = 0.0f64;
    let mut lap_n = 0usize;
    let mut clap_sum = 0.0f64;
    let mut clap_sum2 = 0.0f64;
    let mut clap_n = 0usize;
    let mut edge_hits = 0usize;

    let wu = w as usize;
    for y in 1..(h - 1) {
        let yu = y as usize;
        let row = yu * wu;
        let in_cy = y >= cy0 && y < cy1;
        for x in 1..(w - 1) {
            let idx = row + x as usize;
            let c = luma[idx];
            let l = luma[idx - 1];
            let r = luma[idx + 1];
            let u = luma[idx - wu];
            let d = luma[idx + wu];
            let lap = (l + r + u + d - 4.0 * c) as f64;
            lap_sum += lap;
            lap_sum2 += lap * lap;
            lap_n += 1;
            if in_cy && x >= cx0 && x < cx1 {
                clap_sum += lap;
                clap_sum2 += lap * lap;
                clap_n += 1;
            }
            let grad = (r - l).abs() + (d - u).abs();
            if grad > 0.18 {
                edge_hits += 1;
            }
        }
    }

    let lap_var = if lap_n > 0 {
        (lap_sum2 / lap_n as f64 - (lap_sum / lap_n as f64).powi(2)).max(0.0)
    } else {
        0.0
    };
    let clap_var = if clap_n > 0 {
        (clap_sum2 / clap_n as f64 - (clap_sum / clap_n as f64).powi(2)).max(0.0)
    } else {
        lap_var
    };

    // Map Laplacian variance smoothly into [0, 1] using log scale (typical thumbnails: 0.0002..0.08)
    let norm_sharp =
        |v: f64| -> f32 { ((v * 10_000.0 + 1.0).ln() / (800.0f64).ln()).clamp(0.0, 1.0) as f32 };
    let exposure_balance = (1.0 - (mean_y - 0.48).abs() * 2.0).clamp(0.0, 1.0);

    CullFeatures {
        sharpness: norm_sharp(lap_var),
        center_sharpness: norm_sharp(clap_var),
        brightness: mean_y.clamp(0.0, 1.0),
        contrast: (std_y * 2.5).clamp(0.0, 1.0),
        saturation: (sum_sat / nf).clamp(0.0, 1.0) as f32,
        highlight_clip: (hi_clip as f64 / nf).clamp(0.0, 1.0) as f32,
        shadow_clip: (lo_clip as f64 / nf).clamp(0.0, 1.0) as f32,
        color_warmth: (sum_warm / nf).clamp(-1.0, 1.0) as f32,
        edge_density: if lap_n > 0 {
            (edge_hits as f64 / lap_n as f64).clamp(0.0, 1.0) as f32
        } else {
            0.0
        },
        exposure_balance,
    }
}

/// 64-bit difference hash (9x8 grid) for fast burst/similar-photo grouping.
pub fn dhash64_rgba(img: &RgbaImage) -> u64 {
    let (w, h) = img.dimensions();
    if w < 9 || h < 8 {
        return 0;
    }
    let raw = img.as_raw();
    let mut grid = [0.0f32; 9 * 8];
    for gy in 0..8usize {
        let sy = ((gy * h as usize) + h as usize / 2) / 8;
        let sy = sy.min(h as usize - 1);
        for gx in 0..9usize {
            let sx = ((gx * w as usize) + w as usize / 2) / 9;
            let sx = sx.min(w as usize - 1);
            let off = (sy * w as usize + sx) * 4;
            grid[gy * 9 + gx] = 0.2126 * raw[off] as f32
                + 0.7152 * raw[off + 1] as f32
                + 0.0722 * raw[off + 2] as f32;
        }
    }
    let mut hash = 0u64;
    let mut bit = 0u32;
    for gy in 0..8usize {
        for gx in 0..8usize {
            if grid[gy * 9 + gx] < grid[gy * 9 + gx + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BurstGroup {
    pub indices: Vec<usize>,
    /// Index (in original slice) with the highest sharpness score among the group.
    pub best_idx: usize,
}

#[inline]
pub fn hamming_dist(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Group visually similar images using `dhash64` Hamming distance via union-find.
/// Entries with `dhash == 0` are ignored so blank/missing hashes never merge falsely.
/// Returns only groups with `>= 2` items (plus their sharpest item index).
pub fn group_similar_by_dhash(entries: &[(u64, u8)], max_hamming: u32) -> Vec<BurstGroup> {
    let n = entries.len();
    if n < 2 {
        return Vec::new();
    }
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for i in 0..n {
        let hi = entries[i].0;
        if hi == 0 {
            continue;
        }
        for (j, ej) in entries.iter().enumerate().skip(i + 1) {
            let hj = ej.0;
            if hj == 0 {
                continue;
            }
            if hamming_dist(hi, hj) <= max_hamming {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    if ri < rj {
                        parent[rj] = ri;
                    } else {
                        parent[ri] = rj;
                    }
                }
            }
        }
    }
    let mut buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, ei) in entries.iter().enumerate() {
        if ei.0 == 0 {
            continue;
        }
        let r = find(&mut parent, i);
        buckets.entry(r).or_default().push(i);
    }
    buckets
        .into_values()
        .filter(|v| v.len() >= 2)
        .map(|indices| {
            let best_idx = indices
                .iter()
                .copied()
                .max_by_key(|&idx| entries[idx].1)
                .unwrap_or(indices[0]);
            BurstGroup { indices, best_idx }
        })
        .collect()
}

/// Privacy-safe path fingerprint (never stores raw filenames or directory paths).
pub fn hash_path_key(path: &Path) -> String {
    sha256_bytes_hex(path.to_string_lossy().as_bytes())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CullSample {
    /// 1 = Pick, -1 = Reject
    pub label: i8,
    pub features: CullFeatures,
    pub ts_secs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CullModelWeights {
    pub mean: [f32; FEATURE_COUNT],
    pub std: [f32; FEATURE_COUNT],
    pub weights: [f32; FEATURE_COUNT],
    pub bias: f32,
    pub train_n: usize,
    pub pick_n: usize,
    pub reject_n: usize,
    /// In-sample / LOO accuracy when available (never reported as mature below threshold).
    pub loo_accuracy: Option<f32>,
    pub trained_at: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CullPrediction {
    pub pick_prob: f32,
    pub suggested: CullStatus,
    pub top_feature_idx: usize,
    pub top_positive: bool,
}

impl CullPrediction {
    pub fn reason_label(&self, en: bool) -> &'static str {
        let name = if en {
            FEATURE_NAMES_EN[self.top_feature_idx]
        } else {
            FEATURE_NAMES_JA[self.top_feature_idx]
        };
        if self.top_positive {
            name
        } else {
            match (self.top_feature_idx, en) {
                (0, false) | (1, false) => "ピント甘め",
                (0, true) | (1, true) => "Soft focus",
                (5, false) => "白飛び",
                (5, true) => "Highlight clip",
                (6, false) => "黒潰れ",
                (6, true) => "Shadow clip",
                (9, false) => "露出偏り",
                (9, true) => "Exposure off",
                _ => name,
            }
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CullAiProfile {
    #[serde(default = "default_version")]
    pub version: u32,
    /// Deduplicated by SHA-256 hash of source path (zero raw path/filename storage).
    #[serde(default)]
    pub samples: BTreeMap<String, CullSample>,
    #[serde(default)]
    pub model: Option<CullModelWeights>,
    #[serde(skip)]
    pub load_failed_corrupt: bool,
}

fn default_version() -> u32 {
    CULL_AI_VERSION
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn sigmoid(z: f32) -> f32 {
    if z >= 0.0 {
        let e = (-z).exp();
        1.0 / (1.0 + e)
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

type FittedLogistic = (
    [f32; FEATURE_COUNT],
    [f32; FEATURE_COUNT],
    [f32; FEATURE_COUNT],
    f32,
);

fn fit_logistic(
    xs: &[[f32; FEATURE_COUNT]],
    ys: &[f32],
    skip_idx: Option<usize>,
) -> Option<FittedLogistic> {
    let mut count = 0usize;
    let mut mean = [0.0f64; FEATURE_COUNT];
    for (i, x) in xs.iter().enumerate() {
        if skip_idx == Some(i) {
            continue;
        }
        count += 1;
        for j in 0..FEATURE_COUNT {
            mean[j] += x[j] as f64;
        }
    }
    if count < 2 {
        return None;
    }
    for m in &mut mean {
        *m /= count as f64;
    }
    let mut var = [0.0f64; FEATURE_COUNT];
    for (i, x) in xs.iter().enumerate() {
        if skip_idx == Some(i) {
            continue;
        }
        for j in 0..FEATURE_COUNT {
            let d = x[j] as f64 - mean[j];
            var[j] += d * d;
        }
    }
    let mut std = [1.0f32; FEATURE_COUNT];
    let mut mean_f = [0.0f32; FEATURE_COUNT];
    for j in 0..FEATURE_COUNT {
        mean_f[j] = mean[j] as f32;
        std[j] = ((var[j] / count as f64).sqrt() as f32).max(1e-3);
    }

    // Adaptive L2 penalty resists overfitting on small personal datasets
    let lambda = (0.5 + 4.0 / count as f32).clamp(0.35, 3.0);
    let lr = 0.25f32;
    let mut w = [0.0f32; FEATURE_COUNT];
    let mut b = 0.0f32;

    for _ in 0..240 {
        let mut gw = [0.0f32; FEATURE_COUNT];
        let mut gb = 0.0f32;
        for (i, x) in xs.iter().enumerate() {
            if skip_idx == Some(i) {
                continue;
            }
            let mut z = b;
            for j in 0..FEATURE_COUNT {
                let xj = (x[j] - mean_f[j]) / std[j];
                z += w[j] * xj;
            }
            let err = sigmoid(z) - ys[i];
            gb += err;
            for j in 0..FEATURE_COUNT {
                let xj = (x[j] - mean_f[j]) / std[j];
                gw[j] += err * xj;
            }
        }
        let inv_n = 1.0 / count as f32;
        b -= lr * gb * inv_n;
        for j in 0..FEATURE_COUNT {
            let grad = gw[j] * inv_n + lambda * w[j] * inv_n;
            w[j] -= lr * grad;
        }
    }
    Some((mean_f, std, w, b))
}

pub fn default_cull_ai_path() -> PathBuf {
    user_data_dir().join("cull_ai_profile.json")
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn write_bytes_atomic_0600(target: &Path, tmp_suffix: &str, bytes: &[u8]) -> Result<(), String> {
    #[cfg(unix)]
    use std::os::unix::fs::OpenOptionsExt;
    if let Some(par) = target.parent() {
        fs::create_dir_all(par).map_err(|e| format!("create dir failed: {e}"))?;
    }
    let tmp = append_suffix(target, tmp_suffix);
    {
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        opts.mode(0o600);
        let mut f = opts
            .open(&tmp)
            .map_err(|e| format!("open tmp cull_ai failed: {e}"))?;
        f.write_all(bytes)
            .map_err(|e| format!("write tmp cull_ai failed: {e}"))?;
        let _ = f.sync_all();
    }
    fs::rename(&tmp, target).map_err(|e| format!("rename cull_ai failed: {e}"))
}

impl CullAiProfile {
    pub fn load_default() -> (Self, Option<String>) {
        Self::load_from_path(&default_cull_ai_path())
    }

    pub fn load_from_path(path: &Path) -> (Self, Option<String>) {
        let raw = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (Self::default(), None),
            Err(e) => {
                let p = Self {
                    load_failed_corrupt: true,
                    ..Default::default()
                };
                return (p, Some(format!("cull_ai read error: {e}")));
            }
        };
        match serde_json::from_str::<Self>(&raw) {
            Ok(v) if !raw.trim().is_empty() => (v, None),
            _ => {
                let bak = append_suffix(path, ".corrupt.bak");
                let _ = fs::copy(path, &bak);
                let p = Self {
                    load_failed_corrupt: true,
                    ..Default::default()
                };
                (
                    p,
                    Some(format!(
                        "cull_ai profile corrupt; backed up to {}",
                        bak.display()
                    )),
                )
            }
        }
    }

    pub fn save_default(&self) -> Result<(), String> {
        self.save_to_path(&default_cull_ai_path())
    }

    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        if self.load_failed_corrupt {
            return Err("refusing to overwrite corrupt cull_ai_profile.json".into());
        }
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|e| format!("serialize cull_ai failed: {e}"))?;
        if path.is_file() {
            let _ = fs::copy(path, append_suffix(path, ".bak"));
        }
        write_bytes_atomic_0600(path, ".tmp", &bytes)
    }

    pub fn class_counts(&self) -> (usize, usize) {
        let mut pick_n = 0usize;
        let mut rej_n = 0usize;
        for s in self.samples.values() {
            if s.label > 0 {
                pick_n += 1;
            } else if s.label < 0 {
                rej_n += 1;
            }
        }
        (pick_n, rej_n)
    }

    pub fn is_mature(&self) -> bool {
        self.model.as_ref().is_some_and(|m| {
            m.pick_n >= MIN_SAMPLES_PER_CLASS && m.reject_n >= MIN_SAMPLES_PER_CLASS
        })
    }

    /// Record/update labeled photos (deduplicated by SHA-256 path hash; raw paths never stored).
    /// Returns number of newly added or updated samples.
    pub fn record_labeled(
        &mut self,
        items: impl IntoIterator<Item = (String, CullStatus, CullFeatures)>,
    ) -> usize {
        let ts = now_secs();
        let mut changed = 0usize;
        for (hash, st, features) in items {
            let label = match st {
                CullStatus::Pick => 1i8,
                CullStatus::Reject => -1i8,
                CullStatus::Unrated => continue,
            };
            let prev = self.samples.insert(
                hash,
                CullSample {
                    label,
                    features,
                    ts_secs: ts,
                },
            );
            if prev.as_ref().map(|p| p.label) != Some(label) {
                changed += 1;
            }
        }
        changed
    }

    /// Train or refresh the local logistic model.
    /// Returns `Err` if either class has fewer than `MIN_SAMPLES_PER_CLASS` samples.
    pub fn train(&mut self) -> Result<&CullModelWeights, String> {
        let (pick_n, reject_n) = self.class_counts();
        if pick_n < MIN_SAMPLES_PER_CLASS || reject_n < MIN_SAMPLES_PER_CLASS {
            return Err(format!(
                "学習データ不足: 採用{pick_n}/不採用{reject_n}（各{MIN_SAMPLES_PER_CLASS}枚以上必要）"
            ));
        }
        let mut xs = Vec::with_capacity(self.samples.len());
        let mut ys = Vec::with_capacity(self.samples.len());
        for s in self.samples.values() {
            xs.push(s.features.as_array());
            ys.push(if s.label > 0 { 1.0 } else { 0.0 });
        }
        let (mean, std, weights, bias) =
            fit_logistic(&xs, &ys, None).ok_or_else(|| "training failed".to_string())?;

        // Honest leave-one-out accuracy when dataset is compact (<= 160 samples)
        let loo_accuracy = if xs.len() <= 160 {
            let mut ok = 0usize;
            for i in 0..xs.len() {
                if let Some((m, s, w, b)) = fit_logistic(&xs, &ys, Some(i)) {
                    let mut z = b;
                    for j in 0..FEATURE_COUNT {
                        z += w[j] * (xs[i][j] - m[j]) / s[j];
                    }
                    let pred = if sigmoid(z) >= 0.5 { 1.0 } else { 0.0 };
                    if (pred - ys[i]).abs() < 0.1 {
                        ok += 1;
                    }
                }
            }
            Some(ok as f32 / xs.len() as f32)
        } else {
            None
        };

        self.model = Some(CullModelWeights {
            mean,
            std,
            weights,
            bias,
            train_n: xs.len(),
            pick_n,
            reject_n,
            loo_accuracy,
            trained_at: now_secs(),
        });
        Ok(self.model.as_ref().unwrap())
    }

    pub fn predict(&self, features: CullFeatures) -> Option<CullPrediction> {
        let m = self.model.as_ref()?;
        if m.pick_n < MIN_SAMPLES_PER_CLASS || m.reject_n < MIN_SAMPLES_PER_CLASS {
            return None;
        }
        let x = features.as_array();
        let mut z = m.bias;
        let mut top_idx = 0usize;
        let mut top_abs = -1.0f32;
        let mut top_pos = true;
        for j in 0..FEATURE_COUNT {
            let contrib = m.weights[j] * (x[j] - m.mean[j]) / m.std[j];
            z += contrib;
            if contrib.abs() > top_abs {
                top_abs = contrib.abs();
                top_idx = j;
                top_pos = contrib >= 0.0;
            }
        }
        let prob = sigmoid(z).clamp(0.0, 1.0);
        let suggested = if prob >= SUGGEST_PICK_PROB {
            CullStatus::Pick
        } else if prob <= SUGGEST_REJECT_PROB {
            CullStatus::Reject
        } else {
            CullStatus::Unrated
        };
        Some(CullPrediction {
            pick_prob: prob,
            suggested,
            top_feature_idx: top_idx,
            top_positive: top_pos,
        })
    }

    pub fn reset_and_unlock(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;
    use tempfile::tempdir;

    fn make_checker(size: u32, block: u32) -> RgbaImage {
        RgbaImage::from_fn(size, size, |x, y| {
            let v = if ((x / block) + (y / block)) % 2 == 0 {
                230
            } else {
                25
            };
            Rgba([v, v, v, 255])
        })
    }

    fn make_flat(size: u32, v: u8) -> RgbaImage {
        RgbaImage::from_pixel(size, size, Rgba([v, v, v, 255]))
    }

    #[test]
    fn sharpness_and_dhash_distinguish_images() {
        let sharp = make_checker(96, 2);
        let flat = make_flat(96, 128);
        let fs = extract_features_rgba(&sharp);
        let ff = extract_features_rgba(&flat);
        assert!(fs.sharpness > ff.sharpness + 0.3);
        assert!(fs.sharpness_score_100() > 60);
        assert!(ff.sharpness_score_100() < 10);

        let inv = RgbaImage::from_fn(96, 96, |x, _y| {
            let v = if x < 48 { 20 } else { 230 };
            Rgba([v, v, v, 255])
        });
        let inv2 = RgbaImage::from_fn(96, 96, |x, _y| {
            let v = if x < 48 { 25 } else { 235 };
            Rgba([v, v, v, 255])
        });
        let h1 = dhash64_rgba(&inv);
        let h2 = dhash64_rgba(&inv2);
        assert_eq!((h1 ^ h2).count_ones(), 0);
        let _ = dhash64_rgba(&sharp);
    }

    #[test]
    fn ai_refuses_immature_and_learns_separable_classes() {
        let mut prof = CullAiProfile::default();
        let sharp_f = extract_features_rgba(&make_checker(64, 2));
        let blur_f = extract_features_rgba(&make_flat(64, 254));
        // Only 2 picks + 2 rejects -> must refuse training & predicting
        let changed = prof.record_labeled([
            ("a".into(), CullStatus::Pick, sharp_f),
            ("b".into(), CullStatus::Pick, sharp_f),
            ("c".into(), CullStatus::Reject, blur_f),
            ("d".into(), CullStatus::Reject, blur_f),
        ]);
        assert_eq!(changed, 4);
        assert!(prof.train().is_err());
        assert!(prof.predict(sharp_f).is_none());

        // Add 3rd sample per class + verify dedup when updating label
        prof.record_labeled([
            ("e".into(), CullStatus::Pick, sharp_f),
            ("f".into(), CullStatus::Reject, blur_f),
            ("e".into(), CullStatus::Pick, sharp_f), // duplicate
        ]);
        assert_eq!(prof.samples.len(), 6);
        let m = prof.train().unwrap();
        assert_eq!(m.pick_n, 3);
        assert_eq!(m.reject_n, 3);
        assert!(m.loo_accuracy.unwrap() >= 0.8);

        let p_sharp = prof.predict(sharp_f).unwrap();
        let p_blur = prof.predict(blur_f).unwrap();
        assert!(p_sharp.pick_prob > 0.72);
        assert_eq!(p_sharp.suggested, CullStatus::Pick);
        assert!(p_blur.pick_prob < 0.28);
        assert_eq!(p_blur.suggested, CullStatus::Reject);
    }

    #[test]
    fn atomic_save_load_no_raw_paths_and_corrupt_lock() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("cull_ai_profile.json");
        let mut prof = CullAiProfile::default();
        let f = extract_features_rgba(&make_checker(64, 2));
        let key = hash_path_key(Path::new("/secret/family_photo.jpg"));
        prof.record_labeled([(key, CullStatus::Pick, f)]);
        prof.save_to_path(&path).unwrap();

        let raw = fs::read_to_string(&path).unwrap();
        assert!(!raw.contains("family_photo"));
        assert!(!raw.contains("/secret"));

        let (loaded, warn) = CullAiProfile::load_from_path(&path);
        assert!(warn.is_none());
        assert_eq!(loaded.samples.len(), 1);

        // Corrupt file lock
        fs::write(&path, b"{corrupt").unwrap();
        let (corrupt, cwarn) = CullAiProfile::load_from_path(&path);
        assert!(cwarn.is_some());
        assert!(corrupt.load_failed_corrupt);
        assert!(append_suffix(&path, ".corrupt.bak").is_file());
        assert!(corrupt.save_to_path(&path).is_err());
    }

    #[test]
    fn burst_grouping_clusters_similar_and_picks_sharpest() {
        let base =
            0b1010_1100_0011_0101_1111_0000_1001_0110_0101_1010_0011_1100_1100_0011_0110_1001u64;
        let near1 = base ^ 0b101; // Hamming 2
        let near2 = base ^ 0b11000; // Hamming 2
        let distinct = !base; // Hamming 64
        let entries = [
            (base, 40u8),     // idx 0
            (distinct, 95u8), // idx 1 (different scene)
            (near1, 88u8),    // idx 2 (sharpest in burst!)
            (0u64, 99u8),     // idx 3 (missing hash -> ignored)
            (near2, 62u8),    // idx 4
            (0u64, 10u8),     // idx 5 (missing hash -> never grouped with idx 3)
        ];
        let groups = group_similar_by_dhash(&entries, 8);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].indices, vec![0, 2, 4]);
        assert_eq!(groups[0].best_idx, 2);
    }
}
