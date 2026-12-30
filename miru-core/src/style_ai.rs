use crate::model::{Adjustments, CurveChannel, ToneCurveSet};
use crate::pipeline::compute_auto_levels;
use image::RgbaImage;
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

/// v3 feature vector:
///   [0..16]  16-bin global luminance histogram
///   [16..23] 7 global luminance percentiles (p05, p10, p25, p50, p75, p90, p95)
///   [23..29] 3-zone spatial stats (top/mid/bot lum, top blue, mid warm, bot green)
///   [29..36] 7 color-band ratios (blue_sky, green_foliage, warm_skin, red, cyan, neutral, high_sat)
///   [36..40] mean_sat, std_lum, dark_ratio (<0.15), bright_ratio (>0.85)
pub const FEATURE_DIM: usize = 40;
pub const LEGACY_FEATURE_DIM_V2: usize = 24;
pub const PCT_DIM: usize = 7;
pub const MIN_FT_SAMPLES: usize = 5;
const MAX_HISTORY: usize = 200;
const RIDGE_LAMBDA: f64 = 0.6;
const RECENCY_TAU: f64 = 60.0;
const PCT_PROBS: [f64; PCT_DIM] = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95];

#[inline]
fn recency_weight(idx: usize, len: usize) -> f64 {
    let age = len.saturating_sub(1).saturating_sub(idx) as f64;
    0.5 + 0.5 * (-age / RECENCY_TAU).exp()
}

#[inline]
fn adaptive_ridge_lambda(n: usize) -> f64 {
    RIDGE_LAMBDA + 6.0 / (n.max(1) as f64)
}

/// Human-readable learning maturity label for a given scene genre sample count.
pub fn scene_confidence_label(scene_n: usize, en: bool) -> &'static str {
    match (en, scene_n) {
        (true, 0) => "unseen",
        (true, 1..=4) => "early",
        (true, 5..=14) => "adapting",
        (true, _) => "mature",
        (false, 0) => "未学習",
        (false, 1..=4) => "学習初期",
        (false, 5..=14) => "適応中",
        (false, _) => "定着",
    }
}

fn is_windows_reserved_name(s: &str) -> bool {
    matches!(
        s.to_ascii_uppercase().as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

/// Sanitize username to prevent path traversal (`../`, `/`, `\`, hidden dotfiles, NUL, Windows reserved names).
pub fn sanitize_username(username: &str) -> String {
    let cleaned: String = username
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(48)
        .collect();
    if cleaned.is_empty() {
        "default".into()
    } else if is_windows_reserved_name(&cleaned) {
        format!("profile_{cleaned}")
    } else {
        cleaned
    }
}

/// Cross-platform user home directory (`HOME` on Unix, `USERPROFILE` / `HOMEDRIVE`+`HOMEPATH` on Windows).
pub fn user_home_dir() -> PathBuf {
    if let Ok(h) = std::env::var("HOME") {
        if !h.is_empty() {
            return PathBuf::from(h);
        }
    }
    if let Ok(up) = std::env::var("USERPROFILE") {
        if !up.is_empty() {
            return PathBuf::from(up);
        }
    }
    if let (Ok(d), Ok(p)) = (std::env::var("HOMEDRIVE"), std::env::var("HOMEPATH")) {
        if !d.is_empty() || !p.is_empty() {
            return PathBuf::from(format!("{d}{p}"));
        }
    }
    PathBuf::from(".")
}

/// Cross-platform application data directory (`<home>/.image_editor_data`).
pub fn user_data_dir() -> PathBuf {
    user_home_dir().join(".image_editor_data")
}

pub fn user_profile_dir() -> PathBuf {
    user_data_dir().join("user_profiles")
}

pub fn profile_path_for(base_dir: &Path, username: &str) -> PathBuf {
    base_dir.join(format!("{}.json", sanitize_username(username)))
}

#[inline]
fn rgb_to_lum(r: f64, g: f64, b: f64) -> f64 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Extract 7 luminance percentiles (p05, p10, p25, p50, p75, p90, p95) in [0.0, 1.0].
pub fn extract_lum_percentiles(img: &RgbaImage) -> [f32; PCT_DIM] {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return [0.0; PCT_DIM];
    }
    let total_px = (w as usize) * (h as usize);
    let step = ((total_px as f64) / 25_000.0).sqrt().ceil().max(1.0) as u32;
    let mut lums = Vec::with_capacity((total_px / (step as usize * step as usize)) + 16);
    let mut y = 0u32;
    while y < h {
        let mut x = 0u32;
        while x < w {
            let p = img.get_pixel(x, y).0;
            let lum = rgb_to_lum(
                p[0] as f64 / 255.0,
                p[1] as f64 / 255.0,
                p[2] as f64 / 255.0,
            );
            lums.push(lum as f32);
            x += step;
        }
        y += step;
    }
    if lums.is_empty() {
        return [0.0; PCT_DIM];
    }
    lums.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = lums.len();
    let mut out = [0.0f32; PCT_DIM];
    for (i, pr) in PCT_PROBS.iter().enumerate() {
        let idx = ((n - 1) as f64 * pr).round() as usize;
        out[i] = lums[idx.min(n - 1)];
    }
    out
}

/// Extract a deterministic 40-dim scene + spatial + color-band + luminance-percentile vector.
pub fn extract_image_features(img: &RgbaImage) -> Vec<f32> {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return vec![0.0; FEATURE_DIM];
    }
    let total_px = (w as usize) * (h as usize);
    let step = ((total_px as f64) / 25_000.0).sqrt().ceil().max(1.0) as u32;

    let mut bins = [0u64; 16];
    let mut lums = Vec::with_capacity((total_px / (step as usize * step as usize)) + 16);
    let mut sum_l = 0.0f64;
    let mut sum_l2 = 0.0f64;
    let mut sum_sat = 0.0f64;
    let mut dark = 0u64;
    let mut bright = 0u64;

    // Spatial zones (top / mid / bottom thirds)
    let (mut top_l, mut mid_l, mut bot_l) = (0.0f64, 0.0f64, 0.0f64);
    let (mut top_n, mut mid_n, mut bot_n) = (0u64, 0u64, 0u64);
    let (mut top_blue, mut mid_warm, mut bot_green) = (0u64, 0u64, 0u64);

    // Color-band counters
    let (mut c_blue, mut c_green, mut c_warm, mut c_red, mut c_cyan, mut c_neut, mut c_hisat) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut n = 0u64;

    let y1 = h / 3;
    let y2 = (h * 2) / 3;
    let mut y = 0u32;
    while y < h {
        let mut x = 0u32;
        while x < w {
            let p = img.get_pixel(x, y).0;
            let r = p[0] as f64 / 255.0;
            let g = p[1] as f64 / 255.0;
            let b = p[2] as f64 / 255.0;
            let lum = rgb_to_lum(r, g, b);
            let cmax = r.max(g).max(b);
            let cmin = r.min(g).min(b);
            let delta = cmax - cmin;
            let sat = if cmax > 1e-6 { delta / cmax } else { 0.0 };
            let bi = ((lum * 16.0).floor() as usize).min(15);
            bins[bi] += 1;
            lums.push(lum as f32);
            sum_l += lum;
            sum_l2 += lum * lum;
            sum_sat += sat;
            if lum < 0.15 {
                dark += 1;
            }
            if lum > 0.85 {
                bright += 1;
            }

            // Hue classification (degrees)
            let mut is_blue = false;
            let mut is_green = false;
            let mut is_warm = false;
            if sat < 0.14 {
                c_neut += 1;
            } else {
                let hue = if delta < 1e-6 {
                    0.0
                } else if (cmax - r).abs() < 1e-9 {
                    60.0 * (((g - b) / delta).rem_euclid(6.0))
                } else if (cmax - g).abs() < 1e-9 {
                    60.0 * (((b - r) / delta) + 2.0)
                } else {
                    60.0 * (((r - g) / delta) + 4.0)
                };
                if (195.0..255.0).contains(&hue) {
                    c_blue += 1;
                    is_blue = true;
                } else if (75.0..165.0).contains(&hue) {
                    c_green += 1;
                    is_green = true;
                } else if (15.0..60.0).contains(&hue) {
                    c_warm += 1;
                    is_warm = true;
                } else if !(15.0..340.0).contains(&hue) {
                    c_red += 1;
                } else if (165.0..195.0).contains(&hue) {
                    c_cyan += 1;
                }
            }
            if sat > 0.45 {
                c_hisat += 1;
            }

            if y < y1 {
                top_l += lum;
                top_n += 1;
                if is_blue && lum > 0.25 {
                    top_blue += 1;
                }
            } else if y < y2 {
                mid_l += lum;
                mid_n += 1;
                if is_warm && lum > 0.20 {
                    mid_warm += 1;
                }
            } else {
                bot_l += lum;
                bot_n += 1;
                if is_green {
                    bot_green += 1;
                }
            }
            n += 1;
            x += step;
        }
        y += step;
    }

    let nf = n.max(1) as f64;
    let tn = top_n.max(1) as f64;
    let mn = mid_n.max(1) as f64;
    let bn = bot_n.max(1) as f64;

    lums.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let ln = lums.len().max(1);
    let mean_l = sum_l / nf;
    let var_l = (sum_l2 / nf - mean_l * mean_l).max(0.0);

    let mut out = Vec::with_capacity(FEATURE_DIM);
    for c in bins {
        out.push((c as f64 / nf) as f32);
    }
    for pr in PCT_PROBS {
        let idx = ((ln - 1) as f64 * pr).round() as usize;
        out.push(lums[idx.min(ln - 1)]);
    }
    out.push((top_l / tn) as f32);
    out.push((mid_l / mn) as f32);
    out.push((bot_l / bn) as f32);
    out.push((top_blue as f64 / tn) as f32);
    out.push((mid_warm as f64 / mn) as f32);
    out.push((bot_green as f64 / bn) as f32);
    out.push((c_blue as f64 / nf) as f32);
    out.push((c_green as f64 / nf) as f32);
    out.push((c_warm as f64 / nf) as f32);
    out.push((c_red as f64 / nf) as f32);
    out.push((c_cyan as f64 / nf) as f32);
    out.push((c_neut as f64 / nf) as f32);
    out.push((c_hisat as f64 / nf) as f32);
    out.push((sum_sat / nf) as f32);
    out.push(var_l.sqrt() as f32);
    out.push((dark as f64 / nf) as f32);
    out.push((bright as f64 / nf) as f32);
    out
}

/// Transparent deterministic scene genre classifier derived from v3 40-dim features.
pub fn classify_scene(feat: &[f32]) -> &'static str {
    if feat.len() < FEATURE_DIM {
        return "general";
    }
    let p50 = feat[19];
    let top_l = feat[23];
    let bot_l = feat[25];
    let top_blue = feat[26];
    let mid_warm = feat[27];
    let c_green = feat[30];
    let c_warm = feat[31];
    let c_neut = feat[34];
    let mean_sat = feat[36];
    let dark = feat[38];
    let bright = feat[39];

    if mean_sat < 0.08 {
        "monochrome"
    } else if p50 < 0.25 && dark > 0.35 {
        "night_lowkey"
    } else if p50 > 0.72 && bright > 0.25 {
        "high_key"
    } else if top_blue > 0.25 && top_l > bot_l + 0.06 {
        "landscape_sky"
    } else if c_green > 0.22 {
        "foliage_nature"
    } else if c_warm > 0.20 && mid_warm > 0.15 {
        "portrait_warm"
    } else if c_neut > 0.55 && p50 < 0.55 {
        "indoor_low_sat"
    } else {
        "general"
    }
}

pub fn scene_label(scene: &str, en: bool) -> &'static str {
    match (en, scene) {
        (true, "monochrome") => "Monochrome",
        (true, "night_lowkey") => "Night / Low-Key",
        (true, "high_key") => "High-Key",
        (true, "landscape_sky") => "Landscape / Sky",
        (true, "foliage_nature") => "Nature / Foliage",
        (true, "portrait_warm") => "Portrait / Warm",
        (true, "indoor_low_sat") => "Indoor / Neutral",
        (true, _) => "General",
        (false, "monochrome") => "モノクロ",
        (false, "night_lowkey") => "夜景・暗調",
        (false, "high_key") => "ハイキー",
        (false, "landscape_sky") => "風景・空",
        (false, "foliage_nature") => "自然・緑",
        (false, "portrait_warm") => "人物・暖色",
        (false, "indoor_low_sat") => "室内・低彩度",
        (false, _) => "一般",
    }
}

fn vec_to_adj(v: [f64; 8]) -> Adjustments {
    let f = |x: f64, lo: f64, hi: f64, def: f64| -> f32 {
        if x.is_finite() {
            x.clamp(lo, hi) as f32
        } else {
            def as f32
        }
    };
    Adjustments {
        exposure: f(v[0], -2.5, 2.5, 0.0),
        brightness: f(v[1], 0.7, 1.4, 1.0),
        contrast: f(v[2], 0.7, 1.5, 1.0),
        saturation: f(v[3], 0.6, 1.5, 1.0),
        shadows: f(v[4], -60.0, 60.0, 0.0).round() as i32,
        highlights: f(v[5], -60.0, 60.0, 0.0).round() as i32,
        temperature: f(v[6], -50.0, 50.0, 0.0).round() as i32,
        tint: f(v[7], -50.0, 50.0, 0.0).round() as i32,
        ..Adjustments::default()
    }
}

fn parse_adj_obj(obj: &serde_json::Map<String, Value>) -> [f64; 8] {
    [
        obj.get("exposure").and_then(|v| v.as_f64()).unwrap_or(0.0),
        obj.get("brightness")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0),
        obj.get("contrast").and_then(|v| v.as_f64()).unwrap_or(1.0),
        obj.get("saturation")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0),
        obj.get("shadows").and_then(|v| v.as_f64()).unwrap_or(0.0),
        obj.get("highlights")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0),
        obj.get("temperature")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0),
        obj.get("tint").and_then(|v| v.as_f64()).unwrap_or(0.0),
    ]
}

fn parse_vec_len(entry: &Value, key: &str, expected: usize) -> Option<Vec<f64>> {
    let arr = entry.get(key)?.as_array()?;
    if arr.len() != expected {
        return None;
    }
    let mut out = Vec::with_capacity(expected);
    for v in arr {
        let x = v.as_f64()?;
        if !x.is_finite() {
            return None;
        }
        out.push(x);
    }
    Some(out)
}

fn solve_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for i in 0..n {
        let mut piv = i;
        let mut best = a[i][i].abs();
        for (r, row) in a.iter().enumerate().skip(i + 1) {
            let v = row[i].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-12 || !best.is_finite() {
            return None;
        }
        if piv != i {
            a.swap(i, piv);
            b.swap(i, piv);
        }
        let diag = a[i][i];
        for r in (i + 1)..n {
            let factor = a[r][i] / diag;
            a[r][i] = 0.0;
            for c in (i + 1)..n {
                a[r][c] -= factor * a[i][c];
            }
            b[r] -= factor * b[i];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in (i + 1)..n {
            s -= a[i][c] * x[c];
        }
        let xi = s / a[i][i];
        if !xi.is_finite() {
            return None;
        }
        x[i] = xi;
    }
    Some(x)
}

/// Weighted closed-form Ridge regression with unregularized bias term.
fn predict_weighted_ridge<const K: usize>(
    samples: &[(Vec<f64>, [f64; K], f64)],
    query: &[f32],
    lambda: f64,
) -> Option<[f64; K]> {
    let fdim = query.len();
    if samples.len() < MIN_FT_SAMPLES || fdim == 0 {
        return None;
    }
    let d = fdim + 1;
    let mut xtx = vec![vec![0.0f64; d]; d];
    for (feat, _, w_s) in samples {
        for i in 0..d {
            let xi = if i < fdim { feat[i] } else { 1.0 };
            for j in 0..d {
                let xj = if j < fdim { feat[j] } else { 1.0 };
                xtx[i][j] += w_s * xi * xj;
            }
        }
    }
    for (i, row) in xtx.iter_mut().enumerate().take(fdim) {
        row[i] += lambda;
    }
    let mut pred = [0.0f64; K];
    for t in 0..K {
        let mut xty = vec![0.0f64; d];
        for (feat, y, w_s) in samples {
            for i in 0..d {
                let xi = if i < fdim { feat[i] } else { 1.0 };
                xty[i] += w_s * xi * y[t];
            }
        }
        let w = solve_linear(xtx.clone(), xty)?;
        let mut acc = w[fdim];
        for i in 0..fdim {
            acc += w[i] * query[i] as f64;
        }
        pred[t] = acc;
    }
    Some(pred)
}

/// Synthesize a monotonic, editable 5-point RGB tone curve that moves the slider-adjusted
/// brightness distribution toward the learned target distribution (`pred_after_pcts`).
fn synthesize_tone_curve(
    slider_pcts: &[f32; PCT_DIM],
    target_pcts: &[f64; PCT_DIM],
) -> Option<ToneCurveSet> {
    // Only apply curve when residual difference exceeds 0.02 (~5/255)
    let idxs = [1usize, 2, 3, 4, 5]; // p10, p25, p50, p75, p90
    let max_delta = idxs
        .iter()
        .map(|&i| (target_pcts[i] - slider_pcts[i] as f64).abs())
        .fold(0.0f64, f64::max);
    if max_delta < 0.02 {
        return None;
    }
    let mut pts = vec![[0.0f32, 0.0f32]];
    let mut prev_x = 0.0f32;
    let mut prev_y = 0.0f32;
    for &i in &idxs {
        let x = (slider_pcts[i].clamp(0.04, 0.96) * 255.0).round();
        if x < prev_x + 12.0 || x > 243.0 {
            continue;
        }
        let raw_delta = (target_pcts[i] - slider_pcts[i] as f64).clamp(-0.14, 0.14) * 255.0;
        let y = (x + raw_delta as f32).clamp(prev_y + 2.0, 253.0);
        pts.push([x, y.round()]);
        prev_x = x;
        prev_y = y.round();
    }
    pts.push([255.0, 255.0]);
    if pts.len() < 4 {
        return None;
    }
    let tc = ToneCurveSet {
        rgb: pts,
        ..Default::default()
    };
    Some(tc)
}

fn read_history(path: &Path) -> Vec<Value> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return Vec::new();
    };
    val.get("edit_history")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default()
}

/// Atomically write bytes to `target` via a sibling temporary file (`0600` on Unix from creation).
fn write_bytes_atomic_0600(target: &Path, tmp_ext: &str, bytes: &[u8]) -> Result<(), String> {
    let tmp = target.with_extension(tmp_ext);
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let mut f = opts.open(&tmp).map_err(|e| format!("open tmp: {e}"))?;
    f.write_all(bytes).map_err(|e| format!("write: {e}"))?;
    f.sync_all().map_err(|e| format!("sync: {e}"))?;
    drop(f);
    fs::rename(&tmp, target).map_err(|e| format!("rename: {e}"))?;
    Ok(())
}

/// Strictly load an existing profile before writing, refusing to clobber corrupt/empty/unreadable data.
fn read_history_for_update(path: &Path) -> Result<Vec<Value>, String> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let raw = fs::read(path).map_err(|e| format!("read existing profile: {e}"))?;
    let text = std::str::from_utf8(&raw).ok();
    if let Some(s) = text {
        if !s.trim().is_empty() {
            if let Ok(val) = serde_json::from_str::<Value>(s) {
                return Ok(val
                    .get("edit_history")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default());
            }
        }
    }
    let bak = path.with_extension("json.corrupt.bak");
    if !bak.exists() {
        let _ = write_bytes_atomic_0600(&bak, "json.corrupt.bak.tmp", &raw);
    }
    Err(format!(
        "refusing to overwrite unreadable/empty profile (preserved at {})",
        bak.display()
    ))
}

/// Preserve the previous valid profile atomically as `<user>.json.bak` (`0600` on Unix).
fn backup_existing_profile(path: &Path) {
    if path.is_file() {
        if let Ok(raw) = fs::read(path) {
            if !raw.is_empty() {
                let bak = path.with_extension("json.bak");
                let _ = write_bytes_atomic_0600(&bak, "json.bak.tmp", &raw);
            }
        }
    }
}

/// Record a user edit pair: before-image 40-dim features + scene genre + before/after luminance
/// percentiles (p05..p95) + 8 editable sliders + RGB tone curve. Written atomically (`0700`/`0600`).
pub fn record_user_style_pair_in_dir(
    base_dir: &Path,
    username: &str,
    before_preview: &RgbaImage,
    after_preview: Option<&RgbaImage>,
    adj: &Adjustments,
    en: bool,
) -> Result<(usize, usize, String), String> {
    fs::create_dir_all(base_dir).map_err(|e| format!("mkdir: {e}"))?;
    #[cfg(unix)]
    {
        let _ = fs::set_permissions(base_dir, fs::Permissions::from_mode(0o700));
    }
    let path = profile_path_for(base_dir, username);
    let mut hist = read_history_for_update(&path)?;
    let feat = extract_image_features(before_preview);
    let scene = classify_scene(&feat);
    let before_pcts: [f32; PCT_DIM] = feat[16..23].try_into().unwrap_or([0.0; PCT_DIM]);
    let after_img = after_preview
        .cloned()
        .unwrap_or_else(|| crate::pipeline::apply_adjustments(before_preview, adj));
    let after_pcts = extract_lum_percentiles(&after_img);
    let entry = json!({
        "version": 3,
        "scene": scene,
        "features": feat,
        "before_pcts": before_pcts,
        "after_pcts": after_pcts,
        "adjustments": {
            "exposure": adj.exposure,
            "brightness": adj.brightness,
            "contrast": adj.contrast,
            "saturation": adj.saturation,
            "shadows": adj.shadows,
            "highlights": adj.highlights,
            "temperature": adj.temperature,
            "tint": adj.tint,
        },
        "tone_curves": {
            "rgb": adj.tone_curves.channel(CurveChannel::Rgb),
        }
    });
    hist.push(entry);
    if hist.len() > MAX_HISTORY {
        let drop_n = hist.len() - MAX_HISTORY;
        hist.drain(0..drop_n);
    }
    let v3_n = hist
        .iter()
        .filter(|e| {
            parse_vec_len(e, "features", FEATURE_DIM).is_some()
                && parse_vec_len(e, "after_pcts", PCT_DIM).is_some()
        })
        .count();
    let v2_n = hist
        .iter()
        .filter(|e| parse_vec_len(e, "features", LEGACY_FEATURE_DIM_V2).is_some())
        .count();
    let feat_n = v3_n.max(v2_n);
    let payload = json!({
        "user": sanitize_username(username),
        "version": 3,
        "edit_history": hist,
    });
    let bytes = serde_json::to_vec_pretty(&payload).map_err(|e| format!("json: {e}"))?;
    backup_existing_profile(&path);
    write_bytes_atomic_0600(&path, "json.tmp", &bytes)?;

    let scene_n = hist
        .iter()
        .filter(|e| e.get("scene").and_then(|v| v.as_str()) == Some(scene))
        .count();
    let sc_lbl = scene_label(scene, en);
    let conf_lbl = scene_confidence_label(scene_n, en);
    let mode = if v3_n >= MIN_FT_SAMPLES {
        if en {
            format!(
                "Style learned [{sc_lbl}: {scene_n} {conf_lbl}] (FT+Tone active: n={v3_n}/{})",
                hist.len()
            )
        } else {
            format!(
                "スタイル学習済 [{sc_lbl}: {scene_n}件 {conf_lbl}] (系統+明度分布FT有効: n={v3_n}/{})",
                hist.len()
            )
        }
    } else if en {
        format!(
            "Style saved [{sc_lbl}: {scene_n} {conf_lbl}] ({feat_n}/{MIN_FT_SAMPLES} to enable FT)"
        )
    } else {
        format!("スタイル記録済 [{sc_lbl}: {scene_n}件 {conf_lbl}] ({feat_n}/{MIN_FT_SAMPLES} でFT有効)")
    };
    Ok((hist.len(), feat_n, mode))
}

pub fn record_user_style(
    username: &str,
    before_preview: &RgbaImage,
    adj: &Adjustments,
) -> Result<(usize, usize, String), String> {
    record_user_style_pair_in_dir(
        &user_profile_dir(),
        username,
        before_preview,
        None,
        adj,
        false,
    )
}

pub fn record_user_style_lang(
    username: &str,
    before_preview: &RgbaImage,
    after_preview: Option<&RgbaImage>,
    adj: &Adjustments,
    en: bool,
) -> Result<(usize, usize, String), String> {
    record_user_style_pair_in_dir(
        &user_profile_dir(),
        username,
        before_preview,
        after_preview,
        adj,
        en,
    )
}

pub fn profile_summary_in_dir(base_dir: &Path, username: &str) -> (usize, usize, &'static str) {
    let candidates = [
        profile_path_for(base_dir, username),
        profile_path_for(base_dir, "default"),
    ];
    for p in candidates {
        let hist = read_history(&p);
        if !hist.is_empty() {
            let v3_n = hist
                .iter()
                .filter(|e| {
                    parse_vec_len(e, "features", FEATURE_DIM).is_some()
                        && parse_vec_len(e, "after_pcts", PCT_DIM).is_some()
                })
                .count();
            if v3_n >= MIN_FT_SAMPLES {
                return (hist.len(), v3_n, "tone_ft_v3");
            }
            let v2_n = hist
                .iter()
                .filter(|e| parse_vec_len(e, "features", LEGACY_FEATURE_DIM_V2).is_some())
                .count();
            let mode = if v2_n >= MIN_FT_SAMPLES {
                "ridge_ft"
            } else {
                "mean"
            };
            return (hist.len(), v3_n.max(v2_n), mode);
        }
    }
    (0, 0, "auto_levels")
}

pub fn profile_summary(username: &str) -> (usize, usize, &'static str) {
    profile_summary_in_dir(&user_profile_dir(), username)
}

/// Predict editable adjustments (8 sliders + optional synthesized RGB tone curve matching
/// target luminance distribution p05..p95).
/// Priority: (1) v3 scene-weighted 40-dim Ridge + tone-distribution curve,
///           (2) v2 global 24-dim Ridge sliders, (3) legacy mean, (4) auto-levels.
pub fn predict_user_style_in_dir_lang(
    base_dir: &Path,
    username: &str,
    preview: &RgbaImage,
    en: bool,
) -> (Adjustments, String) {
    let candidates = [
        profile_path_for(base_dir, username),
        profile_path_for(base_dir, "default"),
    ];
    for p in candidates {
        let hist = read_history(&p);
        if hist.is_empty() {
            continue;
        }
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("profile");
        let query_v3 = extract_image_features(preview);
        let q_scene = classify_scene(&query_v3);
        let sc_lbl = scene_label(q_scene, en);

        let mut v3_adj_samples = Vec::new();
        let mut v3_pct_samples = Vec::new();
        let mut v2_samples = Vec::new();
        let mut same_scene_n = 0usize;
        let mut sum = [0.0f64; 8];
        let mut w_sum = 0.0f64;
        let mut count = 0usize;
        let hist_len = hist.len();

        for (idx, entry) in hist.iter().enumerate() {
            let a = entry.get("adjustments").or_else(|| entry.get("end_state"));
            let Some(obj) = a.and_then(|v| v.as_object()) else {
                continue;
            };
            let rec_w = recency_weight(idx, hist_len);
            let y = parse_adj_obj(obj);
            for i in 0..8 {
                sum[i] += rec_w * y[i];
            }
            w_sum += rec_w;
            count += 1;
            if let (Some(ft), Some(ap)) = (
                parse_vec_len(entry, "features", FEATURE_DIM),
                parse_vec_len(entry, "after_pcts", PCT_DIM),
            ) {
                let mut dist2 = 0.0f64;
                for i in 0..FEATURE_DIM {
                    let df = ft[i] - query_v3[i] as f64;
                    dist2 += df * df;
                }
                let e_scene = entry
                    .get("scene")
                    .and_then(|v| v.as_str())
                    .unwrap_or("general");
                let genre_boost = if e_scene == q_scene {
                    same_scene_n += 1;
                    2.5
                } else {
                    1.0
                };
                let weight = rec_w * genre_boost * (0.25 + (-dist2 / 1.5).exp());
                let ap_arr: [f64; PCT_DIM] = ap.try_into().unwrap_or([0.0; PCT_DIM]);
                v3_adj_samples.push((ft.clone(), y, weight));
                v3_pct_samples.push((ft, ap_arr, weight));
            } else if let Some(ft24) = parse_vec_len(entry, "features", LEGACY_FEATURE_DIM_V2) {
                v2_samples.push((ft24, y, rec_w));
            }
        }

        if v3_adj_samples.len() >= MIN_FT_SAMPLES {
            let lam = adaptive_ridge_lambda(v3_adj_samples.len());
            if let Some(pred_y) = predict_weighted_ridge(&v3_adj_samples, &query_v3, lam) {
                let mut adj = vec_to_adj(pred_y);
                let mut curve_applied = false;
                if let Some(pred_pcts) = predict_weighted_ridge(&v3_pct_samples, &query_v3, lam) {
                    let slider_img = crate::pipeline::apply_adjustments(preview, &adj);
                    let slider_pcts = extract_lum_percentiles(&slider_img);
                    if let Some(tc) = synthesize_tone_curve(&slider_pcts, &pred_pcts) {
                        adj.tone_curves = tc;
                        curve_applied = true;
                    }
                }
                let conf_lbl = scene_confidence_label(same_scene_n, en);
                let msg = if en {
                    format!(
                        "Personal Style FT [{sc_lbl}: {same_scene_n} {conf_lbl}] ({name}, n={}, curve={})",
                        v3_adj_samples.len(),
                        if curve_applied { "on" } else { "off" }
                    )
                } else {
                    format!(
                        "個人スタイルFT [{sc_lbl}: {same_scene_n}件 {conf_lbl}] ({name}, n={}, カーブ={})",
                        v3_adj_samples.len(),
                        if curve_applied { "適用" } else { "なし" }
                    )
                };
                return (adj, msg);
            }
        }
        if v2_samples.len() >= MIN_FT_SAMPLES {
            let q24 = &query_v3[..LEGACY_FEATURE_DIM_V2];
            let lam = adaptive_ridge_lambda(v2_samples.len());
            if let Some(pred) = predict_weighted_ridge(&v2_samples, q24, lam) {
                let msg = if en {
                    format!("Personal Style FT v2 ({name}, n={})", v2_samples.len())
                } else {
                    format!("個人スタイルFT v2 ({name}, n={})", v2_samples.len())
                };
                return (vec_to_adj(pred), msg);
            }
        }
        if count >= 1 {
            let denom = w_sum.max(1e-9);
            let mean = sum.map(|s| s / denom);
            let msg = if en {
                format!("Style mean ({name}, n={count})")
            } else {
                format!("学習スタイル平均適用 ({name}, n={count})")
            };
            return (vec_to_adj(mean), msg);
        }
    }

    let mut adj = Adjustments::default();
    let (br, co, sh, hi) = compute_auto_levels(preview);
    adj.brightness = br;
    adj.contrast = co;
    adj.shadows = sh;
    adj.highlights = hi;
    let msg = if en {
        "No style history -> auto-levels fallback".into()
    } else {
        "学習履歴なし → 自動レベル解析で補正".into()
    };
    (adj, msg)
}

pub fn predict_user_style(username: &str, preview: &RgbaImage) -> (Adjustments, String) {
    predict_user_style_in_dir_lang(&user_profile_dir(), username, preview, false)
}

pub fn predict_user_style_lang(
    username: &str,
    preview: &RgbaImage,
    en: bool,
) -> (Adjustments, String) {
    predict_user_style_in_dir_lang(&user_profile_dir(), username, preview, en)
}

/// Export the user's style profile JSON to a chosen file path (`0600` on Unix).
pub fn export_profile_json(username: &str, out_path: &Path) -> Result<usize, String> {
    let src = profile_path_for(&user_profile_dir(), username);
    if !src.is_file() {
        return Err("style profile not found".into());
    }
    let raw = fs::read_to_string(&src).map_err(|e| format!("read profile: {e}"))?;
    let v: Value = serde_json::from_str(&raw).map_err(|e| format!("invalid profile json: {e}"))?;
    let count = v
        .get("edit_history")
        .and_then(|x| x.as_array())
        .map(Vec::len)
        .unwrap_or(0);
    if let Some(par) = out_path.parent() {
        if !par.as_os_str().is_empty() {
            fs::create_dir_all(par).map_err(|e| format!("mkdir: {e}"))?;
        }
    }
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let mut f = opts.open(out_path).map_err(|e| format!("open out: {e}"))?;
    f.write_all(raw.as_bytes())
        .map_err(|e| format!("write out: {e}"))?;
    Ok(count)
}

/// Import and validate a style profile JSON (<= 2 MB) into the active user's profile atomically.
pub fn import_profile_json(in_path: &Path, username: &str) -> Result<usize, String> {
    const MAX_PROFILE_BYTES: u64 = 2 * 1024 * 1024;
    let meta = fs::metadata(in_path).map_err(|e| format!("stat import: {e}"))?;
    if meta.len() > MAX_PROFILE_BYTES {
        return Err("profile file exceeds 2 MB limit".into());
    }
    let raw = fs::read_to_string(in_path).map_err(|e| format!("read import: {e}"))?;
    let v: Value = serde_json::from_str(&raw).map_err(|e| format!("invalid profile json: {e}"))?;
    let hist = v
        .get("edit_history")
        .and_then(|x| x.as_array())
        .ok_or("missing edit_history array")?;
    let trimmed: Vec<Value> = if hist.len() > MAX_HISTORY {
        hist[hist.len() - MAX_HISTORY..].to_vec()
    } else {
        hist.clone()
    };
    let dir = user_profile_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir: {e}"))?;
    #[cfg(unix)]
    {
        let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
    }
    let payload = json!({
        "user": sanitize_username(username),
        "version": v.get("version").and_then(|x| x.as_u64()).unwrap_or(3),
        "edit_history": trimmed,
    });
    let dest = profile_path_for(&dir, username);
    let bytes = serde_json::to_vec_pretty(&payload).map_err(|e| format!("json: {e}"))?;
    backup_existing_profile(&dest);
    write_bytes_atomic_0600(&dest, "json.tmp", &bytes)?;
    Ok(trimmed.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn make_scene_img(top: [u8; 3], mid: [u8; 3], bot: [u8; 3]) -> RgbaImage {
        let mut img = RgbaImage::new(60, 60);
        for y in 0..60 {
            let c = if y < 20 {
                top
            } else if y < 40 {
                mid
            } else {
                bot
            };
            for x in 0..60 {
                // Slight gradient so histogram spreads naturally
                let d = ((x as i32 - 30) / 6).clamp(-10, 10);
                let px = [
                    (c[0] as i32 + d).clamp(0, 255) as u8,
                    (c[1] as i32 + d).clamp(0, 255) as u8,
                    (c[2] as i32 + d).clamp(0, 255) as u8,
                    255,
                ];
                img.put_pixel(x, y, Rgba(px));
            }
        }
        img
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("miru_style_v3_{}_{}", std::process::id(), tag));
        let _ = fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn corrupt_profile_is_backed_up_and_never_clobbered() {
        let dir = tempfile::tempdir().unwrap();
        let p = profile_path_for(dir.path(), "tester");
        fs::write(&p, "{broken json").unwrap();
        let img = make_scene_img([120, 120, 120], [100, 100, 100], [80, 80, 80]);
        let adj = Adjustments::default();
        let res = record_user_style_pair_in_dir(dir.path(), "tester", &img, None, &adj, true);
        assert!(res.is_err());
        assert_eq!(fs::read_to_string(&p).unwrap(), "{broken json");
        let corrupt_bak = p.with_extension("json.corrupt.bak");
        assert!(corrupt_bak.is_file());
        #[cfg(unix)]
        assert_eq!(
            fs::metadata(&corrupt_bak).unwrap().permissions().mode() & 0o777,
            0o600
        );

        // Second corrupt save must not overwrite the original .corrupt.bak
        fs::write(&p, "{different broken").unwrap();
        let res2 = record_user_style_pair_in_dir(dir.path(), "tester", &img, None, &adj, true);
        assert!(res2.is_err());
        assert_eq!(fs::read_to_string(&corrupt_bak).unwrap(), "{broken json");

        // Empty truncated file must also be refused rather than silently wiped
        let p_empty = profile_path_for(dir.path(), "empty_user");
        fs::write(&p_empty, "").unwrap();
        let res3 = record_user_style_pair_in_dir(dir.path(), "empty_user", &img, None, &adj, true);
        assert!(res3.is_err());
        assert!(p_empty.with_extension("json.corrupt.bak").is_file());
    }

    #[test]
    fn sanitize_blocks_traversal() {
        assert_eq!(sanitize_username("../etc/passwd"), "etcpasswd");
        assert_eq!(sanitize_username(".."), "default");
        assert_eq!(sanitize_username("miru_01-ok"), "miru_01-ok");
        assert_eq!(sanitize_username("CON"), "profile_CON");
        assert_eq!(sanitize_username("nul"), "profile_nul");
        assert_eq!(sanitize_username("COM1"), "profile_COM1");
        assert_eq!(sanitize_username("lpt9"), "profile_lpt9");
    }

    #[test]
    fn atomic_backup_and_recency_adaptation_work() {
        let dir = tempfile::tempdir().unwrap();
        let img = make_scene_img([95, 165, 240], [120, 130, 110], [65, 95, 55]);
        // Old habit: cool temperature (-30) for 40 edits
        let old_adj = Adjustments {
            temperature: -30,
            exposure: -0.2,
            ..Adjustments::default()
        };
        for _ in 0..40 {
            record_user_style_pair_in_dir(dir.path(), "evolving", &img, None, &old_adj, true)
                .unwrap();
        }
        let bak = profile_path_for(dir.path(), "evolving").with_extension("json.bak");
        assert!(bak.is_file());
        #[cfg(unix)]
        assert_eq!(
            fs::metadata(&bak).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let (pred_early, _) = predict_user_style_in_dir_lang(dir.path(), "evolving", &img, true);
        assert!(
            pred_early.temperature < -20,
            "pred={}",
            pred_early.temperature
        );

        // Recent habit shift: warm temperature (+30) for 40 edits -> recency weighting pulls prediction positive
        let new_adj = Adjustments {
            temperature: 30,
            exposure: 0.4,
            ..Adjustments::default()
        };
        for _ in 0..40 {
            record_user_style_pair_in_dir(dir.path(), "evolving", &img, None, &new_adj, true)
                .unwrap();
        }
        let (pred_late, msg_late) =
            predict_user_style_in_dir_lang(dir.path(), "evolving", &img, true);
        assert!(
            pred_late.temperature > 0,
            "expected recency shift > 0, got {}",
            pred_late.temperature
        );
        assert!(msg_late.contains("mature"), "msg={msg_late}");
    }

    #[test]
    fn scene_classifier_distinguishes_sky_night_and_mono() {
        let sky = make_scene_img([95, 165, 240], [120, 130, 110], [65, 95, 55]);
        let night = make_scene_img([12, 18, 30], [28, 30, 38], [18, 20, 24]);
        let mono = make_scene_img([80, 80, 80], [120, 120, 120], [160, 160, 160]);
        assert_eq!(
            classify_scene(&extract_image_features(&sky)),
            "landscape_sky"
        );
        assert_eq!(
            classify_scene(&extract_image_features(&night)),
            "night_lowkey"
        );
        assert_eq!(classify_scene(&extract_image_features(&mono)), "monochrome");
    }

    #[test]
    fn v3_scene_and_tone_distribution_beats_mean_and_auto_levels() {
        let dir = temp_dir("v3_mae");
        // Train distinct habits per genre:
        //  - landscape_sky: keep crisp contrast, cool temp (-12), modest highlights (-30)
        //  - night_lowkey:  lift shadows strongly (+45), positive EV (+0.8), warm temp (+16)
        let sky_train = [
            ([85, 155, 235], [125, 135, 115], [60, 95, 50]),
            ([100, 175, 245], [135, 140, 120], [70, 105, 55]),
            ([75, 145, 225], [110, 120, 100], [55, 85, 45]),
            ([110, 180, 250], [140, 150, 130], [75, 110, 65]),
        ];
        let night_train = [
            ([10, 14, 24], [25, 28, 35], [18, 20, 24]),
            ([15, 20, 34], [32, 34, 42], [22, 24, 28]),
            ([8, 12, 20], [20, 22, 28], [14, 16, 20]),
            ([18, 22, 38], [38, 40, 48], [26, 28, 34]),
        ];
        for (t, m, b) in sky_train {
            let img = make_scene_img(t, m, b);
            let mut adj = Adjustments {
                exposure: -0.1,
                contrast: 1.18,
                saturation: 1.15,
                shadows: 8,
                highlights: -32,
                temperature: -12,
                ..Adjustments::default()
            };
            // Deliberate S-curve for sky photos
            adj.tone_curves.rgb = vec![[0.0, 0.0], [64.0, 50.0], [192.0, 206.0], [255.0, 255.0]];
            record_user_style_pair_in_dir(&dir, "pro", &img, None, &adj, true).unwrap();
        }
        for (t, m, b) in night_train {
            let img = make_scene_img(t, m, b);
            let mut adj = Adjustments {
                exposure: 0.85,
                contrast: 1.05,
                saturation: 1.08,
                shadows: 46,
                highlights: -15,
                temperature: 16,
                ..Adjustments::default()
            };
            // Lifted shadow toe for night photos
            adj.tone_curves.rgb = vec![[0.0, 0.0], [45.0, 72.0], [140.0, 158.0], [255.0, 255.0]];
            record_user_style_pair_in_dir(&dir, "pro", &img, None, &adj, true).unwrap();
        }

        // Verify 0600 file perms
        #[cfg(unix)]
        {
            let mode = fs::metadata(profile_path_for(&dir, "pro"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Held-out sky & night images
        let test_cases = [
            (
                make_scene_img([92, 162, 238], [122, 132, 112], [62, 96, 52]),
                {
                    let mut a = Adjustments {
                        exposure: -0.1,
                        contrast: 1.18,
                        saturation: 1.15,
                        shadows: 8,
                        highlights: -32,
                        temperature: -12,
                        ..Adjustments::default()
                    };
                    a.tone_curves.rgb =
                        vec![[0.0, 0.0], [64.0, 50.0], [192.0, 206.0], [255.0, 255.0]];
                    a
                },
            ),
            (make_scene_img([12, 17, 29], [29, 31, 39], [20, 22, 26]), {
                let mut a = Adjustments {
                    exposure: 0.85,
                    contrast: 1.05,
                    saturation: 1.08,
                    shadows: 46,
                    highlights: -15,
                    temperature: 16,
                    ..Adjustments::default()
                };
                a.tone_curves.rgb = vec![[0.0, 0.0], [45.0, 72.0], [140.0, 158.0], [255.0, 255.0]];
                a
            }),
        ];

        let pct_mae = |a: &[f32; PCT_DIM], b: &[f32; PCT_DIM]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .sum::<f32>()
                / PCT_DIM as f32
        };
        let (mut m_auto, mut m_mean, mut m_v3, mut m_temp_mean, mut m_temp_v3) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (img, gt_adj) in &test_cases {
            let gt_out = crate::pipeline::apply_adjustments(img, gt_adj);
            let gt_pcts = extract_lum_percentiles(&gt_out);
            let (pred_v3, msg) = predict_user_style_in_dir_lang(&dir, "pro", img, true);
            assert!(msg.contains("Personal Style FT"), "msg={msg}");
            let v3_out = crate::pipeline::apply_adjustments(img, &pred_v3);
            let v3_pcts = extract_lum_percentiles(&v3_out);

            let (br, co, sh, hi) = compute_auto_levels(img);
            let auto_adj = Adjustments {
                brightness: br,
                contrast: co,
                shadows: sh,
                highlights: hi,
                ..Adjustments::default()
            };
            let auto_pcts =
                extract_lum_percentiles(&crate::pipeline::apply_adjustments(img, &auto_adj));

            let mean_adj = Adjustments {
                exposure: 0.375,
                contrast: 1.115,
                saturation: 1.115,
                shadows: 27,
                highlights: -24,
                temperature: 2,
                ..Adjustments::default()
            };
            let mean_pcts =
                extract_lum_percentiles(&crate::pipeline::apply_adjustments(img, &mean_adj));

            m_auto += pct_mae(&auto_pcts, &gt_pcts);
            m_mean += pct_mae(&mean_pcts, &gt_pcts);
            m_v3 += pct_mae(&v3_pcts, &gt_pcts);
            m_temp_mean += (mean_adj.temperature - gt_adj.temperature).abs() as f32;
            m_temp_v3 += (pred_v3.temperature - gt_adj.temperature).abs() as f32;
        }
        m_auto /= 2.0;
        m_mean /= 2.0;
        m_v3 /= 2.0;
        m_temp_mean /= 2.0;
        m_temp_v3 /= 2.0;
        println!("BENCH_V3_PCT_MAE auto_levels={m_auto:.4} mean={m_mean:.4} v3={m_v3:.4} | temp_MAE mean={m_temp_mean:.1} v3={m_temp_v3:.1}");
        assert!(
            m_v3 < m_mean && m_v3 < m_auto,
            "v3={m_v3} mean={m_mean} auto={m_auto}"
        );
        assert!(
            m_temp_v3 < m_temp_mean * 0.5,
            "temp_v3={m_temp_v3} temp_mean={m_temp_mean}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_json_falls_back_to_mean() {
        let dir = temp_dir("legacy");
        fs::create_dir_all(&dir).unwrap();
        let p = profile_path_for(&dir, "bob");
        fs::write(
            &p,
            r#"{"edit_history":[{"adjustments":{"brightness":1.2,"contrast":1.15,"saturation":1.05,"shadows":10,"highlights":-10,"temperature":5}}]}"#,
        )
        .unwrap();
        let (adj, msg) = predict_user_style_in_dir_lang(
            &dir,
            "bob",
            &make_scene_img([120; 3], [120; 3], [120; 3]),
            false,
        );
        assert!(msg.contains("平均"), "msg={msg}");
        assert!((adj.brightness - 1.2).abs() < 1e-3);
        assert_eq!(adj.shadows, 10);
        let _ = fs::remove_dir_all(&dir);
    }
}
