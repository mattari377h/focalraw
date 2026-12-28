use crate::model::Adjustments;
use crate::pipeline::compute_auto_levels;
use image::RgbaImage;
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

pub const FEATURE_DIM: usize = 24;
pub const MIN_FT_SAMPLES: usize = 5;
const MAX_HISTORY: usize = 200;
const RIDGE_LAMBDA: f64 = 0.5;

/// Sanitize username to prevent path traversal (`../`, `/`, `\`, hidden dotfiles, NUL).
pub fn sanitize_username(username: &str) -> String {
    let cleaned: String = username
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(48)
        .collect();
    if cleaned.is_empty() {
        "default".into()
    } else {
        cleaned
    }
}

fn user_profile_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home)
        .join(".image_editor_data")
        .join("user_profiles")
}

pub fn profile_path_for(base_dir: &Path, username: &str) -> PathBuf {
    base_dir.join(format!("{}.json", sanitize_username(username)))
}

/// Extract a deterministic 24-dim luminance/color feature vector from a preview image.
/// [0..16]: 16-bin luminance histogram, [16]: mean lum, [17]: std lum,
/// [18..21]: mean RGB, [21]: mean saturation, [22]: dark ratio (<0.15), [23]: bright ratio (>0.85).
pub fn extract_image_features(img: &RgbaImage) -> Vec<f32> {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return vec![0.0; FEATURE_DIM];
    }
    let total_px = (w as usize) * (h as usize);
    let step = ((total_px as f64) / 25_000.0).sqrt().ceil().max(1.0) as u32;

    let mut bins = [0u64; 16];
    let mut sum_l = 0.0f64;
    let mut sum_l2 = 0.0f64;
    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut sum_sat = 0.0f64;
    let mut dark = 0u64;
    let mut bright = 0u64;
    let mut n = 0u64;

    let mut y = 0u32;
    while y < h {
        let mut x = 0u32;
        while x < w {
            let p = img.get_pixel(x, y).0;
            let r = p[0] as f64 / 255.0;
            let g = p[1] as f64 / 255.0;
            let b = p[2] as f64 / 255.0;
            let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let cmax = r.max(g).max(b);
            let cmin = r.min(g).min(b);
            let sat = if cmax > 1e-6 {
                (cmax - cmin) / cmax
            } else {
                0.0
            };
            let bi = ((lum * 16.0).floor() as usize).min(15);
            bins[bi] += 1;
            sum_l += lum;
            sum_l2 += lum * lum;
            sum_r += r;
            sum_g += g;
            sum_b += b;
            sum_sat += sat;
            if lum < 0.15 {
                dark += 1;
            }
            if lum > 0.85 {
                bright += 1;
            }
            n += 1;
            x += step;
        }
        y += step;
    }

    let nf = n.max(1) as f64;
    let mean_l = sum_l / nf;
    let var_l = (sum_l2 / nf - mean_l * mean_l).max(0.0);
    let mut out = Vec::with_capacity(FEATURE_DIM);
    for c in bins {
        out.push((c as f64 / nf) as f32);
    }
    out.push(mean_l as f32);
    out.push(var_l.sqrt() as f32);
    out.push((sum_r / nf) as f32);
    out.push((sum_g / nf) as f32);
    out.push((sum_b / nf) as f32);
    out.push((sum_sat / nf) as f32);
    out.push((dark as f64 / nf) as f32);
    out.push((bright as f64 / nf) as f32);
    out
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

fn parse_features(entry: &Value) -> Option<Vec<f64>> {
    let arr = entry.get("features")?.as_array()?;
    if arr.len() != FEATURE_DIM {
        return None;
    }
    let mut out = Vec::with_capacity(FEATURE_DIM);
    for v in arr {
        let x = v.as_f64()?;
        if !x.is_finite() {
            return None;
        }
        out.push(x);
    }
    Some(out)
}

/// Solve symmetric positive-definite linear system A * x = b via Gaussian elimination with partial pivoting.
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

/// Fit closed-form Ridge regression with unregularized bias term (`w[FEATURE_DIM]`).
fn predict_ridge(samples: &[(Vec<f64>, [f64; 8])], query: &[f32], lambda: f64) -> Option<[f64; 8]> {
    if samples.len() < MIN_FT_SAMPLES || query.len() != FEATURE_DIM {
        return None;
    }
    let d = FEATURE_DIM + 1;
    let mut xtx = vec![vec![0.0f64; d]; d];
    for (feat, _) in samples {
        for i in 0..d {
            let xi = if i < FEATURE_DIM { feat[i] } else { 1.0 };
            for j in 0..d {
                let xj = if j < FEATURE_DIM { feat[j] } else { 1.0 };
                xtx[i][j] += xi * xj;
            }
        }
    }
    for (i, row) in xtx.iter_mut().enumerate().take(FEATURE_DIM) {
        row[i] += lambda;
    }
    let mut pred = [0.0f64; 8];
    for t in 0..8 {
        let mut xty = vec![0.0f64; d];
        for (feat, y) in samples {
            for i in 0..d {
                let xi = if i < FEATURE_DIM { feat[i] } else { 1.0 };
                xty[i] += xi * y[t];
            }
        }
        let w = solve_linear(xtx.clone(), xty)?;
        let mut acc = w[FEATURE_DIM];
        for i in 0..FEATURE_DIM {
            acc += w[i] * query[i] as f64;
        }
        pred[t] = acc;
    }
    Some(pred)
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

/// Record a user edit (before-image features + editable slider values) safely with 0600 atomic write.
pub fn record_user_style_in_dir(
    base_dir: &Path,
    username: &str,
    before_preview: &RgbaImage,
    adj: &Adjustments,
) -> Result<(usize, usize, String), String> {
    fs::create_dir_all(base_dir).map_err(|e| format!("mkdir: {e}"))?;
    #[cfg(unix)]
    {
        let _ = fs::set_permissions(base_dir, fs::Permissions::from_mode(0o700));
    }
    let path = profile_path_for(base_dir, username);
    let mut hist = read_history(&path);
    let feat = extract_image_features(before_preview);
    let entry = json!({
        "features": feat,
        "adjustments": {
            "exposure": adj.exposure,
            "brightness": adj.brightness,
            "contrast": adj.contrast,
            "saturation": adj.saturation,
            "shadows": adj.shadows,
            "highlights": adj.highlights,
            "temperature": adj.temperature,
            "tint": adj.tint,
        }
    });
    hist.push(entry);
    if hist.len() > MAX_HISTORY {
        let drop_n = hist.len() - MAX_HISTORY;
        hist.drain(0..drop_n);
    }
    let feat_n = hist.iter().filter(|e| parse_features(e).is_some()).count();
    let payload = json!({
        "user": sanitize_username(username),
        "version": 2,
        "edit_history": hist,
    });
    let tmp = path.with_extension("json.tmp");
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let mut f = opts.open(&tmp).map_err(|e| format!("open tmp: {e}"))?;
    let bytes = serde_json::to_vec_pretty(&payload).map_err(|e| format!("json: {e}"))?;
    f.write_all(&bytes).map_err(|e| format!("write: {e}"))?;
    f.sync_all().map_err(|e| format!("sync: {e}"))?;
    drop(f);
    fs::rename(&tmp, &path).map_err(|e| format!("rename: {e}"))?;
    let mode = if feat_n >= MIN_FT_SAMPLES {
        format!("スタイル学習済 (FT有効: n={feat_n}/{})", hist.len())
    } else {
        format!("スタイル記録済 (平均モード: {feat_n}/{MIN_FT_SAMPLES} でFT有効)")
    };
    Ok((hist.len(), feat_n, mode))
}

pub fn record_user_style(
    username: &str,
    before_preview: &RgbaImage,
    adj: &Adjustments,
) -> Result<(usize, usize, String), String> {
    record_user_style_in_dir(&user_profile_dir(), username, before_preview, adj)
}

pub fn profile_summary_in_dir(base_dir: &Path, username: &str) -> (usize, usize, &'static str) {
    let candidates = [
        profile_path_for(base_dir, username),
        profile_path_for(base_dir, "default"),
    ];
    for p in candidates {
        let hist = read_history(&p);
        if !hist.is_empty() {
            let feat_n = hist.iter().filter(|e| parse_features(e).is_some()).count();
            let mode = if feat_n >= MIN_FT_SAMPLES {
                "ridge_ft"
            } else {
                "mean"
            };
            return (hist.len(), feat_n, mode);
        }
    }
    (0, 0, "auto_levels")
}

pub fn profile_summary(username: &str) -> (usize, usize, &'static str) {
    profile_summary_in_dir(&user_profile_dir(), username)
}

/// Predict editable slider starting point from user edit history.
/// Priority: (1) Ridge FT over 24-dim image features (`>=5` samples), (2) legacy mean (`>=1`), (3) auto-levels.
pub fn predict_user_style_in_dir(
    base_dir: &Path,
    username: &str,
    preview: &RgbaImage,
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
        let mut feat_samples = Vec::new();
        let mut sum = [0.0f64; 8];
        let mut count = 0usize;
        for entry in &hist {
            let a = entry.get("adjustments").or_else(|| entry.get("end_state"));
            let Some(obj) = a.and_then(|v| v.as_object()) else {
                continue;
            };
            let y = parse_adj_obj(obj);
            for i in 0..8 {
                sum[i] += y[i];
            }
            count += 1;
            if let Some(ft) = parse_features(entry) {
                feat_samples.push((ft, y));
            }
        }
        if feat_samples.len() >= MIN_FT_SAMPLES {
            let query = extract_image_features(preview);
            if let Some(pred) = predict_ridge(&feat_samples, &query, RIDGE_LAMBDA) {
                return (
                    vec_to_adj(pred),
                    format!(
                        "個人スタイルFT適用 ({name}, Ridge, n={})",
                        feat_samples.len()
                    ),
                );
            }
        }
        if count >= 1 {
            let mean = sum.map(|s| s / count as f64);
            return (
                vec_to_adj(mean),
                format!("学習スタイル平均適用 ({name}, n={count})"),
            );
        }
    }

    let mut adj = Adjustments::default();
    let (br, co, sh, hi) = compute_auto_levels(preview);
    adj.brightness = br;
    adj.contrast = co;
    adj.shadows = sh;
    adj.highlights = hi;
    (adj, "学習履歴なし → 自動レベル解析で補正".into())
}

pub fn predict_user_style(username: &str, preview: &RgbaImage) -> (Adjustments, String) {
    predict_user_style_in_dir(&user_profile_dir(), username, preview)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn solid_img(r: u8, g: u8, b: u8) -> RgbaImage {
        RgbaImage::from_pixel(32, 32, Rgba([r, g, b, 255]))
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let p =
            std::env::temp_dir().join(format!("miru_style_test_{}_{}", std::process::id(), tag));
        let _ = fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn sanitize_blocks_traversal() {
        assert_eq!(sanitize_username("../etc/passwd"), "etcpasswd");
        assert_eq!(sanitize_username(".."), "default");
        assert_eq!(sanitize_username("miru_01-ok"), "miru_01-ok");
    }

    #[test]
    fn record_and_predict_ridge_beats_mean_on_exposure_habit() {
        let dir = temp_dir("ridge");
        // Synthetic habit: user brightens dark photos (+EV) and darkens bright photos (-EV)
        let train_lums = [30u8, 50, 75, 100, 130, 160, 190, 215, 235];
        for l in train_lums {
            let img = solid_img(l, l, l);
            let target_ev = (128.0 - l as f32) / 128.0; // linear exposure habit
            let adj = Adjustments {
                exposure: target_ev,
                brightness: 1.0 + 0.15 * target_ev,
                contrast: 1.1,
                ..Adjustments::default()
            };
            record_user_style_in_dir(&dir, "alice", &img, &adj).unwrap();
        }
        // Check 0600 permissions on unix
        #[cfg(unix)]
        {
            let mode = fs::metadata(profile_path_for(&dir, "alice"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
        // Held-out dark (40) vs bright (220) images
        let dark_test = solid_img(40, 40, 40);
        let bright_test = solid_img(220, 220, 220);
        let (p_dark, msg_d) = predict_user_style_in_dir(&dir, "alice", &dark_test);
        let (p_bright, _) = predict_user_style_in_dir(&dir, "alice", &bright_test);
        assert!(msg_d.contains("Ridge"), "msg={msg_d}");
        assert!(
            p_dark.exposure > p_bright.exposure + 0.4,
            "dark={} bright={}",
            p_dark.exposure,
            p_bright.exposure
        );
        // Compute held-out MAE vs naive mean (mean EV ≈ 0.0)
        let err_dark_ft = (p_dark.exposure - (128.0 - 40.0) / 128.0).abs();
        let err_bright_ft = (p_bright.exposure - (128.0 - 220.0) / 128.0).abs();
        let mae_ft = (err_dark_ft + err_bright_ft) / 2.0;
        let mae_mean = ((0.0_f32 - (128.0 - 40.0) / 128.0).abs()
            + (0.0_f32 - (128.0 - 220.0) / 128.0).abs())
            / 2.0;
        assert!(
            mae_ft < mae_mean * 0.5,
            "mae_ft={mae_ft} mae_mean={mae_mean}"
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
        let (adj, msg) = predict_user_style_in_dir(&dir, "bob", &solid_img(120, 120, 120));
        assert!(msg.contains("平均"), "msg={msg}");
        assert!((adj.brightness - 1.2).abs() < 1e-3);
        assert_eq!(adj.shadows, 10);
        let _ = fs::remove_dir_all(&dir);
    }
}
