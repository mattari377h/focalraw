use crate::model::Adjustments;
use crate::style_ai::{sanitize_username, user_profile_dir};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Privacy-preserving local delta log entry for measuring how much manual adjustment
/// remains after `style_ai` applies an initial proposal (`(ai_proposed, human_final)`).
/// No file path, filename, or image bytes are stored.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaEntry {
    pub ts_unix: u64,
    pub elapsed_ms: u64,
    pub ai_proposed: Adjustments,
    pub human_final: Adjustments,
    pub changed_sliders: usize,
    pub total_sliders: usize,
    pub mean_norm_delta: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaSummary {
    pub count: usize,
    pub unchanged_slider_rate: f32,
    pub mean_norm_delta: f32,
    pub mean_elapsed_sec: f32,
}

/// Compute normalized per-slider delta between an AI proposal and the human's final export.
/// Uses standard deadbands so tiny floating-point rounding doesn't count as a manual edit.
pub fn compute_slider_delta(ai: &Adjustments, human: &Adjustments) -> (usize, usize, f32) {
    let pairs: [(f32, f32, f32); 11] = [
        ((human.exposure - ai.exposure).abs(), 6.0, 0.05),
        ((human.brightness - ai.brightness).abs(), 2.0, 0.02),
        ((human.contrast - ai.contrast).abs(), 2.0, 0.02),
        ((human.saturation - ai.saturation).abs(), 2.0, 0.02),
        ((human.shadows - ai.shadows).abs() as f32, 200.0, 2.0),
        ((human.highlights - ai.highlights).abs() as f32, 200.0, 2.0),
        (
            (human.temperature - ai.temperature).abs() as f32,
            200.0,
            2.0,
        ),
        ((human.tint - ai.tint).abs() as f32, 200.0, 2.0),
        ((human.sharpness - ai.sharpness).abs(), 3.0, 0.05),
        ((human.blur - ai.blur).abs(), 15.0, 0.1),
        ((human.vignette - ai.vignette).abs() as f32, 200.0, 2.0),
    ];
    let mut changed = 0usize;
    let mut sum_norm = 0.0f32;
    for (diff, range, deadband) in pairs {
        if diff > deadband {
            changed += 1;
        }
        sum_norm += (diff / range).clamp(0.0, 1.0);
    }
    let total = pairs.len() + 1;
    let gray_diff = if ai.grayscale != human.grayscale {
        changed += 1;
        1.0
    } else {
        0.0
    };
    let mean_norm = (sum_norm + gray_diff) / total as f32;
    (changed, total, mean_norm)
}

pub fn delta_log_path_in_dir(dir: &Path, username: &str) -> PathBuf {
    dir.join(format!("delta_log_{}.jsonl", sanitize_username(username)))
}

pub fn record_delta_in_dir(
    dir: &Path,
    username: &str,
    ai_proposed: &Adjustments,
    human_final: &Adjustments,
    elapsed_ms: u64,
) -> Result<DeltaEntry, String> {
    fs::create_dir_all(dir).map_err(|e| format!("mkdir: {e}"))?;
    let (changed_sliders, total_sliders, mean_norm_delta) =
        compute_slider_delta(ai_proposed, human_final);
    let ts_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let entry = DeltaEntry {
        ts_unix,
        elapsed_ms,
        ai_proposed: ai_proposed.clone(),
        human_final: human_final.clone(),
        changed_sliders,
        total_sliders,
        mean_norm_delta,
    };
    let line = serde_json::to_string(&entry).map_err(|e| format!("json: {e}"))?;
    let path = delta_log_path_in_dir(dir, username);
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let mut f = opts
        .open(&path)
        .map_err(|e| format!("open delta log: {e}"))?;
    writeln!(f, "{line}").map_err(|e| format!("write delta log: {e}"))?;
    Ok(entry)
}

pub fn summarize_deltas_in_dir(dir: &Path, username: &str) -> DeltaSummary {
    let path = delta_log_path_in_dir(dir, username);
    let Ok(raw) = fs::read_to_string(path) else {
        return DeltaSummary {
            count: 0,
            unchanged_slider_rate: 0.0,
            mean_norm_delta: 0.0,
            mean_elapsed_sec: 0.0,
        };
    };
    let mut count = 0usize;
    let mut unchanged_total = 0usize;
    let mut sliders_total = 0usize;
    let mut norm_sum = 0.0f32;
    let mut elapsed_sum = 0u64;
    for line in raw.lines() {
        if let Ok(e) = serde_json::from_str::<DeltaEntry>(line) {
            count += 1;
            unchanged_total += e.total_sliders.saturating_sub(e.changed_sliders);
            sliders_total += e.total_sliders;
            norm_sum += e.mean_norm_delta;
            elapsed_sum += e.elapsed_ms;
        }
    }
    if count == 0 {
        return DeltaSummary {
            count: 0,
            unchanged_slider_rate: 0.0,
            mean_norm_delta: 0.0,
            mean_elapsed_sec: 0.0,
        };
    }
    DeltaSummary {
        count,
        unchanged_slider_rate: unchanged_total as f32 / sliders_total.max(1) as f32,
        mean_norm_delta: norm_sum / count as f32,
        mean_elapsed_sec: (elapsed_sum as f32 / count as f32) / 1000.0,
    }
}

pub fn record_delta(
    username: &str,
    ai_proposed: &Adjustments,
    human_final: &Adjustments,
    elapsed_ms: u64,
) -> Result<DeltaEntry, String> {
    record_delta_in_dir(
        &user_profile_dir(),
        username,
        ai_proposed,
        human_final,
        elapsed_ms,
    )
}

pub fn summarize_deltas(username: &str) -> DeltaSummary {
    summarize_deltas_in_dir(&user_profile_dir(), username)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_log_records_and_summarizes_privately() {
        let dir = tempfile::tempdir().unwrap();
        let ai = Adjustments::default();
        let mut h1 = ai.clone();
        h1.exposure = 0.30; // 1 slider changed
        let mut h2 = ai.clone();
        h2.exposure = 0.01; // within deadband -> unchanged
        record_delta_in_dir(dir.path(), "pro", &ai, &h1, 4000).unwrap();
        record_delta_in_dir(dir.path(), "pro", &ai, &h2, 2000).unwrap();
        let sum = summarize_deltas_in_dir(dir.path(), "pro");
        assert_eq!(sum.count, 2);
        assert!((sum.mean_elapsed_sec - 3.0).abs() < 1e-3);
        assert!(sum.unchanged_slider_rate > 0.9);
        let raw = fs::read_to_string(delta_log_path_in_dir(dir.path(), "pro")).unwrap();
        assert!(!raw.contains("/home/"));
    }
}
