use image::imageops::FilterType;
use image::RgbaImage;
use miru_core::model::Adjustments;
use miru_core::pipeline::{apply_adjustments, compute_auto_levels};
use miru_core::style_ai::{
    classify_scene, extract_image_features, extract_lum_percentiles,
    predict_user_style_in_dir_lang, profile_path_for, profile_summary_in_dir,
    record_user_style_pair_in_dir, PCT_DIM,
};
use std::collections::BTreeMap;
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

fn target_style_for_scene(scene: &str) -> Adjustments {
    let mut adj = match scene {
        "landscape_sky" => Adjustments {
            exposure: -0.15,
            contrast: 1.20,
            saturation: 1.15,
            shadows: 10,
            highlights: -35,
            temperature: -14,
            ..Adjustments::default()
        },
        "foliage_nature" => Adjustments {
            exposure: 0.05,
            contrast: 1.12,
            saturation: 1.18,
            shadows: 18,
            highlights: -20,
            temperature: -4,
            tint: 8,
            ..Adjustments::default()
        },
        "portrait_warm" => Adjustments {
            exposure: 0.25,
            contrast: 1.04,
            saturation: 1.06,
            shadows: 26,
            highlights: -18,
            temperature: 14,
            tint: 4,
            ..Adjustments::default()
        },
        "night_lowkey" => Adjustments {
            exposure: 0.80,
            contrast: 1.05,
            saturation: 1.08,
            shadows: 45,
            highlights: -15,
            temperature: 18,
            ..Adjustments::default()
        },
        "high_key" => Adjustments {
            exposure: -0.35,
            contrast: 1.10,
            saturation: 1.04,
            shadows: -12,
            highlights: -38,
            temperature: -6,
            ..Adjustments::default()
        },
        _ => Adjustments {
            exposure: 0.15,
            contrast: 1.10,
            saturation: 1.08,
            shadows: 15,
            highlights: -15,
            temperature: 6,
            ..Adjustments::default()
        },
    };
    adj.tone_curves.rgb = match scene {
        "landscape_sky" | "high_key" => {
            vec![[0.0, 0.0], [64.0, 50.0], [192.0, 206.0], [255.0, 255.0]]
        }
        "night_lowkey" | "portrait_warm" => {
            vec![[0.0, 0.0], [48.0, 72.0], [144.0, 160.0], [255.0, 255.0]]
        }
        _ => vec![[0.0, 0.0], [64.0, 68.0], [192.0, 198.0], [255.0, 255.0]],
    };
    adj
}

fn pct_mae(a: &[f32; PCT_DIM], b: &[f32; PCT_DIM]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>()
        / PCT_DIM as f32
}

fn load_preview(path: &Path) -> RgbaImage {
    let img = image::open(path).expect("open real photo").to_rgba8();
    image::imageops::resize(&img, 160, 120, FilterType::Triangle)
}

#[test]
fn real_ecssd_sequential_growth_and_safety() {
    let Some(ecssd_dir) = std::env::var_os("MIRU_ECSSD_DIR").map(PathBuf::from) else {
        eprintln!("SKIP: set MIRU_ECSSD_DIR to run real-photo sequential growth benchmark");
        return;
    };
    if !ecssd_dir.is_dir() {
        eprintln!(
            "SKIP: ECSSD images dir not found at {}",
            ecssd_dir.display()
        );
        return;
    }

    let mut files: Vec<PathBuf> = fs::read_dir(&ecssd_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("jpg"))
                .unwrap_or(false)
        })
        .collect();
    files.sort();
    // Pick a deterministic spread across ECSSD to maximize scene diversity
    let mut selected: Vec<(PathBuf, RgbaImage, String)> = Vec::new();
    let mut by_scene: BTreeMap<String, usize> = BTreeMap::new();
    for p in files.iter().step_by(5) {
        let img = load_preview(p);
        let sc = classify_scene(&extract_image_features(&img)).to_string();
        let cnt = by_scene.entry(sc.clone()).or_insert(0);
        if *cnt < 6 {
            *cnt += 1;
            selected.push((p.clone(), img, sc));
        }
        if selected.len() >= 28 {
            break;
        }
    }
    assert!(
        selected.len() >= 18,
        "need >=18 real photos, got {}",
        selected.len()
    );

    // Split into balanced train / held-out test per scene where possible
    let mut train = Vec::new();
    let mut test = Vec::new();
    let mut seen_test: BTreeMap<String, usize> = BTreeMap::new();
    for item in selected {
        let sc = item.2.clone();
        let t_cnt = seen_test.entry(sc).or_insert(0);
        if *t_cnt < 2 && test.len() < 10 {
            *t_cnt += 1;
            test.push(item);
        } else {
            train.push(item);
        }
    }
    assert!(train.len() >= 10 && test.len() >= 6);

    let dir = tempfile::tempdir().unwrap();
    let user = "real_user";

    // Stage 0: cold start (n=0) -> auto_levels
    let (n0, _, mode0) = profile_summary_in_dir(dir.path(), user);
    assert_eq!((n0, mode0), (0, "auto_levels"));
    let (_, msg0) = predict_user_style_in_dir_lang(dir.path(), user, &test[0].1, true);
    assert!(msg0.contains("auto-levels"), "msg0={msg0}");

    // Stage 1: train 3 real photos -> mean mode
    let mut sum_temp = 0.0f64;
    let mut sum_ev = 0.0f64;
    let mut sum_con = 0.0f64;
    let mut sum_sat = 0.0f64;
    let mut sum_sh = 0.0f64;
    let mut sum_hi = 0.0f64;
    for (idx, (_, img, sc)) in train.iter().enumerate() {
        let adj = target_style_for_scene(sc);
        let (total, feat_n, msg) =
            record_user_style_pair_in_dir(dir.path(), user, img, None, &adj, true).unwrap();
        assert_eq!(total, idx + 1);
        assert_eq!(feat_n, idx + 1);
        sum_temp += adj.temperature as f64;
        sum_ev += adj.exposure as f64;
        sum_con += adj.contrast as f64;
        sum_sat += adj.saturation as f64;
        sum_sh += adj.shadows as f64;
        sum_hi += adj.highlights as f64;
        if idx == 2 {
            let (n3, _, mode3) = profile_summary_in_dir(dir.path(), user);
            assert_eq!((n3, mode3), (3, "mean"));
            let (_, m3) = predict_user_style_in_dir_lang(dir.path(), user, &test[0].1, true);
            assert!(m3.contains("Style mean"), "m3={m3}");
            assert!(msg.contains("to enable FT"), "msg={msg}");
        }
    }

    // Stage 2: grown profile (n >= 10) -> tone_ft_v3 active, atomic backup & 0600 perms intact
    let (nf, v3f, modef) = profile_summary_in_dir(dir.path(), user);
    assert_eq!(modef, "tone_ft_v3");
    assert_eq!(nf, train.len());
    assert_eq!(v3f, train.len());
    let profile_path = profile_path_for(dir.path(), user);
    let bak_path = profile_path.with_extension("json.bak");
    assert!(profile_path.is_file());
    assert!(bak_path.is_file());
    #[cfg(unix)]
    {
        assert_eq!(
            fs::metadata(&profile_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            fs::metadata(&bak_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    // Evaluate held-out real photos: auto_levels vs global mean vs v3 FT+Tone
    let tn = train.len() as f64;
    let global_mean = Adjustments {
        exposure: (sum_ev / tn) as f32,
        contrast: (sum_con / tn) as f32,
        saturation: (sum_sat / tn) as f32,
        shadows: (sum_sh / tn).round() as i32,
        highlights: (sum_hi / tn).round() as i32,
        temperature: (sum_temp / tn).round() as i32,
        ..Adjustments::default()
    };

    let (mut auto_p, mut mean_p, mut v3_p) = (0.0f32, 0.0f32, 0.0f32);
    let (mut mean_t, mut v3_t) = (0.0f32, 0.0f32);
    let (mut mean_sh, mut v3_sh) = (0.0f32, 0.0f32);
    for (p, img, sc) in &test {
        let gt_adj = target_style_for_scene(sc);
        let gt_pcts = extract_lum_percentiles(&apply_adjustments(img, &gt_adj));

        let (br, co, sh, hi) = compute_auto_levels(img);
        let auto_adj = Adjustments {
            brightness: br,
            contrast: co,
            shadows: sh,
            highlights: hi,
            ..Adjustments::default()
        };
        let auto_pcts = extract_lum_percentiles(&apply_adjustments(img, &auto_adj));
        let mean_pcts = extract_lum_percentiles(&apply_adjustments(img, &global_mean));

        let (pred_v3, msg_v3) = predict_user_style_in_dir_lang(dir.path(), user, img, true);
        assert!(msg_v3.contains("Personal Style FT"), "msg={msg_v3}");
        let v3_pcts = extract_lum_percentiles(&apply_adjustments(img, &pred_v3));

        let ap = pct_mae(&auto_pcts, &gt_pcts);
        let mp = pct_mae(&mean_pcts, &gt_pcts);
        let vp = pct_mae(&v3_pcts, &gt_pcts);
        auto_p += ap;
        mean_p += mp;
        v3_p += vp;
        mean_t += (global_mean.temperature - gt_adj.temperature).abs() as f32;
        v3_t += (pred_v3.temperature - gt_adj.temperature).abs() as f32;
        mean_sh += (global_mean.shadows - gt_adj.shadows).abs() as f32;
        v3_sh += (pred_v3.shadows - gt_adj.shadows).abs() as f32;
        println!(
            "  held-out {} [{sc:14}] pct_MAE auto={ap:.4} mean={mp:.4} v3={vp:.4} | temp gt={:+3} mean={:+3} v3={:+3}",
            p.file_name().unwrap().to_string_lossy(),
            gt_adj.temperature,
            global_mean.temperature,
            pred_v3.temperature
        );
    }
    let m = test.len() as f32;
    auto_p /= m;
    mean_p /= m;
    v3_p /= m;
    mean_t /= m;
    v3_t /= m;
    mean_sh /= m;
    v3_sh /= m;
    println!(
        "REAL_ECSSD_GROWTH(train={},test={},scenes={:?}) pct_MAE: auto={auto_p:.4} mean={mean_p:.4} v3={v3_p:.4} | temp_MAE: mean={mean_t:.2} v3={v3_t:.2} | shadows_MAE: mean={mean_sh:.2} v3={v3_sh:.2}",
        train.len(),
        test.len(),
        by_scene
    );

    assert!(
        v3_p < auto_p && v3_p < mean_p,
        "expected v3 pct_MAE ({v3_p}) < auto ({auto_p}) and mean ({mean_p})"
    );
    assert!(
        v3_t < mean_t,
        "expected v3 temp_MAE ({v3_t}) < mean ({mean_t})"
    );

    // Stage 3: simulate corruption after growth -> refuse overwrite & keep previous valid .json.bak intact
    let prev_bak_bytes = fs::read(&bak_path).unwrap();
    fs::write(&profile_path, "{truncated").unwrap();
    let res = record_user_style_pair_in_dir(
        dir.path(),
        user,
        &test[0].1,
        None,
        &Adjustments::default(),
        true,
    );
    assert!(res.is_err());
    assert_eq!(fs::read_to_string(&profile_path).unwrap(), "{truncated");
    assert_eq!(fs::read(&bak_path).unwrap(), prev_bak_bytes);
    assert!(profile_path.with_extension("json.corrupt.bak").is_file());
}
