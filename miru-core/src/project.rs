//! Portable, lossless FocalRAW project file format (`.focalraw`).
//!
//! Stores document metadata, full layer stack, blend modes, opacity, adjustments
//! (including 5-channel tone curves & WB gains), and lossless PNG-encoded pixel/mask
//! buffers in a single self-contained JSON file (base64-encoded PNGs, zero extra crates).

use crate::export::ExportError;
use crate::model::{Adjustments, BlendMode, Document, Layer};
use image::codecs::png::PngEncoder;
use image::{ExtendedColorType, GrayImage, ImageEncoder, RgbaImage};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

const PROJECT_FORMAT: &str = "focalraw-project";
const PROJECT_VERSION: u32 = 1;
const MAX_PROJECT_BYTES: u64 = 128 * 1024 * 1024; // 128 MB safety cap
const MAX_DIM: u32 = 16_384;
const MAX_LAYERS: usize = 64;

#[derive(Debug, Serialize, Deserialize)]
struct ProjectLayer {
    name: String,
    visible: bool,
    opacity: f32,
    blend_mode: BlendMode,
    adjustments: Adjustments,
    image_png_b64: String,
    mask_png_b64: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ProjectFile {
    format: String,
    version: u32,
    source_path: Option<String>,
    base_size: [u32; 2],
    active_layer: usize,
    layers: Vec<ProjectLayer>,
}

const B64_TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i < input.len() {
        let b0 = input[i];
        let b1 = if i + 1 < input.len() { input[i + 1] } else { 0 };
        let b2 = if i + 2 < input.len() { input[i + 2] } else { 0 };
        out.push(B64_TBL[(b0 >> 2) as usize] as char);
        out.push(B64_TBL[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if i + 1 < input.len() {
            out.push(B64_TBL[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if i + 2 < input.len() {
            out.push(B64_TBL[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        i += 3;
    }
    out
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn b64_decode(s: &str) -> Result<Vec<u8>, ExportError> {
    let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if bytes.len() % 4 != 0 {
        return Err(ExportError::Invalid("invalid base64 length".into()));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let (chunks, _) = bytes.as_chunks::<4>();
    let num_chunks = chunks.len();
    for (ci, chunk) in chunks.iter().enumerate() {
        let is_last = ci + 1 == num_chunks;
        let a =
            b64_val(chunk[0]).ok_or_else(|| ExportError::Invalid("invalid base64 char".into()))?;
        let b =
            b64_val(chunk[1]).ok_or_else(|| ExportError::Invalid("invalid base64 char".into()))?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                return Err(ExportError::Invalid("invalid base64 padding".into()));
            }
        } else {
            let c = b64_val(chunk[2])
                .ok_or_else(|| ExportError::Invalid("invalid base64 char".into()))?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] == b'=' {
                if !is_last {
                    return Err(ExportError::Invalid("invalid base64 padding".into()));
                }
            } else {
                let d = b64_val(chunk[3])
                    .ok_or_else(|| ExportError::Invalid("invalid base64 char".into()))?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

fn encode_rgba_png(img: &RgbaImage) -> Result<Vec<u8>, ExportError> {
    let mut buf = Vec::new();
    let enc = PngEncoder::new(&mut buf);
    enc.write_image(
        img.as_raw(),
        img.width(),
        img.height(),
        ExtendedColorType::Rgba8,
    )?;
    Ok(buf)
}

fn encode_gray_png(img: &GrayImage) -> Result<Vec<u8>, ExportError> {
    let mut buf = Vec::new();
    let enc = PngEncoder::new(&mut buf);
    enc.write_image(
        img.as_raw(),
        img.width(),
        img.height(),
        ExtendedColorType::L8,
    )?;
    Ok(buf)
}

/// Save the full document (all layers, masks, adjustments, tone curves) atomically to `.focalraw`.
pub fn save_project(doc: &Document, out_path: &Path) -> Result<u64, ExportError> {
    if doc.layers.is_empty() {
        return Err(ExportError::Empty);
    }
    if doc.layers.len() > MAX_LAYERS {
        return Err(ExportError::Invalid(format!(
            "layer count {} exceeds limit {MAX_LAYERS}",
            doc.layers.len()
        )));
    }
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut layers = Vec::with_capacity(doc.layers.len());
    for l in &doc.layers {
        let img_png = encode_rgba_png(&l.image)?;
        let mask_png_b64 = match &l.mask {
            Some(m) => Some(b64_encode(&encode_gray_png(m)?)),
            None => None,
        };
        layers.push(ProjectLayer {
            name: l.name.clone(),
            visible: l.visible,
            opacity: l.opacity.clamp(0.0, 1.0),
            blend_mode: l.blend_mode,
            adjustments: l.adjustments.clone(),
            image_png_b64: b64_encode(&img_png),
            mask_png_b64,
        });
    }
    let proj = ProjectFile {
        format: PROJECT_FORMAT.to_string(),
        version: PROJECT_VERSION,
        source_path: doc.source_path.clone(),
        base_size: [doc.base_size.0, doc.base_size.1],
        active_layer: doc.active_layer.min(layers.len().saturating_sub(1)),
        layers,
    };
    let bytes = serde_json::to_vec(&proj)
        .map_err(|e| ExportError::Invalid(format!("project json encode: {e}")))?;
    let tmp = out_path.with_extension("focalraw.tmp");
    fs::write(&tmp, &bytes)?;
    fs::rename(&tmp, out_path).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })?;
    Ok(bytes.len() as u64)
}

/// Load a self-contained `.focalraw` project file with strict size/version/dimension checks.
pub fn load_project(path: &Path) -> Result<Document, ExportError> {
    let meta = fs::metadata(path)?;
    if meta.len() > MAX_PROJECT_BYTES {
        return Err(ExportError::Invalid(format!(
            "project file exceeds 128 MB cap ({} bytes)",
            meta.len()
        )));
    }
    let raw = fs::read(path)?;
    let proj: ProjectFile = serde_json::from_slice(&raw)
        .map_err(|e| ExportError::Invalid(format!("invalid project json: {e}")))?;
    if proj.format != PROJECT_FORMAT {
        return Err(ExportError::Invalid(format!(
            "unexpected project format: {}",
            proj.format
        )));
    }
    if proj.version != PROJECT_VERSION {
        return Err(ExportError::Invalid(format!(
            "unsupported project version: {}",
            proj.version
        )));
    }
    if proj.layers.is_empty() || proj.layers.len() > MAX_LAYERS {
        return Err(ExportError::Invalid(format!(
            "invalid layer count: {}",
            proj.layers.len()
        )));
    }
    let mut layers = Vec::with_capacity(proj.layers.len());
    for pl in proj.layers {
        let img_bytes = b64_decode(&pl.image_png_b64)?;
        let img = image::load_from_memory(&img_bytes)?.to_rgba8();
        if img.width() == 0 || img.height() == 0 || img.width() > MAX_DIM || img.height() > MAX_DIM
        {
            return Err(ExportError::Invalid(format!(
                "layer image dimensions out of bounds: {}x{}",
                img.width(),
                img.height()
            )));
        }
        let mut layer = Layer::new(pl.name, img);
        layer.visible = pl.visible;
        layer.opacity = pl.opacity.clamp(0.0, 1.0);
        layer.blend_mode = pl.blend_mode;
        layer.adjustments = pl.adjustments;
        if let Some(mb64) = pl.mask_png_b64 {
            let mbytes = b64_decode(&mb64)?;
            let mask = image::load_from_memory(&mbytes)?.to_luma8();
            if mask.dimensions() != layer.image.dimensions() {
                return Err(ExportError::Invalid(
                    "mask dimensions mismatch layer".into(),
                ));
            }
            layer.set_mask(Some(mask));
        } else {
            layer.bump_dirty();
        }
        layers.push(layer);
    }
    let base_size = if proj.base_size[0] > 0 && proj.base_size[1] > 0 {
        (proj.base_size[0], proj.base_size[1])
    } else {
        layers[0].image.dimensions()
    };
    let active_layer = proj.active_layer.min(layers.len() - 1);
    Ok(Document {
        source_path: proj.source_path,
        base_size,
        layers,
        active_layer,
        ..Document::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgba};

    #[test]
    fn project_save_and_load_is_bit_exact() {
        let mut doc = Document {
            source_path: Some("/photos/sample.NEF".into()),
            base_size: (24, 18),
            ..Document::default()
        };

        let mut l0 = Layer::new(
            "Background",
            RgbaImage::from_pixel(24, 18, Rgba([10, 20, 30, 255])),
        );
        l0.adjustments.exposure = 0.65;
        l0.adjustments.grayscale = true;
        l0.adjustments.tone_curves.luminosity = vec![[0.0, 0.0], [0.5, 0.7], [1.0, 1.0]];
        l0.set_mask(Some(GrayImage::from_pixel(24, 18, Luma([180]))));
        doc.layers.push(l0);

        let mut l1 = Layer::new(
            "Overlay",
            RgbaImage::from_pixel(24, 18, Rgba([200, 100, 50, 128])),
        );
        l1.blend_mode = BlendMode::Overlay;
        l1.opacity = 0.55;
        l1.visible = false;
        doc.layers.push(l1);
        doc.active_layer = 1;

        let dir = tempfile::tempdir().unwrap();
        let pp = dir.path().join("edit.focalraw");
        let bytes = save_project(&doc, &pp).unwrap();
        assert!(bytes > 0);

        let loaded = load_project(&pp).unwrap();
        assert_eq!(loaded.source_path.as_deref(), Some("/photos/sample.NEF"));
        assert_eq!(loaded.base_size, (24, 18));
        assert_eq!(loaded.layers.len(), 2);
        assert_eq!(loaded.active_layer, 1);
        assert_eq!(
            loaded.layers[0].image.get_pixel(5, 5),
            &Rgba([10, 20, 30, 255])
        );
        assert_eq!(
            loaded.layers[0].mask.as_ref().unwrap().get_pixel(5, 5),
            &Luma([180])
        );
        assert!((loaded.layers[0].adjustments.exposure - 0.65).abs() < 1e-4);
        assert!(loaded.layers[0].adjustments.grayscale);
        assert_eq!(loaded.layers[1].blend_mode, BlendMode::Overlay);
        assert!((loaded.layers[1].opacity - 0.55).abs() < 1e-4);
        assert!(!loaded.layers[1].visible);
    }
}
