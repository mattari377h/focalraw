use crate::model::Document;
use crate::pipeline::composite_document;
use crate::xmp::{export_sidecar_json, export_xmp_sidecar};
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, ImageBuffer, Rgba};
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ExportError {
    #[error("No image loaded to export")]
    Empty,
    #[error("Invalid export input: {0}")]
    Invalid(String),
    #[error("Image save error: {0}")]
    Image(#[from] image::ImageError),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

pub fn export_document(
    doc: &mut Document,
    out_path: &Path,
) -> Result<(u32, u32, u64), ExportError> {
    export_document_with_options(doc, out_path, 92, 8)
}

pub fn export_document_with_quality(
    doc: &mut Document,
    out_path: &Path,
    jpeg_quality: u8,
) -> Result<(u32, u32, u64), ExportError> {
    export_document_with_options(doc, out_path, jpeg_quality, 8)
}

/// Export composite image or metadata sidecar.
/// Supports: `.jpg`/`.jpeg` (quality 50–100), `.png` (8/16-bit), `.tif`/`.tiff` (8/16-bit),
/// `.webp`, `.xmp` (Adobe `crs:*` + lossless `focalraw:*`), and `.json` (lossless sidecar).
///
/// Note: 16-bit TIFF/PNG writes standards-compliant 16-bit containers scaled cleanly from
/// the current 8-bit internal layer buffer (`u8 * 257`).
pub fn export_document_with_options(
    doc: &mut Document,
    out_path: &Path,
    jpeg_quality: u8,
    bit_depth: u8,
) -> Result<(u32, u32, u64), ExportError> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let ext = out_path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "xmp" {
        let active = doc.active_layer_ref().ok_or(ExportError::Empty)?;
        let src = doc.source_path.as_deref().map(Path::new);
        let bytes = export_xmp_sidecar(&active.adjustments, src, out_path)?;
        return Ok((doc.base_size.0, doc.base_size.1, bytes));
    }
    if ext == "focalraw" {
        let bytes = crate::project::save_project(doc, out_path)?;
        return Ok((doc.base_size.0, doc.base_size.1, bytes));
    }
    if ext == "json" {
        let bytes = export_sidecar_json(doc, out_path)?;
        return Ok((doc.base_size.0, doc.base_size.1, bytes));
    }

    let comp = composite_document(doc, false, false).ok_or(ExportError::Empty)?;
    let (w, h) = comp.dimensions();
    if ext == "jpg" || ext == "jpeg" {
        let rgb = DynamicImage::ImageRgba8(comp).to_rgb8();
        let file = File::create(out_path)?;
        let mut writer = BufWriter::new(file);
        let q = jpeg_quality.clamp(50, 100);
        let mut enc = JpegEncoder::new_with_quality(&mut writer, q);
        enc.encode_image(&rgb)?;
    } else if bit_depth == 16 && (ext == "tif" || ext == "tiff" || ext == "png") {
        let mut buf16: Vec<u16> = Vec::with_capacity(comp.as_raw().len());
        for &b in comp.as_raw() {
            buf16.push(b as u16 * 257);
        }
        let img16: ImageBuffer<Rgba<u16>, Vec<u16>> =
            ImageBuffer::from_raw(w, h, buf16).ok_or(ExportError::Empty)?;
        img16.save(out_path)?;
    } else {
        comp.save(out_path)?;
    }
    let bytes = std::fs::metadata(out_path)?.len();
    Ok((w, h, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Layer;

    #[test]
    fn export_tiff16_png16_webp_xmp_and_json() {
        let img = image::RgbaImage::from_pixel(16, 12, Rgba([120, 180, 60, 255]));
        let mut doc = Document {
            base_size: (16, 12),
            layers: vec![Layer::new("bg", img)],
            active_layer: 0,
            ..Document::default()
        };

        let dir = tempfile::tempdir().unwrap();
        for (name, bd) in [
            ("out8.png", 8),
            ("out16.png", 16),
            ("out16.tif", 16),
            ("out.webp", 8),
            ("out.jpg", 8),
            ("out.xmp", 8),
            ("out.json", 8),
        ] {
            let p = dir.path().join(name);
            let (w, h, b) = export_document_with_options(&mut doc, &p, 90, bd).unwrap();
            assert_eq!((w, h), (16, 12));
            assert!(b > 0, "empty file for {name}");
        }
        let t16 = image::open(dir.path().join("out16.tif")).unwrap();
        assert_eq!(t16.color(), image::ColorType::Rgba16);
        let p16 = image::open(dir.path().join("out16.png")).unwrap();
        assert_eq!(p16.color(), image::ColorType::Rgba16);
    }
}
