use crate::export::ExportError;
use crate::model::{Adjustments, Document, ToneCurveSet};
use serde_json::json;
use std::fs;
use std::path::Path;

const MAX_XMP_BYTES: u64 = 1024 * 1024; // 1 MB hard cap against memory abuse

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn format_curve_seq(tag: &str, pts: &[[f32; 2]]) -> String {
    let mut out = format!("      <{tag}>\n        <rdf:Seq>\n");
    for p in pts {
        let x = (p[0].clamp(0.0, 1.0) * 255.0).round() as i32;
        let y = (p[1].clamp(0.0, 1.0) * 255.0).round() as i32;
        out.push_str(&format!("          <rdf:li>{x}, {y}</rdf:li>\n"));
    }
    out.push_str(&format!("        </rdf:Seq>\n      </{tag}>\n"));
    out
}

fn format_curve_exact(pts: &[[f32; 2]]) -> String {
    pts.iter()
        .map(|p| format!("{:.4},{:.4}", p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0)))
        .collect::<Vec<_>>()
        .join(";")
}

/// Build standards-compliant Adobe XMP / Camera Raw (`crs:*`) sidecar XML string.
///
/// Lightroom Classic, Adobe Camera Raw, and darktable read the `crs:*` tags.
/// FocalRAW-specific fields (`brightness`, `blur`, `wb_gains`, `luminosity` curve)
/// are also stored under the `focalraw:` namespace for lossless round-trip import.
pub fn build_xmp_string(adj: &Adjustments, source_path: Option<&Path>) -> String {
    let contrast = ((adj.contrast - 1.0) * 100.0).round().clamp(-100.0, 100.0) as i32;
    let saturation = ((adj.saturation - 1.0) * 100.0)
        .round()
        .clamp(-100.0, 100.0) as i32;
    let sharpness = ((adj.sharpness - 1.0).max(0.0) * 40.0)
        .round()
        .clamp(0.0, 150.0) as i32;
    let gray_str = if adj.grayscale { "True" } else { "False" };
    let src_name = source_path
        .and_then(|p| p.file_name())
        .map(|n| xml_escape(&n.to_string_lossy()))
        .unwrap_or_default();
    let wb_gains_attr = adj
        .wb_gains
        .map(|g| {
            format!(
                "      focalraw:WbGains=\"{:.5},{:.5},{:.5}\"\n",
                g[0], g[1], g[2]
            )
        })
        .unwrap_or_default();

    let mut xml = String::with_capacity(2048);
    xml.push_str("<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n");
    xml.push_str("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"FocalRAW\">\n");
    xml.push_str("  <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n");
    xml.push_str("    <rdf:Description rdf:about=\"\"\n");
    xml.push_str("      xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n");
    xml.push_str("      xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\"\n");
    xml.push_str("      xmlns:focalraw=\"https://github.com/mattari377h/focalraw/ns/1.0/\"\n");
    xml.push_str("      xmp:CreatorTool=\"FocalRAW\"\n");
    if !src_name.is_empty() {
        xml.push_str(&format!("      crs:RawFileName=\"{src_name}\"\n"));
    }
    xml.push_str("      crs:Version=\"16.0\"\n");
    xml.push_str("      crs:ProcessVersion=\"11.0\"\n");
    xml.push_str("      crs:HasSettings=\"True\"\n");
    xml.push_str(&format!(
        "      crs:Exposure2012=\"{:+.2}\"\n",
        adj.exposure.clamp(-5.0, 5.0)
    ));
    xml.push_str(&format!("      crs:Contrast2012=\"{contrast:+}\"\n"));
    xml.push_str(&format!(
        "      crs:Highlights2012=\"{:+}\"\n",
        adj.highlights.clamp(-100, 100)
    ));
    xml.push_str(&format!(
        "      crs:Shadows2012=\"{:+}\"\n",
        adj.shadows.clamp(-100, 100)
    ));
    xml.push_str(&format!("      crs:Saturation=\"{saturation:+}\"\n"));
    xml.push_str(&format!(
        "      crs:IncrementalTemperature=\"{:+}\"\n",
        adj.temperature.clamp(-100, 100)
    ));
    xml.push_str(&format!(
        "      crs:IncrementalTint=\"{:+}\"\n",
        adj.tint.clamp(-100, 100)
    ));
    xml.push_str(&format!("      crs:Sharpness=\"{sharpness}\"\n"));
    xml.push_str(&format!(
        "      crs:PostCropVignetteAmount=\"{:+}\"\n",
        adj.vignette.clamp(-100, 100)
    ));
    xml.push_str(&format!("      crs:ConvertToGrayscale=\"{gray_str}\"\n"));
    xml.push_str(&format!(
        "      focalraw:Exposure=\"{:.4}\"\n",
        adj.exposure.clamp(-3.0, 3.0)
    ));
    xml.push_str(&format!(
        "      focalraw:Brightness=\"{:.4}\"\n",
        adj.brightness.clamp(0.0, 2.0)
    ));
    xml.push_str(&format!(
        "      focalraw:Contrast=\"{:.4}\"\n",
        adj.contrast.clamp(0.0, 2.0)
    ));
    xml.push_str(&format!(
        "      focalraw:Saturation=\"{:.4}\"\n",
        adj.saturation.clamp(0.0, 2.0)
    ));
    xml.push_str(&format!(
        "      focalraw:Sharpness=\"{:.4}\"\n",
        adj.sharpness.clamp(0.0, 3.0)
    ));
    xml.push_str(&format!(
        "      focalraw:Blur=\"{:.4}\"\n",
        adj.blur.clamp(0.0, 15.0)
    ));
    xml.push_str(&wb_gains_attr);
    xml.push_str(&format!(
        "      focalraw:LuminosityCurve=\"{}\"\n",
        format_curve_exact(&adj.tone_curves.luminosity)
    ));
    xml.push_str("    >\n");
    xml.push_str(&format_curve_seq(
        "crs:ToneCurvePV2012",
        &adj.tone_curves.luminosity,
    ));
    xml.push_str(&format_curve_seq(
        "crs:ToneCurvePV2012Red",
        &adj.tone_curves.red,
    ));
    xml.push_str(&format_curve_seq(
        "crs:ToneCurvePV2012Green",
        &adj.tone_curves.green,
    ));
    xml.push_str(&format_curve_seq(
        "crs:ToneCurvePV2012Blue",
        &adj.tone_curves.blue,
    ));
    xml.push_str("    </rdf:Description>\n");
    xml.push_str("  </rdf:RDF>\n");
    xml.push_str("</x:xmpmeta>\n");
    xml.push_str("<?xpacket end=\"w\"?>\n");
    xml
}

pub fn export_xmp_sidecar(
    adj: &Adjustments,
    source_path: Option<&Path>,
    out_path: &Path,
) -> Result<u64, ExportError> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let xml = build_xmp_string(adj, source_path);
    let bytes = xml.as_bytes();
    fs::write(out_path, bytes)?;
    Ok(bytes.len() as u64)
}

fn find_attr<'a>(xml: &'a str, name: &str) -> Option<&'a str> {
    let needle = format!("{name}=\"");
    let mut offset = 0usize;
    while let Some(rel) = xml[offset..].find(&needle) {
        let pos = offset + rel;
        let boundary_ok = pos == 0
            || xml.as_bytes()[pos - 1].is_ascii_whitespace()
            || xml.as_bytes()[pos - 1] == b'<';
        if boundary_ok {
            let start = pos + needle.len();
            let rest = &xml[start..];
            let end = rest.find('"')?;
            return Some(&rest[..end]);
        }
        offset = pos + needle.len();
    }
    None
}

fn parse_curve_seq(xml: &str, tag: &str) -> Option<Vec<[f32; 2]>> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let s = xml.find(&open)? + open.len();
    let e = xml[s..].find(&close)? + s;
    let body = &xml[s..e];
    let mut pts = Vec::new();
    let mut cursor = body;
    while let Some(li_s) = cursor.find("<rdf:li>") {
        let after = &cursor[li_s + 8..];
        let Some(li_e) = after.find("</rdf:li>") else {
            break;
        };
        let item = after[..li_e].trim();
        if let Some((xs, ys)) = item.split_once(',') {
            if let (Ok(x), Ok(y)) = (xs.trim().parse::<f32>(), ys.trim().parse::<f32>()) {
                pts.push([(x / 255.0).clamp(0.0, 1.0), (y / 255.0).clamp(0.0, 1.0)]);
            }
        }
        cursor = &after[li_e + 9..];
    }
    if pts.len() >= 2 {
        Some(pts)
    } else {
        None
    }
}

fn parse_exact_curve(s: &str) -> Option<Vec<[f32; 2]>> {
    let mut pts = Vec::new();
    for part in s.split(';') {
        if let Some((xs, ys)) = part.trim().split_once(',') {
            if let (Ok(x), Ok(y)) = (xs.trim().parse::<f32>(), ys.trim().parse::<f32>()) {
                pts.push([x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)]);
            }
        }
    }
    if pts.len() >= 2 {
        Some(pts)
    } else {
        None
    }
}

/// Safely parse an Adobe/FocalRAW `.xmp` sidecar (no external XML entity expansion, 1 MB cap).
pub fn parse_xmp_string(xml: &str) -> Adjustments {
    let mut adj = Adjustments::default();
    if let Some(v) = find_attr(xml, "focalraw:Exposure").and_then(|s| s.parse::<f32>().ok()) {
        adj.exposure = v.clamp(-3.0, 3.0);
    } else if let Some(v) = find_attr(xml, "crs:Exposure2012").and_then(|s| s.parse::<f32>().ok()) {
        adj.exposure = v.clamp(-3.0, 3.0);
    }
    if let Some(v) = find_attr(xml, "focalraw:Brightness").and_then(|s| s.parse::<f32>().ok()) {
        adj.brightness = v.clamp(0.0, 2.0);
    }
    if let Some(v) = find_attr(xml, "focalraw:Contrast").and_then(|s| s.parse::<f32>().ok()) {
        adj.contrast = v.clamp(0.0, 2.0);
    } else if let Some(v) = find_attr(xml, "crs:Contrast2012").and_then(|s| s.parse::<f32>().ok()) {
        adj.contrast = (1.0 + v / 100.0).clamp(0.0, 2.0);
    }
    if let Some(v) = find_attr(xml, "focalraw:Saturation").and_then(|s| s.parse::<f32>().ok()) {
        adj.saturation = v.clamp(0.0, 2.0);
    } else if let Some(v) = find_attr(xml, "crs:Saturation").and_then(|s| s.parse::<f32>().ok()) {
        adj.saturation = (1.0 + v / 100.0).clamp(0.0, 2.0);
    }
    if let Some(v) = find_attr(xml, "crs:Highlights2012").and_then(|s| s.parse::<f32>().ok()) {
        adj.highlights = (v.round() as i32).clamp(-100, 100);
    }
    if let Some(v) = find_attr(xml, "crs:Shadows2012").and_then(|s| s.parse::<f32>().ok()) {
        adj.shadows = (v.round() as i32).clamp(-100, 100);
    }
    if let Some(v) =
        find_attr(xml, "crs:IncrementalTemperature").and_then(|s| s.parse::<f32>().ok())
    {
        adj.temperature = (v.round() as i32).clamp(-100, 100);
    }
    if let Some(v) = find_attr(xml, "crs:IncrementalTint").and_then(|s| s.parse::<f32>().ok()) {
        adj.tint = (v.round() as i32).clamp(-100, 100);
    }
    if let Some(v) = find_attr(xml, "focalraw:Sharpness").and_then(|s| s.parse::<f32>().ok()) {
        adj.sharpness = v.clamp(0.0, 3.0);
    } else if let Some(v) = find_attr(xml, "crs:Sharpness").and_then(|s| s.parse::<f32>().ok()) {
        adj.sharpness = (1.0 + v / 40.0).clamp(0.0, 3.0);
    }
    if let Some(v) = find_attr(xml, "focalraw:Blur").and_then(|s| s.parse::<f32>().ok()) {
        adj.blur = v.clamp(0.0, 15.0);
    }
    if let Some(v) =
        find_attr(xml, "crs:PostCropVignetteAmount").and_then(|s| s.parse::<f32>().ok())
    {
        adj.vignette = (v.round() as i32).clamp(-100, 100);
    }
    if let Some(v) = find_attr(xml, "crs:ConvertToGrayscale") {
        adj.grayscale = v.eq_ignore_ascii_case("true");
    }
    if let Some(wb) = find_attr(xml, "focalraw:WbGains") {
        let parts: Vec<f32> = wb
            .split(',')
            .filter_map(|p| p.trim().parse::<f32>().ok())
            .collect();
        if parts.len() == 3 {
            adj.wb_gains = Some([parts[0], parts[1], parts[2]]);
        }
    }
    let mut curves = ToneCurveSet::default();
    if let Some(pts) = find_attr(xml, "focalraw:LuminosityCurve").and_then(parse_exact_curve) {
        curves.luminosity = pts;
    } else if let Some(pts) = parse_curve_seq(xml, "crs:ToneCurvePV2012") {
        curves.luminosity = pts;
    }
    if let Some(pts) = parse_curve_seq(xml, "crs:ToneCurvePV2012Red") {
        curves.red = pts;
    }
    if let Some(pts) = parse_curve_seq(xml, "crs:ToneCurvePV2012Green") {
        curves.green = pts;
    }
    if let Some(pts) = parse_curve_seq(xml, "crs:ToneCurvePV2012Blue") {
        curves.blue = pts;
    }
    adj.tone_curves = curves;
    adj
}

pub fn import_xmp_sidecar(path: &Path) -> Result<Adjustments, ExportError> {
    let meta = fs::metadata(path)?;
    if meta.len() > MAX_XMP_BYTES {
        return Err(ExportError::Invalid(format!(
            "XMP file exceeds 1 MB limit ({} bytes)",
            meta.len()
        )));
    }
    let xml = fs::read_to_string(path)?;
    Ok(parse_xmp_string(&xml))
}

/// Export a lossless FocalRAW metadata sidecar JSON (adjustments, curves, layer summary).
pub fn export_sidecar_json(doc: &Document, out_path: &Path) -> Result<u64, ExportError> {
    let active = doc.active_layer_ref().ok_or(ExportError::Empty)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let payload = json!({
        "format": "focalraw-sidecar",
        "version": 1,
        "source_path": doc.source_path.clone(),
        "base_size": [doc.base_size.0, doc.base_size.1],
        "layer_count": doc.layers.len(),
        "active_layer_index": doc.active_layer,
        "active_layer_name": active.name,
        "adjustments": active.adjustments,
        "layers": doc.layers.iter().map(|l| json!({
            "name": l.name,
            "visible": l.visible,
            "opacity": l.opacity,
            "blend_mode": format!("{:?}", l.blend_mode),
            "has_mask": l.mask.is_some(),
            "adjustments": l.adjustments,
        })).collect::<Vec<_>>(),
    });
    let bytes = serde_json::to_vec_pretty(&payload)
        .map_err(|e| ExportError::Invalid(format!("json encode: {e}")))?;
    fs::write(out_path, &bytes)?;
    Ok(bytes.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xmp_round_trip_preserves_adjustments_and_crs_tags() {
        let mut adj = Adjustments {
            exposure: 0.75,
            brightness: 1.12,
            contrast: 1.25,
            saturation: 0.85,
            highlights: -35,
            shadows: 42,
            temperature: -18,
            tint: 9,
            sharpness: 1.5,
            blur: 0.8,
            vignette: -20,
            grayscale: true,
            wb_gains: Some([1.05, 1.0, 0.94]),
            ..Adjustments::default()
        };
        adj.tone_curves.luminosity = vec![[0.0, 0.0], [0.5, 0.62], [1.0, 1.0]];

        let xml = build_xmp_string(&adj, Some(Path::new("/tmp/test_a&b.NEF")));
        assert!(xml.contains("crs:Exposure2012=\"+0.75\""));
        assert!(xml.contains("crs:Contrast2012=\"+25\""));
        assert!(xml.contains("crs:Highlights2012=\"-35\""));
        assert!(xml.contains("crs:Shadows2012=\"+42\""));
        assert!(xml.contains("crs:ConvertToGrayscale=\"True\""));
        assert!(xml.contains("test_a&amp;b.NEF"));

        let parsed = parse_xmp_string(&xml);
        assert!((parsed.exposure - adj.exposure).abs() < 1e-3);
        assert!((parsed.brightness - adj.brightness).abs() < 1e-3);
        assert!((parsed.contrast - adj.contrast).abs() < 1e-3);
        assert!((parsed.saturation - adj.saturation).abs() < 1e-3);
        assert_eq!(parsed.highlights, adj.highlights);
        assert_eq!(parsed.shadows, adj.shadows);
        assert_eq!(parsed.temperature, adj.temperature);
        assert_eq!(parsed.tint, adj.tint);
        assert!((parsed.sharpness - adj.sharpness).abs() < 1e-3);
        assert!((parsed.blur - adj.blur).abs() < 1e-3);
        assert_eq!(parsed.vignette, adj.vignette);
        assert_eq!(parsed.grayscale, adj.grayscale);
        assert!(parsed.wb_gains.is_some());
        assert_eq!(parsed.tone_curves.luminosity.len(), 3);
        assert!((parsed.tone_curves.luminosity[1][1] - 0.62).abs() < 1e-3);
    }

    #[test]
    fn xmp_import_fallback_from_plain_lightroom_crs() {
        let lr_xml = r#"<rdf:Description crs:Exposure2012="-0.50" crs:Contrast2012="+30" crs:Highlights2012="-40" crs:Shadows2012="+25" crs:Saturation="-10" crs:ConvertToGrayscale="False" />"#;
        let adj = parse_xmp_string(lr_xml);
        assert!((adj.exposure + 0.5).abs() < 1e-3);
        assert!((adj.contrast - 1.3).abs() < 1e-3);
        assert_eq!(adj.highlights, -40);
        assert_eq!(adj.shadows, 25);
        assert!((adj.saturation - 0.9).abs() < 1e-3);
        assert!(!adj.grayscale);
    }
}
