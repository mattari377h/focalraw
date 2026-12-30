use serde::Serialize;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

/// Verified license & commercial-use metadata for optional ONNX models.
/// Audited against upstream model repositories on 2026-12-30.
#[derive(Debug, Clone, Serialize)]
pub struct ModelSpec {
    pub id: &'static str,
    pub filename: &'static str,
    pub role: &'static str,
    pub approx_mb: u32,
    pub license: &'static str,
    /// `true` only when both code and weights are documented permissive for commercial use.
    pub commercial_ok: bool,
    /// Auto-download allowed only when `commercial_ok` AND a pinned SHA-256 is verified.
    pub auto_download_allowed: bool,
    pub sha256_pin: Option<&'static str>,
    pub notes: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelStatus {
    pub id: &'static str,
    pub filename: &'static str,
    pub role: &'static str,
    pub approx_mb: u32,
    pub license: &'static str,
    pub commercial_ok: bool,
    pub installed: bool,
    pub path: Option<String>,
    pub bytes: u64,
    pub notes: &'static str,
}

pub const MODEL_SPECS: &[ModelSpec] = &[
    ModelSpec {
        id: "birefnet_lite",
        filename: "birefnet_lite.onnx",
        role: "Cutout HQ (BiRefNet-lite)",
        approx_mb: 213,
        license: "MIT",
        commercial_ok: true,
        auto_download_allowed: false,
        sha256_pin: None,
        notes: "Permissive MIT code & weights (verify third-party ONNX export notice).",
    },
    ModelSpec {
        id: "isnet_general",
        filename: "isnet-general-use.onnx",
        role: "Cutout Fast HQ (ISNet 1024)",
        approx_mb: 170,
        license: "Apache-2.0 (open weights)",
        commercial_ok: true,
        auto_download_allowed: false,
        sha256_pin: None,
        notes: "Strong on DIS5K fine edges; pretrained on DIS5K-TR.",
    },
    ModelSpec {
        id: "mobile_sam_encoder",
        filename: "mobile_sam_encoder.onnx",
        role: "Click Select Encoder (MobileSAM)",
        approx_mb: 26,
        license: "Apache-2.0",
        commercial_ok: true,
        auto_download_allowed: false,
        sha256_pin: None,
        notes: "Code & weights Apache-2.0 (commercial safe).",
    },
    ModelSpec {
        id: "mobile_sam_decoder",
        filename: "mobile_sam_decoder.onnx",
        role: "Click Select Decoder (MobileSAM)",
        approx_mb: 15,
        license: "Apache-2.0",
        commercial_ok: true,
        auto_download_allowed: false,
        sha256_pin: None,
        notes: "Code & weights Apache-2.0 (commercial safe).",
    },
    ModelSpec {
        id: "clipseg_q",
        filename: "clipseg_q.onnx",
        role: "Text Select (CLIPSeg)",
        approx_mb: 132,
        license: "MIT",
        commercial_ok: true,
        auto_download_allowed: false,
        sha256_pin: None,
        notes: "Requires clipseg_tokenizer.json alongside the ONNX file.",
    },
    ModelSpec {
        id: "clipseg_tok",
        filename: "clipseg_tokenizer.json",
        role: "Text Select Tokenizer (CLIPSeg)",
        approx_mb: 2,
        license: "MIT",
        commercial_ok: true,
        auto_download_allowed: false,
        sha256_pin: None,
        notes: "BPE tokenizer config for clipseg_q.onnx.",
    },
    ModelSpec {
        id: "focalraw_v4",
        filename: "focalraw_decoder_v4.onnx",
        role: "Cutout Fast (FocalRAW v4)",
        approx_mb: 1,
        license: "MIT (project model)",
        commercial_ok: true,
        auto_download_allowed: false,
        sha256_pin: None,
        notes: "Project decoder trained on ECSSD/Oxford-Pet splits.",
    },
    ModelSpec {
        id: "segformer_b2",
        filename: "segformer_b2_ade_q.onnx",
        role: "Class Select (SegFormer-B2)",
        approx_mb: 27,
        license: "NVIDIA Source Code License (Non-Commercial)",
        commercial_ok: false,
        auto_download_allowed: false,
        sha256_pin: None,
        notes: "USER-SUPPLIED ONLY. Official NVIDIA pretrained weights prohibit commercial use.",
    },
    ModelSpec {
        id: "lama_fp32",
        filename: "lama_fp32.onnx",
        role: "Object Removal (LaMa)",
        approx_mb: 198,
        license: "Ambiguous / Verify Upstream",
        commercial_ok: false,
        auto_download_allowed: false,
        sha256_pin: None,
        notes: "USER-SUPPLIED ONLY. big-lama checkpoint commercial status is ambiguous.",
    },
];

pub fn default_models_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("FOCALRAW_MODELS_DIR") {
        let p = PathBuf::from(custom);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    crate::style_ai::user_data_dir().join("models")
}

pub fn list_model_status(search_dirs: &[PathBuf]) -> Vec<ModelStatus> {
    MODEL_SPECS
        .iter()
        .map(|spec| {
            let found = search_dirs
                .iter()
                .map(|d| d.join(spec.filename))
                .find(|p| p.is_file());
            let bytes = found
                .as_ref()
                .and_then(|p| fs::metadata(p).ok())
                .map(|m| m.len())
                .unwrap_or(0);
            ModelStatus {
                id: spec.id,
                filename: spec.filename,
                role: spec.role,
                approx_mb: spec.approx_mb,
                license: spec.license,
                commercial_ok: spec.commercial_ok,
                installed: found.is_some(),
                path: found.map(|p| p.to_string_lossy().into_owned()),
                bytes,
                notes: spec.notes,
            }
        })
        .collect()
}

/// Pure-Rust FIPS 180-4 SHA-256 implementation (zero extra crate dependency).
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Default for Sha256 {
    fn default() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }
}

impl Sha256 {
    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            self.compress(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize_hex(mut self) -> String {
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let blk = self.buf;
            self.compress(&blk);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&self.total_bits.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);
        self.state.iter().map(|w| format!("{w:08x}")).collect()
    }
}

pub fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::default();
    hasher.update(bytes);
    hasher.finalize_hex()
}

pub fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut hasher = Sha256::default();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

/// Safely install a user-supplied model file into `dest_dir` with optional SHA-256 verification
/// and atomic rename (never overwrites with a truncated or mismatched file).
pub fn install_local_model_verified(
    src_path: &Path,
    dest_dir: &Path,
    spec_id: &str,
    expected_sha256: Option<&str>,
) -> Result<(PathBuf, String), String> {
    let spec = MODEL_SPECS
        .iter()
        .find(|s| s.id == spec_id)
        .ok_or_else(|| format!("unknown model id: {spec_id}"))?;
    if !src_path.is_file() {
        return Err(format!("source file not found: {}", src_path.display()));
    }
    let got_sha = sha256_file_hex(src_path)?;
    if let Some(exp) = expected_sha256.or(spec.sha256_pin) {
        if !got_sha.eq_ignore_ascii_case(exp.trim()) {
            return Err(format!("SHA-256 mismatch: expected {exp}, got {got_sha}"));
        }
    }
    fs::create_dir_all(dest_dir).map_err(|e| format!("mkdir {}: {e}", dest_dir.display()))?;
    let dest = dest_dir.join(spec.filename);
    let tmp = dest_dir.join(format!("{}.tmp", spec.filename));
    fs::copy(src_path, &tmp).map_err(|e| format!("copy tmp: {e}"))?;
    fs::rename(&tmp, &dest).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename dest: {e}")
    })?;
    Ok((dest, got_sha))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        let mut h1 = Sha256::default();
        h1.update(b"");
        assert_eq!(
            h1.finalize_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let mut h2 = Sha256::default();
        h2.update(b"abc");
        assert_eq!(
            h2.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut h3 = Sha256::default();
        h3.update(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            h3.finalize_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn non_commercial_models_are_flagged_and_never_auto_downloaded() {
        let seg = MODEL_SPECS.iter().find(|s| s.id == "segformer_b2").unwrap();
        assert!(!seg.commercial_ok);
        assert!(!seg.auto_download_allowed);
        let lama = MODEL_SPECS.iter().find(|s| s.id == "lama_fp32").unwrap();
        assert!(!lama.commercial_ok);
        assert!(!lama.auto_download_allowed);
    }
}
