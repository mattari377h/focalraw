use crate::style_ai::user_data_dir;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

pub const CATALOG_VERSION: u32 = 1;
pub const MAX_FOLDER_NAME_CHARS: usize = 64;
const HEADER_READ_LIMIT: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SortOrder {
    NameAsc,
    #[default]
    ChronoAsc,
    ChronoDesc,
}

impl SortOrder {
    pub const ALL: [Self; 3] = [Self::NameAsc, Self::ChronoAsc, Self::ChronoDesc];

    pub fn as_api_str(self) -> &'static str {
        match self {
            Self::NameAsc => "name_asc",
            Self::ChronoAsc => "chrono_asc",
            Self::ChronoDesc => "chrono_desc",
        }
    }

    pub fn label(self, en: bool) -> &'static str {
        match (self, en) {
            (Self::NameAsc, false) => "名前",
            (Self::NameAsc, true) => "Name",
            (Self::ChronoAsc, false) => "古→新",
            (Self::ChronoAsc, true) => "Old→New",
            (Self::ChronoDesc, false) => "新→古",
            (Self::ChronoDesc, true) => "New→Old",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CullStatus {
    #[default]
    Unrated,
    Pick,
    Reject,
}

impl CullStatus {
    pub fn as_api_str(self) -> &'static str {
        match self {
            Self::Unrated => "unrated",
            Self::Pick => "pick",
            Self::Reject => "reject",
        }
    }

    pub fn label(self, en: bool) -> &'static str {
        match (self, en) {
            (Self::Unrated, false) => "非選択",
            (Self::Unrated, true) => "Unselected",
            (Self::Pick, false) => "選択",
            (Self::Pick, true) => "Selected",
            (Self::Reject, false) => "非採用",
            (Self::Reject, true) => "Rejected",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualFolder {
    pub id: String,
    pub name: String,
    /// Non-destructive path references to original image files (synced with `Pick` entries).
    pub paths: Vec<PathBuf>,
    /// Per-folder 3-state selection map (`Pick`=選択, `Unrated`=非選択, `Reject`=非採用).
    #[serde(default)]
    pub statuses: BTreeMap<String, CullStatus>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CullCounts {
    pub total: usize,
    pub unrated: usize,
    pub pick: usize,
    pub reject: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CullFilter {
    #[default]
    All,
    Unrated,
    Pick,
    Reject,
    Folder(String),
}

impl CullFilter {
    pub fn as_api_str(&self) -> String {
        match self {
            Self::All => "all".into(),
            Self::Unrated => "unrated".into(),
            Self::Pick => "pick".into(),
            Self::Reject => "reject".into(),
            Self::Folder(id) => format!("folder:{id}"),
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_version() -> u32 {
    CATALOG_VERSION
}

fn default_seq() -> u64 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CullCatalog {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub statuses: BTreeMap<String, CullStatus>,
    #[serde(default)]
    pub folders: Vec<VirtualFolder>,
    #[serde(default = "default_seq")]
    pub next_folder_seq: u64,
    #[serde(default = "default_true")]
    pub auto_advance: bool,
    #[serde(default)]
    pub sort_order: SortOrder,
    /// Set when the existing catalog file was empty/corrupt on load; prevents silent overwrite.
    #[serde(skip)]
    pub load_failed_corrupt: bool,
}

impl Default for CullCatalog {
    fn default() -> Self {
        Self {
            version: CATALOG_VERSION,
            statuses: BTreeMap::new(),
            folders: Vec::new(),
            next_folder_seq: 1,
            auto_advance: true,
            sort_order: SortOrder::ChronoAsc,
            load_failed_corrupt: false,
        }
    }
}

pub fn default_catalog_path() -> PathBuf {
    user_data_dir().join("culling_catalog.json")
}

fn path_key(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn normalize_folder_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Folder name cannot be empty".into());
    }
    if trimmed.chars().any(|c| c.is_control()) {
        return Err("Folder name contains invalid control characters".into());
    }
    if trimmed.chars().count() > MAX_FOLDER_NAME_CHARS {
        return Err(format!(
            "Folder name must be at most {MAX_FOLDER_NAME_CHARS} characters"
        ));
    }
    Ok(trimmed.to_string())
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn write_bytes_atomic_0600(target: &Path, tmp_suffix: &str, bytes: &[u8]) -> Result<(), String> {
    #[cfg(unix)]
    use std::os::unix::fs::OpenOptionsExt;

    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
            }
        }
    }
    let tmp = append_suffix(target, tmp_suffix);
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let mut file = opts
        .open(&tmp)
        .map_err(|e| format!("open temp catalog failed: {e}"))?;
    file.write_all(bytes)
        .and_then(|_| file.sync_all())
        .map_err(|e| format!("write temp catalog failed: {e}"))?;
    drop(file);
    fs::rename(&tmp, target).map_err(|e| format!("rename temp catalog failed: {e}"))
}

impl CullCatalog {
    pub fn load_default() -> (Self, Option<String>) {
        Self::load_from_path(&default_catalog_path())
    }

    pub fn load_from_path(path: &Path) -> (Self, Option<String>) {
        let Ok(raw) = fs::read(path) else {
            return (Self::default(), None);
        };
        if raw.is_empty() {
            let bak = append_suffix(path, ".corrupt.bak");
            if !bak.exists() {
                let _ = write_bytes_atomic_0600(&bak, ".tmp", &raw);
            }
            let cat = Self {
                load_failed_corrupt: true,
                ..Self::default()
            };
            return (
                cat,
                Some(format!(
                    "Empty culling catalog backed up to {} (save locked to prevent overwrite)",
                    bak.display()
                )),
            );
        }
        match serde_json::from_slice::<Self>(&raw) {
            Ok(mut cat) => {
                // Prune any explicitly serialized Unrated keys to keep memory/disk lean.
                cat.statuses.retain(|_, &mut s| s != CullStatus::Unrated);
                if cat.next_folder_seq == 0 {
                    cat.next_folder_seq = (cat.folders.len() as u64) + 1;
                }
                cat.load_failed_corrupt = false;
                (cat, None)
            }
            Err(e) => {
                let bak = append_suffix(path, ".corrupt.bak");
                if !bak.exists() {
                    let _ = write_bytes_atomic_0600(&bak, ".tmp", &raw);
                }
                let cat = Self {
                    load_failed_corrupt: true,
                    ..Self::default()
                };
                (
                    cat,
                    Some(format!(
                        "Corrupt culling catalog ({e}); backed up to {} (save locked to prevent overwrite)",
                        bak.display()
                    )),
                )
            }
        }
    }

    pub fn save_default(&self) -> Result<(), String> {
        self.save_to_path(&default_catalog_path())
    }

    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        if self.load_failed_corrupt {
            return Err(format!(
                "refusing to overwrite unreadable/empty culling catalog at {}; inspect or remove it first",
                path.display()
            ));
        }
        if let Ok(prev) = fs::read(path) {
            if !prev.is_empty() && serde_json::from_slice::<Self>(&prev).is_ok() {
                let bak = append_suffix(path, ".bak");
                let _ = write_bytes_atomic_0600(&bak, ".tmp", &prev);
            }
        }
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|e| format!("serialize catalog failed: {e}"))?;
        write_bytes_atomic_0600(path, ".tmp", &bytes)
    }

    pub fn status_of(&self, path: &Path) -> CullStatus {
        self.statuses
            .get(&path_key(path))
            .copied()
            .unwrap_or(CullStatus::Unrated)
    }

    /// Update culling status without touching the file on disk. Returns `true` if changed.
    pub fn set_status(&mut self, path: &Path, status: CullStatus) -> bool {
        let key = path_key(path);
        match status {
            CullStatus::Unrated => self.statuses.remove(&key).is_some(),
            CullStatus::Pick | CullStatus::Reject => {
                let prev = self
                    .statuses
                    .insert(key, status)
                    .unwrap_or(CullStatus::Unrated);
                prev != status
            }
        }
    }

    pub fn counts_for<'a>(&self, paths: impl Iterator<Item = &'a Path>) -> CullCounts {
        let mut c = CullCounts::default();
        for p in paths {
            c.total += 1;
            match self.status_of(p) {
                CullStatus::Unrated => c.unrated += 1,
                CullStatus::Pick => c.pick += 1,
                CullStatus::Reject => c.reject += 1,
            }
        }
        c
    }

    pub fn create_folder(&mut self, raw_name: &str) -> Result<String, String> {
        let name = normalize_folder_name(raw_name)?;
        if self
            .folders
            .iter()
            .any(|f| f.name.eq_ignore_ascii_case(&name))
        {
            return Err(format!("Folder already exists: {name}"));
        }
        let mut id_num = self.next_folder_seq.max(1);
        let id = loop {
            let cand = format!("f_{id_num}");
            if !self.folders.iter().any(|f| f.id == cand) {
                self.next_folder_seq = id_num + 1;
                break cand;
            }
            id_num += 1;
        };
        self.folders.push(VirtualFolder {
            id: id.clone(),
            name,
            paths: Vec::new(),
            statuses: BTreeMap::new(),
        });
        Ok(id)
    }

    pub fn rename_folder(&mut self, id: &str, new_raw_name: &str) -> Result<(), String> {
        let name = normalize_folder_name(new_raw_name)?;
        if self
            .folders
            .iter()
            .any(|f| f.id != id && f.name.eq_ignore_ascii_case(&name))
        {
            return Err(format!("Folder already exists: {name}"));
        }
        let Some(folder) = self.folders.iter_mut().find(|f| f.id == id) else {
            return Err("Folder not found".into());
        };
        folder.name = name;
        Ok(())
    }

    /// Remove only the virtual reference folder. Never deletes any image file.
    pub fn delete_folder(&mut self, id: &str) -> bool {
        let before = self.folders.len();
        self.folders.retain(|f| f.id != id);
        self.folders.len() != before
    }

    pub fn folder(&self, id: &str) -> Option<&VirtualFolder> {
        self.folders.iter().find(|f| f.id == id)
    }

    pub fn folder_contains(&self, id: &str, path: &Path) -> bool {
        self.folder(id)
            .is_some_and(|f| f.paths.iter().any(|p| p == path))
    }

    /// Per-folder 3-state status (`Pick`=選択, `Unrated`=非選択, `Reject`=非採用).
    /// Legacy folders storing paths only treat those entries as `Pick`.
    pub fn folder_status_of(&self, id: &str, path: &Path) -> CullStatus {
        let Some(folder) = self.folder(id) else {
            return CullStatus::Unrated;
        };
        let key = path_key(path);
        if let Some(st) = folder.statuses.get(&key) {
            *st
        } else if folder.paths.iter().any(|p| p == path) {
            CullStatus::Pick
        } else {
            CullStatus::Unrated
        }
    }

    /// Update a photo's 3-state status inside virtual folder `id` and keep `paths`
    /// synchronized with `Pick` (`選択`) entries for export/backward compatibility.
    pub fn set_folder_status(&mut self, id: &str, path: &Path, status: CullStatus) -> bool {
        let prev = self.folder_status_of(id, path);
        let Some(folder) = self.folders.iter_mut().find(|f| f.id == id) else {
            return false;
        };
        let key = path_key(path);
        match status {
            CullStatus::Unrated => {
                folder.statuses.remove(&key);
                folder.paths.retain(|p| p != path);
            }
            CullStatus::Pick => {
                folder.statuses.insert(key, CullStatus::Pick);
                if !folder.paths.iter().any(|p| p == path) {
                    folder.paths.push(path.to_path_buf());
                }
            }
            CullStatus::Reject => {
                folder.statuses.insert(key, CullStatus::Reject);
                folder.paths.retain(|p| p != path);
            }
        }
        prev != status
    }

    pub fn folder_counts_for<'a>(
        &self,
        id: &str,
        paths: impl Iterator<Item = &'a Path>,
    ) -> CullCounts {
        let mut c = CullCounts::default();
        for p in paths {
            c.total += 1;
            match self.folder_status_of(id, p) {
                CullStatus::Unrated => c.unrated += 1,
                CullStatus::Pick => c.pick += 1,
                CullStatus::Reject => c.reject += 1,
            }
        }
        c
    }

    pub fn add_to_folder(&mut self, id: &str, path: &Path) -> bool {
        let Some(folder) = self.folders.iter_mut().find(|f| f.id == id) else {
            return false;
        };
        let key = path_key(path);
        let was_in = folder.paths.iter().any(|p| p == path);
        folder.statuses.insert(key, CullStatus::Pick);
        if was_in {
            false
        } else {
            folder.paths.push(path.to_path_buf());
            true
        }
    }

    pub fn remove_from_folder(&mut self, id: &str, path: &Path) -> bool {
        let Some(folder) = self.folders.iter_mut().find(|f| f.id == id) else {
            return false;
        };
        let key = path_key(path);
        let rm_s = folder.statuses.remove(&key).is_some();
        let before = folder.paths.len();
        folder.paths.retain(|p| p != path);
        rm_s || folder.paths.len() != before
    }

    /// Toggle membership of `path` in virtual folder `id`.
    /// Returns `Some(true)` if added, `Some(false)` if removed, `None` if folder not found.
    pub fn toggle_in_folder(&mut self, id: &str, path: &Path) -> Option<bool> {
        let folder = self.folders.iter_mut().find(|f| f.id == id)?;
        let key = path_key(path);
        if let Some(idx) = folder.paths.iter().position(|p| p == path) {
            folder.paths.remove(idx);
            folder.statuses.remove(&key);
            Some(false)
        } else {
            folder.paths.push(path.to_path_buf());
            folder.statuses.insert(key, CullStatus::Pick);
            Some(true)
        }
    }

    /// Bulk-reference every `Pick`ed photo from `candidates` into `id` (deduplicated).
    pub fn add_picked_to_folder(&mut self, id: &str, candidates: &[PathBuf]) -> usize {
        let picked: Vec<PathBuf> = candidates
            .iter()
            .filter(|p| self.status_of(p) == CullStatus::Pick)
            .cloned()
            .collect();
        let Some(folder) = self.folders.iter_mut().find(|f| f.id == id) else {
            return 0;
        };
        let mut added = 0usize;
        for p in picked {
            folder.statuses.insert(path_key(&p), CullStatus::Pick);
            if !folder.paths.iter().any(|existing| existing == &p) {
                folder.paths.push(p);
                added += 1;
            }
        }
        added
    }

    pub fn folders_containing(&self, path: &Path) -> Vec<&VirtualFolder> {
        self.folders
            .iter()
            .filter(|f| f.paths.iter().any(|p| p == path))
            .collect()
    }

    /// Export a plain UTF-8 list of referenced original image paths (non-destructive).
    pub fn export_folder_path_list(&self, id: &str, out_path: &Path) -> Result<usize, String> {
        let Some(folder) = self.folder(id) else {
            return Err("Folder not found".into());
        };
        let mut content = String::new();
        for p in &folder.paths {
            content.push_str(&p.to_string_lossy());
            content.push('\n');
        }
        write_bytes_atomic_0600(out_path, ".tmp", content.as_bytes())?;
        Ok(folder.paths.len())
    }
}

/// Returns whether a photo with `status` remains visible under `filter`.
pub fn matches_status_filter(filter: &CullFilter, status: CullStatus) -> bool {
    match filter {
        CullFilter::All | CullFilter::Folder(_) => true,
        CullFilter::Unrated => status == CullStatus::Unrated,
        CullFilter::Pick => status == CullStatus::Pick,
        CullFilter::Reject => status == CullStatus::Reject,
    }
}

/// Compute the target photo after navigating relative to `current` inside `visible` (no wrap).
pub fn compute_nav_target(visible: &[PathBuf], current: &Path, delta: isize) -> Option<PathBuf> {
    if visible.is_empty() {
        return None;
    }
    let idx = visible.iter().position(|p| p == current).unwrap_or(0) as isize;
    let next = (idx + delta).clamp(0, (visible.len() - 1) as isize) as usize;
    visible.get(next).cloned()
}

/// Compute the next target photo **before** mutating status, so filtered views (e.g. `Unrated`)
/// never skip the item that slides into the current index.
pub fn compute_post_rate_target(
    visible: &[PathBuf],
    current: &Path,
    will_leave_filter: bool,
    auto_advance: bool,
) -> Option<PathBuf> {
    if visible.is_empty() {
        return None;
    }
    let Some(idx) = visible.iter().position(|p| p == current) else {
        return visible.first().cloned();
    };
    if auto_advance {
        if idx + 1 < visible.len() {
            Some(visible[idx + 1].clone())
        } else if will_leave_filter {
            if idx > 0 {
                Some(visible[idx - 1].clone())
            } else {
                None
            }
        } else {
            Some(visible[idx].clone())
        }
    } else if will_leave_filter {
        if idx + 1 < visible.len() {
            Some(visible[idx + 1].clone())
        } else if idx > 0 {
            Some(visible[idx - 1].clone())
        } else {
            None
        }
    } else {
        Some(visible[idx].clone())
    }
}

/// Howard Hinnant's civil-to-days conversion (proleptic Gregorian calendar).
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = m as i64;
    let doy = (153 * (mp + if mp > 2 { -3 } else { 9 }) + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Inverse conversion from Unix-style day count to `(year, month, day)`.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    (y + if m <= 2 { 1 } else { 0 }, m as u32, d as u32)
}

fn naive_to_epoch(y: i64, m: u32, d: u32, hh: u32, mm: u32, ss: u32) -> Option<i64> {
    if !(1900..=2200).contains(&y)
        || !(1..=12).contains(&m)
        || !(1..=31).contains(&d)
        || hh > 23
        || mm > 59
        || ss > 59
    {
        return None;
    }
    Some(days_from_civil(y, m, d) * 86_400 + hh as i64 * 3_600 + mm as i64 * 60 + ss as i64)
}

/// Format an epoch timestamp as compact `YYYY-MM-DD HH:MM`.
pub fn format_timestamp(ts: i64) -> String {
    let days = ts.div_euclid(86_400);
    let sod = ts.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    let hh = sod / 3_600;
    let mm = (sod % 3_600) / 60;
    format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02}")
}

/// Format a capture timestamp with an unambiguous timezone/source label for display.
/// - EXIF with `OffsetTime*`: shows camera wall-clock time plus `±HH:MM [EXIF]`
/// - EXIF without offset: shows camera naive time `[EXIF]`
/// - File `mtime` fallback: shows `UTC [mtime]`
pub fn format_timestamp_label(ts_utc: i64, is_exif: bool, offset_secs: Option<i64>) -> String {
    if is_exif {
        if let Some(off) = offset_secs {
            let local_ts = ts_utc + off;
            let sign = if off < 0 { '-' } else { '+' };
            let abs = off.abs();
            let oh = abs / 3_600;
            let om = (abs % 3_600) / 60;
            format!(
                "{} {sign}{oh:02}:{om:02} [EXIF]",
                format_timestamp(local_ts)
            )
        } else {
            format!("{} [EXIF]", format_timestamp(ts_utc))
        }
    } else {
        format!("{} UTC [mtime]", format_timestamp(ts_utc))
    }
}

/// Parse user-entered start filter (`YYYY-MM-DD`, `YYYY/MM/DD`, `YYYY-MM-DD HH:MM`, or
/// `YYYY-MM-DD HH:MM:SS`). For date-only input, `end_of_day=true` maps to `23:59:59` so
/// reverse chronological (`New→Old`) includes that entire day.
pub fn parse_start_filter(raw: &str, end_of_day: bool) -> Option<i64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let norm = s.replace(['/', 'T'], " ");
    let mut parts = norm.split_whitespace();
    let date_part = parts.next()?;
    let d_fields: Vec<&str> = date_part.split(['-', ':']).collect();
    if d_fields.len() != 3 {
        return None;
    }
    let y: i64 = d_fields[0].parse().ok()?;
    let m: u32 = d_fields[1].parse().ok()?;
    let d: u32 = d_fields[2].parse().ok()?;
    if let Some(time_part) = parts.next() {
        let t_fields: Vec<&str> = time_part.split(':').collect();
        let hh: u32 = t_fields.first()?.parse().ok()?;
        let mm: u32 = t_fields.get(1).and_then(|x| x.parse().ok()).unwrap_or(0);
        let ss: u32 = t_fields.get(2).and_then(|x| x.parse().ok()).unwrap_or(0);
        naive_to_epoch(y, m, d, hh, mm, ss)
    } else if end_of_day {
        naive_to_epoch(y, m, d, 23, 59, 59)
    } else {
        naive_to_epoch(y, m, d, 0, 0, 0)
    }
}

/// Check whether a photo timestamp passes the user's "start from" filter for `order`.
pub fn passes_start_filter(ts: i64, order: SortOrder, start_ts: Option<i64>) -> bool {
    let Some(bound) = start_ts else {
        return true;
    };
    match order {
        SortOrder::ChronoDesc => ts <= bound,
        SortOrder::ChronoAsc | SortOrder::NameAsc => ts >= bound,
    }
}

fn read_u16_e(bytes: &[u8], off: usize, le: bool) -> Option<u16> {
    let s = bytes.get(off..off + 2)?;
    Some(if le {
        u16::from_le_bytes([s[0], s[1]])
    } else {
        u16::from_be_bytes([s[0], s[1]])
    })
}

fn read_u32_e(bytes: &[u8], off: usize, le: bool) -> Option<u32> {
    let s = bytes.get(off..off + 4)?;
    Some(if le {
        u32::from_le_bytes([s[0], s[1], s[2], s[3]])
    } else {
        u32::from_be_bytes([s[0], s[1], s[2], s[3]])
    })
}

fn parse_exif_datetime_ascii(s: &[u8]) -> Option<i64> {
    let txt = std::str::from_utf8(s).ok()?.trim_matches(['\0', ' ']);
    if txt.len() < 19 {
        return None;
    }
    let y: i64 = txt.get(0..4)?.parse().ok()?;
    let m: u32 = txt.get(5..7)?.parse().ok()?;
    let d: u32 = txt.get(8..10)?.parse().ok()?;
    let hh: u32 = txt.get(11..13)?.parse().ok()?;
    let mm: u32 = txt.get(14..16)?.parse().ok()?;
    let ss: u32 = txt.get(17..19)?.parse().ok()?;
    naive_to_epoch(y, m, d, hh, mm, ss)
}

fn parse_exif_offset_secs(s: &[u8]) -> Option<i64> {
    let txt = std::str::from_utf8(s).ok()?.trim_matches(['\0', ' ']);
    if txt.eq_ignore_ascii_case("Z") {
        return Some(0);
    }
    let bytes = txt.as_bytes();
    let sign: i64 = match bytes.first()? {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let (hh_s, mm_s) = match bytes.len() {
        6 if bytes[3] == b':' => (txt.get(1..3)?, txt.get(4..6)?),
        5 => (txt.get(1..3)?, txt.get(3..5)?),
        _ => return None,
    };
    let hh: i64 = hh_s.parse().ok()?;
    let mm: i64 = mm_s.parse().ok()?;
    if hh > 14 || mm >= 60 || (hh == 14 && mm > 0) {
        return None;
    }
    Some(sign * (hh * 3600 + mm * 60))
}

fn read_tiff_ascii_slice(bytes: &[u8], entry: usize, fcount: u32, le: bool) -> Option<&[u8]> {
    let len = fcount as usize;
    if len <= 4 {
        bytes.get(entry + 8..entry + 8 + len)
    } else {
        let val_off = read_u32_e(bytes, entry + 8, le)? as usize;
        bytes.get(val_off..val_off + len)
    }
}

fn parse_tiff_datetime(bytes: &[u8]) -> Option<(i64, Option<i64>)> {
    if bytes.len() < 8 {
        return None;
    }
    let le = match &bytes[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let magic = read_u16_e(bytes, 2, le)?;
    if magic != 42 && magic != 0x0055 {
        return None;
    }
    let first_ifd = read_u32_e(bytes, 4, le)? as usize;
    let mut orig_dt: Option<i64> = None;
    let mut orig_off: Option<i64> = None;
    let mut dig_dt: Option<i64> = None;
    let mut dig_off: Option<i64> = None;
    let mut mod_dt: Option<i64> = None;
    let mut mod_off: Option<i64> = None;
    let mut queue = vec![first_ifd];
    let mut visited = Vec::new();
    while let Some(ifd_off) = queue.pop() {
        if ifd_off == 0
            || ifd_off + 2 > bytes.len()
            || visited.contains(&ifd_off)
            || visited.len() > 16
        {
            continue;
        }
        visited.push(ifd_off);
        let Some(count) = read_u16_e(bytes, ifd_off, le).filter(|&c| c < 512) else {
            continue;
        };
        for i in 0..count as usize {
            let entry = ifd_off + 2 + i * 12;
            let Some(tag) = read_u16_e(bytes, entry, le) else {
                break;
            };
            let Some(fcount) = read_u32_e(bytes, entry + 4, le) else {
                break;
            };
            match tag {
                0x8769 => {
                    // ExifIFD pointer
                    if let Some(sub) = read_u32_e(bytes, entry + 8, le) {
                        queue.push(sub as usize);
                    }
                }
                0x9003 | 0x9004 | 0x0132 if (19..=64).contains(&fcount) => {
                    if let Some(slice) = read_tiff_ascii_slice(bytes, entry, fcount, le) {
                        if let Some(ts) = parse_exif_datetime_ascii(slice) {
                            match tag {
                                0x9003 => orig_dt = Some(ts),
                                0x9004 if dig_dt.is_none() => {
                                    dig_dt = Some(ts);
                                }
                                0x0132 if mod_dt.is_none() => {
                                    mod_dt = Some(ts);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                0x9010..=0x9012 if (1..=10).contains(&fcount) => {
                    if let Some(slice) = read_tiff_ascii_slice(bytes, entry, fcount, le) {
                        if let Some(off) = parse_exif_offset_secs(slice) {
                            match tag {
                                0x9011 => orig_off = Some(off),
                                0x9012 if dig_off.is_none() => {
                                    dig_off = Some(off);
                                }
                                0x9010 if mod_off.is_none() => {
                                    mod_off = Some(off);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(ts) = orig_dt {
        Some((ts - orig_off.unwrap_or(0), orig_off))
    } else if let Some(ts) = dig_dt {
        Some((ts - dig_off.unwrap_or(0), dig_off))
    } else {
        mod_dt.map(|ts| (ts - mod_off.unwrap_or(0), mod_off))
    }
}

/// Extract EXIF `DateTimeOriginal` (or `DateTime`) and optional `OffsetTime*` (seconds)
/// from the first 64 KB of JPEG or TIFF/RAW bytes. Returns `(utc_epoch_secs, offset_secs)`.
pub fn parse_exif_datetime_header_with_offset(bytes: &[u8]) -> Option<(i64, Option<i64>)> {
    if bytes.starts_with(&[0xFF, 0xD8]) {
        let mut i = 2usize;
        while i + 4 <= bytes.len() {
            if bytes[i] != 0xFF {
                break;
            }
            let marker = bytes[i + 1];
            if marker == 0xDA || marker == 0xD9 {
                break;
            }
            let len = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
            if len < 2 || i + 2 + len > bytes.len() {
                break;
            }
            if marker == 0xE1 && len > 14 && bytes.get(i + 4..i + 10) == Some(b"Exif\0\0") {
                return parse_tiff_datetime(&bytes[i + 10..i + 2 + len]);
            }
            i += 2 + len;
        }
        return None;
    }
    parse_tiff_datetime(bytes)
}

/// Extract EXIF `DateTimeOriginal` (or `DateTime`) from the first 64 KB of JPEG or TIFF/RAW bytes.
pub fn parse_exif_datetime_header(bytes: &[u8]) -> Option<i64> {
    parse_exif_datetime_header_with_offset(bytes).map(|(ts, _)| ts)
}

/// Fast capture timestamp lookup with optional EXIF timezone offset.
/// Returns `(utc_timestamp_secs, is_exif, offset_secs)`.
pub fn fast_capture_timestamp_with_offset(path: &Path) -> (i64, bool, Option<i64>) {
    use std::io::Read;
    if let Ok(mut f) = fs::File::open(path) {
        let mut buf = vec![0u8; HEADER_READ_LIMIT];
        if let Ok(n) = f.read(&mut buf) {
            if let Some((ts, off)) = parse_exif_datetime_header_with_offset(&buf[..n]) {
                return (ts, true, off);
            }
        }
    }
    let mtime = fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    (mtime, false, None)
}

/// Fast capture timestamp lookup: reads at most the first 64 KB for EXIF date,
/// falling back to file mtime. Returns `(timestamp_secs, is_exif)`.
pub fn fast_capture_timestamp(path: &Path) -> (i64, bool) {
    let (ts, is_exif, _) = fast_capture_timestamp_with_offset(path);
    (ts, is_exif)
}

/// Compare two items according to `order` (with filename tie-breaking for stability).
pub fn cmp_order(
    order: SortOrder,
    a_name: &str,
    a_ts: i64,
    b_name: &str,
    b_ts: i64,
) -> std::cmp::Ordering {
    match order {
        SortOrder::NameAsc => a_name.cmp(b_name),
        SortOrder::ChronoAsc => a_ts.cmp(&b_ts).then_with(|| a_name.cmp(b_name)),
        SortOrder::ChronoDesc => b_ts.cmp(&a_ts).then_with(|| a_name.cmp(b_name)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn status_and_counts_round_trip() {
        let mut cat = CullCatalog::default();
        let a = PathBuf::from("/photos/a.jpg");
        let b = PathBuf::from("/photos/b.nef");
        let c = PathBuf::from("/photos/c.png");
        assert_eq!(cat.status_of(&a), CullStatus::Unrated);
        assert!(cat.set_status(&a, CullStatus::Pick));
        assert!(!cat.set_status(&a, CullStatus::Pick));
        assert!(cat.set_status(&b, CullStatus::Reject));
        let counts = cat.counts_for([a.as_path(), b.as_path(), c.as_path()].into_iter());
        assert_eq!(
            counts,
            CullCounts {
                total: 3,
                unrated: 1,
                pick: 1,
                reject: 1,
            }
        );
        assert!(cat.set_status(&a, CullStatus::Unrated));
        assert!(!cat.statuses.contains_key("/photos/a.jpg"));
    }

    #[test]
    fn virtual_folder_crud_and_dedup() {
        let mut cat = CullCatalog::default();
        let id = cat.create_folder("  Best Shots  ").unwrap();
        assert!(cat.create_folder("best shots").is_err());
        assert!(cat.create_folder("   ").is_err());
        let p1 = PathBuf::from("/d1/01.arw");
        let p2 = PathBuf::from("/d2/02.jpg");
        assert!(cat.add_to_folder(&id, &p1));
        assert!(!cat.add_to_folder(&id, &p1)); // deduplicated
        cat.set_status(&p1, CullStatus::Pick);
        cat.set_status(&p2, CullStatus::Pick);
        assert_eq!(cat.add_picked_to_folder(&id, &[p1.clone(), p2.clone()]), 1);
        assert_eq!(cat.folder(&id).unwrap().paths.len(), 2);
        assert_eq!(cat.toggle_in_folder(&id, &p1), Some(false));
        assert_eq!(cat.folders_containing(&p2).len(), 1);
        cat.rename_folder(&id, "Delivery").unwrap();
        assert_eq!(cat.folder(&id).unwrap().name, "Delivery");
        assert!(cat.delete_folder(&id));
        assert!(!cat.delete_folder(&id));
    }

    #[test]
    fn auto_advance_never_skips_in_unrated_filter() {
        let v = vec![
            PathBuf::from("a.jpg"),
            PathBuf::from("b.jpg"),
            PathBuf::from("c.jpg"),
        ];
        // Rating middle item while in Unrated filter leaves it out -> next is c.jpg
        assert_eq!(
            compute_post_rate_target(&v, Path::new("b.jpg"), true, true),
            Some(PathBuf::from("c.jpg"))
        );
        // Rating last item in Unrated filter falls back to b.jpg instead of empty
        assert_eq!(
            compute_post_rate_target(&v, Path::new("c.jpg"), true, true),
            Some(PathBuf::from("b.jpg"))
        );
        // Rating last single item in Unrated filter returns None
        assert_eq!(
            compute_post_rate_target(
                &[PathBuf::from("only.jpg")],
                Path::new("only.jpg"),
                true,
                true
            ),
            None
        );
        // In All filter with auto_advance=false, stay on current item
        assert_eq!(
            compute_post_rate_target(&v, Path::new("a.jpg"), false, false),
            Some(PathBuf::from("a.jpg"))
        );
        // In All filter with auto_advance=true, advance to next
        assert_eq!(
            compute_post_rate_target(&v, Path::new("a.jpg"), false, true),
            Some(PathBuf::from("b.jpg"))
        );
    }

    #[test]
    fn atomic_save_load_and_corrupt_backup() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("culling_catalog.json");
        let mut cat = CullCatalog {
            auto_advance: false,
            ..Default::default()
        };
        let fid = cat.create_folder("Selects").unwrap();
        let p = PathBuf::from("/tmp/nonexistent_sample.jpg");
        cat.set_status(&p, CullStatus::Pick);
        cat.add_to_folder(&fid, &p);
        cat.save_to_path(&path).unwrap();

        let (loaded, warn) = CullCatalog::load_from_path(&path);
        assert!(warn.is_none());
        assert!(!loaded.auto_advance);
        assert_eq!(loaded.status_of(&p), CullStatus::Pick);
        assert!(loaded.folder_contains(&fid, &p));

        // Verify .bak created on subsequent save
        cat.save_to_path(&path).unwrap();
        assert!(append_suffix(&path, ".bak").is_file());

        // Corrupt file is backed up AND subsequent save refuses to overwrite original bytes
        fs::write(&path, b"{not valid json").unwrap();
        let (corrupt_cat, corrupt_warn) = CullCatalog::load_from_path(&path);
        assert!(corrupt_warn.is_some());
        assert!(corrupt_cat.load_failed_corrupt);
        assert!(append_suffix(&path, ".corrupt.bak").is_file());
        assert!(corrupt_cat.save_to_path(&path).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"{not valid json");
    }

    #[test]
    fn export_path_list_writes_utf8_lines() {
        let dir = tempdir().unwrap();
        let mut cat = CullCatalog::default();
        let fid = cat.create_folder("Export").unwrap();
        cat.add_to_folder(&fid, Path::new("/photos/1.nef"));
        cat.add_to_folder(&fid, Path::new("/photos/2.jpg"));
        let out = dir.path().join("list.txt");
        let n = cat.export_folder_path_list(&fid, &out).unwrap();
        assert_eq!(n, 2);
        assert_eq!(
            fs::read_to_string(&out).unwrap(),
            "/photos/1.nef\n/photos/2.jpg\n"
        );
    }

    #[test]
    fn start_filter_and_timestamp_formatting_work() {
        let ts_start = parse_start_filter("2026-12-25", false).unwrap();
        let ts_end = parse_start_filter("2026-12-25", true).unwrap();
        let ts_mid = parse_start_filter("2026-12-25 14:30", false).unwrap();
        assert_eq!(format_timestamp(ts_mid), "2026-12-25 14:30");
        assert!(passes_start_filter(
            ts_mid,
            SortOrder::ChronoAsc,
            Some(ts_start)
        ));
        assert!(!passes_start_filter(
            ts_start - 1,
            SortOrder::ChronoAsc,
            Some(ts_start)
        ));
        assert!(passes_start_filter(
            ts_mid,
            SortOrder::ChronoDesc,
            Some(ts_end)
        ));
        assert!(!passes_start_filter(
            ts_end + 1,
            SortOrder::ChronoDesc,
            Some(ts_end)
        ));
        assert!(parse_start_filter("not-a-date", false).is_none());
    }

    #[test]
    fn parses_exif_datetime_from_minimal_tiff_header() {
        // Minimal little-endian TIFF with IFD0 -> DateTime (0x0132) at offset 26.
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset
        buf.extend_from_slice(&1u16.to_le_bytes()); // 1 entry
        buf.extend_from_slice(&0x0132u16.to_le_bytes()); // DateTime
        buf.extend_from_slice(&2u16.to_le_bytes()); // ASCII
        buf.extend_from_slice(&20u32.to_le_bytes()); // count
        buf.extend_from_slice(&26u32.to_le_bytes()); // value offset
        buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD
        buf.extend_from_slice(b"2026:11:03 08:15:42\0");
        let ts = parse_exif_datetime_header(&buf).unwrap();
        assert_eq!(format_timestamp(ts), "2026-11-03 08:15");
    }

    #[test]
    fn applies_exif_offset_time_original_to_utc() {
        // Helper to build IFD0 -> ExifIFD with DateTimeOriginal (0x9003) + OffsetTimeOriginal (0x9011)
        let build = |dt: &[u8], off_bytes: &[u8]| {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"II");
            buf.extend_from_slice(&42u16.to_le_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes()); // IFD0 at 8
                                                        // IFD0: 1 entry (0x8769 -> ExifIFD at 26)
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&0x8769u16.to_le_bytes());
            buf.extend_from_slice(&4u16.to_le_bytes()); // LONG
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&26u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD
                                                        // ExifIFD at 26: 2 entries -> payload starts at 26 + 2 + 24 + 4 = 56
            let dt_off = 56u32;
            let tz_off = dt_off + dt.len() as u32;
            buf.extend_from_slice(&2u16.to_le_bytes());
            buf.extend_from_slice(&0x9003u16.to_le_bytes());
            buf.extend_from_slice(&2u16.to_le_bytes()); // ASCII
            buf.extend_from_slice(&(dt.len() as u32).to_le_bytes());
            buf.extend_from_slice(&dt_off.to_le_bytes());
            buf.extend_from_slice(&0x9011u16.to_le_bytes());
            buf.extend_from_slice(&2u16.to_le_bytes()); // ASCII
            buf.extend_from_slice(&(off_bytes.len() as u32).to_le_bytes());
            if off_bytes.len() <= 4 {
                let mut inline = [0u8; 4];
                inline[..off_bytes.len()].copy_from_slice(off_bytes);
                buf.extend_from_slice(&inline);
            } else {
                buf.extend_from_slice(&tz_off.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD
            buf.extend_from_slice(dt);
            if off_bytes.len() > 4 {
                buf.extend_from_slice(off_bytes);
            }
            buf
        };

        let jst = build(b"2026:11:03 08:15:42\0", b"+09:00\0");
        let (jst_ts, jst_off) = parse_exif_datetime_header_with_offset(&jst).unwrap();
        assert_eq!(format_timestamp(jst_ts), "2026-11-02 23:15");
        assert_eq!(
            format_timestamp_label(jst_ts, true, jst_off),
            "2026-11-03 08:15 +09:00 [EXIF]"
        );
        let est = build(b"2026:11:03 08:15:42\0", b"-05:00\0");
        let (est_ts, est_off) = parse_exif_datetime_header_with_offset(&est).unwrap();
        assert_eq!(format_timestamp(est_ts), "2026-11-03 13:15");
        assert_eq!(
            format_timestamp_label(est_ts, true, est_off),
            "2026-11-03 08:15 -05:00 [EXIF]"
        );
        let utc = build(b"2026:11:03 08:15:42\0", b"Z\0");
        let (utc_ts, utc_off) = parse_exif_datetime_header_with_offset(&utc).unwrap();
        assert_eq!(format_timestamp(utc_ts), "2026-11-03 08:15");
        assert_eq!(
            format_timestamp_label(utc_ts, true, utc_off),
            "2026-11-03 08:15 +00:00 [EXIF]"
        );
        assert_eq!(
            format_timestamp_label(utc_ts, true, None),
            "2026-11-03 08:15 [EXIF]"
        );
        assert_eq!(
            format_timestamp_label(utc_ts, false, None),
            "2026-11-03 08:15 UTC [mtime]"
        );
        assert_eq!(parse_exif_offset_secs(b"+14:00\0"), Some(14 * 3600));
        assert_eq!(parse_exif_offset_secs(b"+14:30\0"), None);
        assert_eq!(parse_exif_offset_secs(b"+09:60\0"), None);
    }

    #[test]
    fn per_folder_three_state_selection_and_legacy_compat() {
        let mut cat = CullCatalog::default();
        let f1 = cat.create_folder("納品").unwrap();
        let f2 = cat.create_folder("SNS").unwrap();
        let p1 = PathBuf::from("/tmp/a.jpg");
        let p2 = PathBuf::from("/tmp/b.jpg");

        // Independent 3-state selection per folder
        assert!(cat.set_folder_status(&f1, &p1, CullStatus::Pick));
        assert!(cat.set_folder_status(&f1, &p2, CullStatus::Reject));
        assert!(cat.set_folder_status(&f2, &p1, CullStatus::Reject));
        assert!(cat.set_folder_status(&f2, &p2, CullStatus::Pick));

        assert_eq!(cat.folder_status_of(&f1, &p1), CullStatus::Pick);
        assert_eq!(cat.folder_status_of(&f1, &p2), CullStatus::Reject);
        assert_eq!(cat.folder_status_of(&f2, &p1), CullStatus::Reject);
        assert_eq!(cat.folder_status_of(&f2, &p2), CullStatus::Pick);
        assert_eq!(cat.folder(&f1).unwrap().paths, vec![p1.clone()]);
        assert_eq!(cat.folder(&f2).unwrap().paths, vec![p2.clone()]);

        // Unselected removes from paths & statuses cleanly
        assert!(cat.set_folder_status(&f1, &p1, CullStatus::Unrated));
        assert_eq!(cat.folder_status_of(&f1, &p1), CullStatus::Unrated);
        assert!(cat.folder(&f1).unwrap().paths.is_empty());

        let counts = cat.folder_counts_for(&f2, [p1.as_path(), p2.as_path()].into_iter());
        assert_eq!(
            counts,
            CullCounts {
                total: 2,
                unrated: 0,
                pick: 1,
                reject: 1
            }
        );

        // Legacy JSON (no `statuses` field) treats `paths` as Pick
        let legacy =
            r#"{"version":1,"folders":[{"id":"f_9","name":"old","paths":["/tmp/a.jpg"]}]}"#;
        let parsed: CullCatalog = serde_json::from_str(legacy).unwrap();
        assert_eq!(parsed.folder_status_of("f_9", &p1), CullStatus::Pick);
        assert_eq!(parsed.folder_status_of("f_9", &p2), CullStatus::Unrated);
    }
}
