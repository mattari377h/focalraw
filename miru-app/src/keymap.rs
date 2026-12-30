use egui::{InputState, Key, Modifiers};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;

pub const KEYMAP_VERSION: u32 = 1;
pub const MAX_KEYS_PER_ACTION: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyScope {
    Global,
    Cull,
    Editor,
}

impl KeyScope {
    pub fn overlaps(self, other: Self) -> bool {
        self == other || self == Self::Global || other == Self::Global
    }

    pub fn label(self, en: bool) -> &'static str {
        match (self, en) {
            (Self::Global, false) => "共通",
            (Self::Global, true) => "Global",
            (Self::Cull, false) => "選別モード",
            (Self::Cull, true) => "Culling",
            (Self::Editor, false) => "編集モード",
            (Self::Editor, true) => "Editor",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyAction {
    // Global
    ToggleCull,
    // Culling
    CullPick,
    CullReject,
    CullUnrated,
    CullNext,
    CullPrev,
    CullAutoAdvance,
    CullZoomToggle,
    CullGridToggle,
    CullCompareToggle,
    CullOpenEditor,
    CullFocusToggle,
    CullExit,
    // Editor
    EditUndo,
    EditRedo,
    EditOpen,
    EditExport,
    EditCopyAdj,
    EditPasteAdj,
    EditFocusToggle,
    EditSplitToggle,
    EditClippingToggle,
    EditCompareOriginal,
    EditResetAdj,
    EditBrushSmaller,
    EditBrushLarger,
    EditZoomFit,
    EditZoom100,
}

impl KeyAction {
    pub const ALL: [Self; 28] = [
        Self::ToggleCull,
        Self::CullPick,
        Self::CullReject,
        Self::CullUnrated,
        Self::CullNext,
        Self::CullPrev,
        Self::CullAutoAdvance,
        Self::CullZoomToggle,
        Self::CullGridToggle,
        Self::CullCompareToggle,
        Self::CullOpenEditor,
        Self::CullFocusToggle,
        Self::CullExit,
        Self::EditUndo,
        Self::EditRedo,
        Self::EditOpen,
        Self::EditExport,
        Self::EditCopyAdj,
        Self::EditPasteAdj,
        Self::EditFocusToggle,
        Self::EditSplitToggle,
        Self::EditClippingToggle,
        Self::EditCompareOriginal,
        Self::EditResetAdj,
        Self::EditBrushSmaller,
        Self::EditBrushLarger,
        Self::EditZoomFit,
        Self::EditZoom100,
    ];

    pub fn scope(self) -> KeyScope {
        match self {
            Self::ToggleCull => KeyScope::Global,
            Self::CullPick
            | Self::CullReject
            | Self::CullUnrated
            | Self::CullNext
            | Self::CullPrev
            | Self::CullAutoAdvance
            | Self::CullZoomToggle
            | Self::CullGridToggle
            | Self::CullCompareToggle
            | Self::CullOpenEditor
            | Self::CullFocusToggle
            | Self::CullExit => KeyScope::Cull,
            Self::EditUndo
            | Self::EditRedo
            | Self::EditOpen
            | Self::EditExport
            | Self::EditCopyAdj
            | Self::EditPasteAdj
            | Self::EditFocusToggle
            | Self::EditSplitToggle
            | Self::EditClippingToggle
            | Self::EditCompareOriginal
            | Self::EditResetAdj
            | Self::EditBrushSmaller
            | Self::EditBrushLarger
            | Self::EditZoomFit
            | Self::EditZoom100 => KeyScope::Editor,
        }
    }

    pub fn label(self, en: bool) -> &'static str {
        match (self, en) {
            (Self::ToggleCull, false) => "選別モード切替",
            (Self::ToggleCull, true) => "Toggle Culling Mode",
            (Self::CullPick, false) => "採用 (Pick)",
            (Self::CullPick, true) => "Pick",
            (Self::CullReject, false) => "不採用 (Reject)",
            (Self::CullReject, true) => "Reject",
            (Self::CullUnrated, false) => "未選別に戻す",
            (Self::CullUnrated, true) => "Set Unrated",
            (Self::CullNext, false) => "次の写真",
            (Self::CullNext, true) => "Next Photo",
            (Self::CullPrev, false) => "前の写真",
            (Self::CullPrev, true) => "Previous Photo",
            (Self::CullAutoAdvance, false) => "自動送り ON/OFF",
            (Self::CullAutoAdvance, true) => "Toggle Auto-Next",
            (Self::CullZoomToggle, false) => "100% / 全体ズーム",
            (Self::CullZoomToggle, true) => "Zoom 100% / Fit",
            (Self::CullGridToggle, false) => "グリッド / 1枚切替",
            (Self::CullGridToggle, true) => "Grid / Loupe View",
            (Self::CullCompareToggle, false) => "2〜4枚 並列比較",
            (Self::CullCompareToggle, true) => "Compare 2–4 Photos",
            (Self::CullOpenEditor, false) => "編集画面で開く",
            (Self::CullOpenEditor, true) => "Open in Editor",
            (Self::CullFocusToggle, false) => "フォーカス表示",
            (Self::CullFocusToggle, true) => "Focus Mode",
            (Self::CullExit, false) => "選別モード終了",
            (Self::CullExit, true) => "Exit Culling",
            (Self::EditUndo, false) => "元に戻す",
            (Self::EditUndo, true) => "Undo",
            (Self::EditRedo, false) => "やり直し",
            (Self::EditRedo, true) => "Redo",
            (Self::EditOpen, false) => "ファイルを開く",
            (Self::EditOpen, true) => "Open File",
            (Self::EditExport, false) => "書き出し",
            (Self::EditExport, true) => "Export",
            (Self::EditCopyAdj, false) => "調整コピー",
            (Self::EditCopyAdj, true) => "Copy Adjustments",
            (Self::EditPasteAdj, false) => "調整ペースト",
            (Self::EditPasteAdj, true) => "Paste Adjustments",
            (Self::EditFocusToggle, false) => "フォーカス表示",
            (Self::EditFocusToggle, true) => "Focus Mode",
            (Self::EditSplitToggle, false) => "分割比較",
            (Self::EditSplitToggle, true) => "Split Wipe",
            (Self::EditClippingToggle, false) => "白黒警告ゼブラ",
            (Self::EditClippingToggle, true) => "Clipping Zebra",
            (Self::EditCompareOriginal, false) => "元画像比較",
            (Self::EditCompareOriginal, true) => "Compare Original",
            (Self::EditResetAdj, false) => "調整リセット",
            (Self::EditResetAdj, true) => "Reset Adjustments",
            (Self::EditBrushSmaller, false) => "ブラシ縮小",
            (Self::EditBrushSmaller, true) => "Brush Smaller",
            (Self::EditBrushLarger, false) => "ブラシ拡大",
            (Self::EditBrushLarger, true) => "Brush Larger",
            (Self::EditZoomFit, false) => "画面全体フィット",
            (Self::EditZoomFit, true) => "Zoom Fit",
            (Self::EditZoom100, false) => "100% ズーム",
            (Self::EditZoom100, true) => "Zoom 100%",
        }
    }

    pub fn default_keys(self) -> Vec<KeyCombo> {
        let k = |key| KeyCombo::plain(key);
        let c = |key| KeyCombo {
            key,
            ctrl: true,
            shift: false,
            alt: false,
        };
        let cs = |key| KeyCombo {
            key,
            ctrl: true,
            shift: true,
            alt: false,
        };
        match self {
            Self::ToggleCull => vec![k(KeyName::C)],
            Self::CullPick => vec![k(KeyName::P), k(KeyName::ArrowUp)],
            Self::CullReject => vec![k(KeyName::X), k(KeyName::ArrowDown), k(KeyName::Delete)],
            Self::CullUnrated => vec![k(KeyName::U), k(KeyName::Backspace)],
            Self::CullNext => vec![k(KeyName::ArrowRight), k(KeyName::D), k(KeyName::Space)],
            Self::CullPrev => vec![k(KeyName::ArrowLeft), k(KeyName::A)],
            Self::CullAutoAdvance => vec![k(KeyName::N)],
            Self::CullZoomToggle => vec![k(KeyName::Z)],
            Self::CullGridToggle => vec![k(KeyName::G)],
            Self::CullCompareToggle => vec![k(KeyName::V)],
            Self::CullOpenEditor => vec![k(KeyName::Enter)],
            Self::CullFocusToggle => vec![k(KeyName::F)],
            Self::CullExit => vec![k(KeyName::Escape)],
            Self::EditUndo => vec![c(KeyName::Z)],
            Self::EditRedo => vec![c(KeyName::Y), cs(KeyName::Z)],
            Self::EditOpen => vec![c(KeyName::O)],
            Self::EditExport => vec![c(KeyName::E)],
            Self::EditCopyAdj => vec![cs(KeyName::C)],
            Self::EditPasteAdj => vec![cs(KeyName::V)],
            Self::EditFocusToggle => vec![k(KeyName::F)],
            Self::EditSplitToggle => vec![k(KeyName::S)],
            Self::EditClippingToggle => vec![k(KeyName::J)],
            Self::EditCompareOriginal => vec![k(KeyName::Backslash)],
            Self::EditResetAdj => vec![k(KeyName::R)],
            Self::EditBrushSmaller => vec![k(KeyName::OpenBracket)],
            Self::EditBrushLarger => vec![k(KeyName::CloseBracket)],
            Self::EditZoomFit => vec![k(KeyName::Num0)],
            Self::EditZoom100 => vec![k(KeyName::Num1)],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyName {
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,
    Num0,
    Num1,
    Num2,
    Num3,
    Num4,
    Num5,
    Num6,
    Num7,
    Num8,
    Num9,
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,
    Space,
    Enter,
    Escape,
    Backspace,
    Delete,
    Tab,
    Home,
    End,
    PageUp,
    PageDown,
    Backslash,
    OpenBracket,
    CloseBracket,
    Comma,
    Period,
    Slash,
    Semicolon,
    Quote,
    Minus,
    Equals,
    Backtick,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
}

impl KeyName {
    pub const ALL: [Self; 73] = [
        Self::A,
        Self::B,
        Self::C,
        Self::D,
        Self::E,
        Self::F,
        Self::G,
        Self::H,
        Self::I,
        Self::J,
        Self::K,
        Self::L,
        Self::M,
        Self::N,
        Self::O,
        Self::P,
        Self::Q,
        Self::R,
        Self::S,
        Self::T,
        Self::U,
        Self::V,
        Self::W,
        Self::X,
        Self::Y,
        Self::Z,
        Self::Num0,
        Self::Num1,
        Self::Num2,
        Self::Num3,
        Self::Num4,
        Self::Num5,
        Self::Num6,
        Self::Num7,
        Self::Num8,
        Self::Num9,
        Self::ArrowUp,
        Self::ArrowDown,
        Self::ArrowLeft,
        Self::ArrowRight,
        Self::Space,
        Self::Enter,
        Self::Escape,
        Self::Backspace,
        Self::Delete,
        Self::Tab,
        Self::Home,
        Self::End,
        Self::PageUp,
        Self::PageDown,
        Self::Backslash,
        Self::OpenBracket,
        Self::CloseBracket,
        Self::Comma,
        Self::Period,
        Self::Slash,
        Self::Semicolon,
        Self::Quote,
        Self::Minus,
        Self::Equals,
        Self::Backtick,
        Self::F1,
        Self::F2,
        Self::F3,
        Self::F4,
        Self::F5,
        Self::F6,
        Self::F7,
        Self::F8,
        Self::F9,
        Self::F10,
        Self::F11,
        Self::F12,
    ];

    pub fn to_egui(self) -> Key {
        match self {
            Self::A => Key::A,
            Self::B => Key::B,
            Self::C => Key::C,
            Self::D => Key::D,
            Self::E => Key::E,
            Self::F => Key::F,
            Self::G => Key::G,
            Self::H => Key::H,
            Self::I => Key::I,
            Self::J => Key::J,
            Self::K => Key::K,
            Self::L => Key::L,
            Self::M => Key::M,
            Self::N => Key::N,
            Self::O => Key::O,
            Self::P => Key::P,
            Self::Q => Key::Q,
            Self::R => Key::R,
            Self::S => Key::S,
            Self::T => Key::T,
            Self::U => Key::U,
            Self::V => Key::V,
            Self::W => Key::W,
            Self::X => Key::X,
            Self::Y => Key::Y,
            Self::Z => Key::Z,
            Self::Num0 => Key::Num0,
            Self::Num1 => Key::Num1,
            Self::Num2 => Key::Num2,
            Self::Num3 => Key::Num3,
            Self::Num4 => Key::Num4,
            Self::Num5 => Key::Num5,
            Self::Num6 => Key::Num6,
            Self::Num7 => Key::Num7,
            Self::Num8 => Key::Num8,
            Self::Num9 => Key::Num9,
            Self::ArrowUp => Key::ArrowUp,
            Self::ArrowDown => Key::ArrowDown,
            Self::ArrowLeft => Key::ArrowLeft,
            Self::ArrowRight => Key::ArrowRight,
            Self::Space => Key::Space,
            Self::Enter => Key::Enter,
            Self::Escape => Key::Escape,
            Self::Backspace => Key::Backspace,
            Self::Delete => Key::Delete,
            Self::Tab => Key::Tab,
            Self::Home => Key::Home,
            Self::End => Key::End,
            Self::PageUp => Key::PageUp,
            Self::PageDown => Key::PageDown,
            Self::Backslash => Key::Backslash,
            Self::OpenBracket => Key::OpenBracket,
            Self::CloseBracket => Key::CloseBracket,
            Self::Comma => Key::Comma,
            Self::Period => Key::Period,
            Self::Slash => Key::Slash,
            Self::Semicolon => Key::Semicolon,
            Self::Quote => Key::Quote,
            Self::Minus => Key::Minus,
            Self::Equals => Key::Equals,
            Self::Backtick => Key::Backtick,
            Self::F1 => Key::F1,
            Self::F2 => Key::F2,
            Self::F3 => Key::F3,
            Self::F4 => Key::F4,
            Self::F5 => Key::F5,
            Self::F6 => Key::F6,
            Self::F7 => Key::F7,
            Self::F8 => Key::F8,
            Self::F9 => Key::F9,
            Self::F10 => Key::F10,
            Self::F11 => Key::F11,
            Self::F12 => Key::F12,
        }
    }

    pub fn from_egui(k: Key) -> Option<Self> {
        Self::ALL.into_iter().find(|n| n.to_egui() == k)
    }

    pub fn canonical(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::C => "C",
            Self::D => "D",
            Self::E => "E",
            Self::F => "F",
            Self::G => "G",
            Self::H => "H",
            Self::I => "I",
            Self::J => "J",
            Self::K => "K",
            Self::L => "L",
            Self::M => "M",
            Self::N => "N",
            Self::O => "O",
            Self::P => "P",
            Self::Q => "Q",
            Self::R => "R",
            Self::S => "S",
            Self::T => "T",
            Self::U => "U",
            Self::V => "V",
            Self::W => "W",
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
            Self::Num0 => "0",
            Self::Num1 => "1",
            Self::Num2 => "2",
            Self::Num3 => "3",
            Self::Num4 => "4",
            Self::Num5 => "5",
            Self::Num6 => "6",
            Self::Num7 => "7",
            Self::Num8 => "8",
            Self::Num9 => "9",
            Self::ArrowUp => "ArrowUp",
            Self::ArrowDown => "ArrowDown",
            Self::ArrowLeft => "ArrowLeft",
            Self::ArrowRight => "ArrowRight",
            Self::Space => "Space",
            Self::Enter => "Enter",
            Self::Escape => "Escape",
            Self::Backspace => "Backspace",
            Self::Delete => "Delete",
            Self::Tab => "Tab",
            Self::Home => "Home",
            Self::End => "End",
            Self::PageUp => "PageUp",
            Self::PageDown => "PageDown",
            Self::Backslash => "Backslash",
            Self::OpenBracket => "OpenBracket",
            Self::CloseBracket => "CloseBracket",
            Self::Comma => "Comma",
            Self::Period => "Period",
            Self::Slash => "Slash",
            Self::Semicolon => "Semicolon",
            Self::Quote => "Quote",
            Self::Minus => "Minus",
            Self::Equals => "Equals",
            Self::Backtick => "Backtick",
            Self::F1 => "F1",
            Self::F2 => "F2",
            Self::F3 => "F3",
            Self::F4 => "F4",
            Self::F5 => "F5",
            Self::F6 => "F6",
            Self::F7 => "F7",
            Self::F8 => "F8",
            Self::F9 => "F9",
            Self::F10 => "F10",
            Self::F11 => "F11",
            Self::F12 => "F12",
        }
    }

    pub fn display_short(self) -> &'static str {
        match self {
            Self::ArrowUp => "↑",
            Self::ArrowDown => "↓",
            Self::ArrowLeft => "←",
            Self::ArrowRight => "→",
            Self::Escape => "Esc",
            Self::Backspace => "Bksp",
            Self::Delete => "Del",
            Self::Backslash => "\\",
            Self::OpenBracket => "[",
            Self::CloseBracket => "]",
            Self::Comma => ",",
            Self::Period => ".",
            Self::Slash => "/",
            Self::Semicolon => ";",
            Self::Quote => "'",
            Self::Minus => "-",
            Self::Equals => "=",
            Self::Backtick => "`",
            other => other.canonical(),
        }
    }
}

impl FromStr for KeyName {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let t = s.trim();
        for k in Self::ALL {
            if k.canonical().eq_ignore_ascii_case(t) || k.display_short().eq_ignore_ascii_case(t) {
                return Ok(k);
            }
        }
        match t.to_ascii_lowercase().as_str() {
            "up" => Ok(Self::ArrowUp),
            "down" => Ok(Self::ArrowDown),
            "left" => Ok(Self::ArrowLeft),
            "right" => Ok(Self::ArrowRight),
            "return" => Ok(Self::Enter),
            "esc" => Ok(Self::Escape),
            "bksp" => Ok(Self::Backspace),
            "del" => Ok(Self::Delete),
            _ => Err(format!("unknown key: {s}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeyCombo {
    pub key: KeyName,
    pub ctrl: bool,
    pub shift: bool,
    pub alt: bool,
}

impl KeyCombo {
    pub const fn plain(key: KeyName) -> Self {
        Self {
            key,
            ctrl: false,
            shift: false,
            alt: false,
        }
    }

    pub fn display_label(self) -> String {
        let mut parts = Vec::with_capacity(4);
        if self.ctrl {
            parts.push("Ctrl");
        }
        if self.shift {
            parts.push("Shift");
        }
        if self.alt {
            parts.push("Alt");
        }
        parts.push(self.key.display_short());
        parts.join("+")
    }

    pub fn matches_input(self, i: &InputState) -> bool {
        if !i.key_pressed(self.key.to_egui()) {
            return false;
        }
        let m: Modifiers = i.modifiers;
        let cmd = m.ctrl || m.command;
        cmd == self.ctrl && m.shift == self.shift && m.alt == self.alt
    }

    /// Capture the first pressed supported key from egui input (used in the remap modal).
    pub fn capture_from_input(i: &InputState) -> Option<Self> {
        let m = i.modifiers;
        let ctrl = m.ctrl || m.command;
        for ev in &i.events {
            if let egui::Event::Key {
                key,
                pressed: true,
                repeat: false,
                ..
            } = ev
            {
                if let Some(name) = KeyName::from_egui(*key) {
                    return Some(Self {
                        key: name,
                        ctrl,
                        shift: m.shift,
                        alt: m.alt,
                    });
                }
            }
        }
        None
    }
}

impl fmt::Display for KeyCombo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.ctrl {
            write!(f, "Ctrl+")?;
        }
        if self.shift {
            write!(f, "Shift+")?;
        }
        if self.alt {
            write!(f, "Alt+")?;
        }
        write!(f, "{}", self.key.canonical())
    }
}

impl FromStr for KeyCombo {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let raw = s.trim();
        if raw.is_empty() {
            return Err("empty key combo".into());
        }
        let mut ctrl = false;
        let mut shift = false;
        let mut alt = false;
        let parts: Vec<&str> = raw.split('+').collect();
        let (mods, last) = parts.split_at(parts.len() - 1);
        for m in mods {
            match m.trim().to_ascii_lowercase().as_str() {
                "ctrl" | "cmd" | "command" | "control" => ctrl = true,
                "shift" => shift = true,
                "alt" | "option" | "opt" => alt = true,
                other => return Err(format!("unknown modifier: {other}")),
            }
        }
        let key = KeyName::from_str(last[0])?;
        Ok(Self {
            key,
            ctrl,
            shift,
            alt,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyConflict {
    pub action: KeyAction,
    pub slot: usize,
    pub combo: KeyCombo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct KeymapFile {
    #[serde(default = "default_version")]
    version: u32,
    #[serde(default)]
    bindings: BTreeMap<KeyAction, Vec<String>>,
}

fn default_version() -> u32 {
    KEYMAP_VERSION
}

#[derive(Debug, Clone)]
pub struct Keymap {
    bindings: BTreeMap<KeyAction, Vec<KeyCombo>>,
    pub load_failed_corrupt: bool,
}

impl Default for Keymap {
    fn default() -> Self {
        let mut bindings = BTreeMap::new();
        for action in KeyAction::ALL {
            bindings.insert(action, action.default_keys());
        }
        Self {
            bindings,
            load_failed_corrupt: false,
        }
    }
}

pub fn default_keymap_path() -> PathBuf {
    miru_core::style_ai::user_data_dir().join("keymap.json")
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
            .map_err(|e| format!("open tmp keymap failed: {e}"))?;
        f.write_all(bytes)
            .map_err(|e| format!("write tmp keymap failed: {e}"))?;
        let _ = f.sync_all();
    }
    fs::rename(&tmp, target).map_err(|e| format!("rename keymap failed: {e}"))
}

impl Keymap {
    pub fn load_default() -> (Self, Option<String>) {
        Self::load_from_path(&default_keymap_path())
    }

    pub fn load_from_path(path: &Path) -> (Self, Option<String>) {
        let raw = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (Self::default(), None),
            Err(e) => {
                let km = Self {
                    load_failed_corrupt: true,
                    ..Default::default()
                };
                return (km, Some(format!("keymap read error: {e}")));
            }
        };
        let parsed: KeymapFile = match serde_json::from_str(&raw) {
            Ok(v) if !raw.trim().is_empty() => v,
            _ => {
                let bak = append_suffix(path, ".corrupt.bak");
                let _ = fs::copy(path, &bak);
                let km = Self {
                    load_failed_corrupt: true,
                    ..Default::default()
                };
                return (
                    km,
                    Some(format!(
                        "keymap corrupt; backed up to {} (defaults active)",
                        bak.display()
                    )),
                );
            }
        };
        let mut km = Self::default();
        let mut dropped = 0usize;
        for (action, list) in parsed.bindings {
            let mut valid = Vec::new();
            for s in list.into_iter().take(MAX_KEYS_PER_ACTION) {
                match KeyCombo::from_str(&s) {
                    Ok(c) if !valid.contains(&c) => valid.push(c),
                    _ => dropped += 1,
                }
            }
            km.bindings.insert(action, valid);
        }
        let warn = if dropped > 0 {
            Some(format!("keymap: ignored {dropped} invalid/duplicate keys"))
        } else {
            None
        };
        (km, warn)
    }

    pub fn save_default(&self) -> Result<(), String> {
        self.save_to_path(&default_keymap_path())
    }

    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        if self.load_failed_corrupt {
            return Err("refusing to overwrite corrupt keymap file (reset defaults first)".into());
        }
        let mut bindings = BTreeMap::new();
        for action in KeyAction::ALL {
            let list = self
                .bindings
                .get(&action)
                .into_iter()
                .flatten()
                .map(|c| c.to_string())
                .collect();
            bindings.insert(action, list);
        }
        let data = KeymapFile {
            version: KEYMAP_VERSION,
            bindings,
        };
        let bytes = serde_json::to_vec_pretty(&data)
            .map_err(|e| format!("serialize keymap failed: {e}"))?;
        if path.is_file() {
            let _ = fs::copy(path, append_suffix(path, ".bak"));
        }
        write_bytes_atomic_0600(path, ".tmp", &bytes)
    }

    pub fn keys(&self, action: KeyAction) -> &[KeyCombo] {
        self.bindings.get(&action).map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn primary_label(&self, action: KeyAction) -> String {
        self.keys(action)
            .first()
            .map(|c| c.display_label())
            .unwrap_or_else(|| "—".into())
    }

    pub fn matches(&self, action: KeyAction, i: &InputState) -> bool {
        self.keys(action).iter().any(|c| c.matches_input(i))
    }

    pub fn find_conflict(
        &self,
        action: KeyAction,
        slot: Option<usize>,
        combo: KeyCombo,
    ) -> Option<KeyConflict> {
        for other in KeyAction::ALL {
            if !action.scope().overlaps(other.scope()) {
                continue;
            }
            for (idx, existing) in self.keys(other).iter().enumerate() {
                if other == action && slot == Some(idx) {
                    continue;
                }
                if *existing == combo {
                    return Some(KeyConflict {
                        action: other,
                        slot: idx,
                        combo,
                    });
                }
            }
        }
        None
    }

    pub fn set_slot(
        &mut self,
        action: KeyAction,
        slot: usize,
        combo: KeyCombo,
    ) -> Result<(), KeyConflict> {
        if let Some(conf) = self.find_conflict(action, Some(slot), combo) {
            return Err(conf);
        }
        let entry = self.bindings.entry(action).or_default();
        if slot < entry.len() {
            entry[slot] = combo;
        } else if entry.len() < MAX_KEYS_PER_ACTION {
            entry.push(combo);
        }
        Ok(())
    }

    pub fn swap_with_conflict(
        &mut self,
        action: KeyAction,
        slot: usize,
        combo: KeyCombo,
        conflict: &KeyConflict,
    ) {
        let old = self.keys(action).get(slot).copied();
        // Remove conflicting occurrence first
        if let Some(list) = self.bindings.get_mut(&conflict.action) {
            if conflict.slot < list.len() {
                if let Some(old_c) = old {
                    list[conflict.slot] = old_c;
                } else {
                    list.remove(conflict.slot);
                }
            }
        }
        let entry = self.bindings.entry(action).or_default();
        if slot < entry.len() {
            entry[slot] = combo;
        } else if entry.len() < MAX_KEYS_PER_ACTION {
            entry.push(combo);
        }
    }

    pub fn remove_slot(&mut self, action: KeyAction, slot: usize) {
        if let Some(list) = self.bindings.get_mut(&action) {
            if slot < list.len() {
                list.remove(slot);
            }
        }
    }

    pub fn reset_action(&mut self, action: KeyAction) {
        self.bindings.insert(action, action.default_keys());
    }

    pub fn reset_all_and_unlock(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let p = std::env::temp_dir().join(format!(
                "focalraw_keymap_test_{tag}_{}_{}",
                std::process::id(),
                nanos
            ));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn default_keymap_has_zero_conflicts() {
        let km = Keymap::default();
        for action in KeyAction::ALL {
            for (idx, combo) in km.keys(action).iter().enumerate() {
                assert_eq!(
                    km.find_conflict(action, Some(idx), *combo),
                    None,
                    "default conflict for {action:?} slot {idx} ({combo})"
                );
            }
        }
    }

    #[test]
    fn combo_round_trip_and_invalid_reject() {
        for raw in [
            "P",
            "ArrowUp",
            "Backslash",
            "Space",
            "Ctrl+Z",
            "Ctrl+Shift+C",
            "Alt+F4",
        ] {
            let parsed = KeyCombo::from_str(raw).unwrap();
            assert_eq!(parsed.to_string(), raw);
        }
        assert!(KeyCombo::from_str("").is_err());
        assert!(KeyCombo::from_str("Super+A").is_err());
        assert!(KeyCombo::from_str("Nonexistent").is_err());
    }

    #[test]
    fn conflict_detection_and_swap() {
        let mut km = Keymap::default();
        let x = KeyCombo::plain(KeyName::X);
        let err = km.set_slot(KeyAction::CullPick, 0, x).unwrap_err();
        assert_eq!(err.action, KeyAction::CullReject);
        assert_eq!(err.slot, 0);

        // Global vs Cull conflicts
        let c = KeyCombo::plain(KeyName::C);
        let gerr = km.set_slot(KeyAction::CullPick, 0, c).unwrap_err();
        assert_eq!(gerr.action, KeyAction::ToggleCull);

        // Cross-scope (Cull vs Editor) is allowed
        let s = KeyCombo::plain(KeyName::S);
        assert!(km.set_slot(KeyAction::CullPick, 0, s).is_ok());

        // Swap moves old Pick key (S) into Reject slot 0 and puts X into Pick slot 0
        km.swap_with_conflict(KeyAction::CullPick, 0, x, &err);
        assert_eq!(km.keys(KeyAction::CullPick)[0], x);
        assert_eq!(km.keys(KeyAction::CullReject)[0], s);
    }

    #[test]
    fn atomic_save_load_merge_and_corrupt_lock() {
        let dir = TestDir::new("atomic");
        let path = dir.path().join("keymap.json");
        let mut km = Keymap::default();
        let k = KeyCombo::plain(KeyName::K);
        km.set_slot(KeyAction::CullPick, 0, k).unwrap();
        km.save_to_path(&path).unwrap();

        let (loaded, warn) = Keymap::load_from_path(&path);
        assert!(warn.is_none());
        assert_eq!(loaded.keys(KeyAction::CullPick)[0], k);

        // Partial JSON keeps unspecified actions at defaults
        fs::write(&path, r#"{"version":1,"bindings":{"cull_pick":["Q"]}}"#).unwrap();
        let (partial, pwarn) = Keymap::load_from_path(&path);
        assert!(pwarn.is_none());
        assert_eq!(
            partial.keys(KeyAction::CullPick),
            &[KeyCombo::plain(KeyName::Q)]
        );
        assert_eq!(
            partial.keys(KeyAction::CullReject),
            KeyAction::CullReject.default_keys().as_slice()
        );

        // Corrupt JSON backs up and refuses overwrite until reset_all_and_unlock()
        fs::write(&path, b"{bad json").unwrap();
        let (corrupt, cwarn) = Keymap::load_from_path(&path);
        assert!(cwarn.is_some());
        assert!(corrupt.load_failed_corrupt);
        assert!(append_suffix(&path, ".corrupt.bak").is_file());
        assert!(corrupt.save_to_path(&path).is_err());

        let mut recovered = corrupt;
        recovered.reset_all_and_unlock();
        assert!(recovered.save_to_path(&path).is_ok());
    }
}
