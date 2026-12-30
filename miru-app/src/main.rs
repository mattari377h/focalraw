mod app;
mod bridge;
mod culler;
mod i18n;
mod keymap;
mod mcp;
mod updater;
mod widgets;

use app::MiruPhotoApp;
use std::path::PathBuf;

fn load_window_icon() -> Option<egui::IconData> {
    let bytes = include_bytes!("../../packaging/icons/focalraw_256.png");
    let img = image::load_from_memory(bytes).ok()?.into_rgba8();
    let (width, height) = img.dimensions();
    Some(egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    })
}

fn main() -> eframe::Result<()> {
    let mut username = "default".to_string();
    let mut lang_override: Option<String> = None;
    let mut startup_paths: Vec<PathBuf> = Vec::new();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "FocalRAW v{}\n\n\
                     USAGE:\n  focalraw [OPTIONS] [FILES_OR_DIRS...]\n\n\
                     OPTIONS:\n  --user <NAME>     Set active profile name (default: default)\n  --lang <ja|en>    Set UI language override (default: saved pref / ja)\n  --mcp             Run pure-Rust stdio MCP server connecting to running FocalRAW GUI\n  -V, --version     Print version information\n  -h, --help        Print help information",
                    env!("CARGO_PKG_VERSION")
                );
                return Ok(());
            }
            "--mcp" => {
                let code = mcp::run_stdio();
                if code != 0 {
                    std::process::exit(code);
                }
                return Ok(());
            }
            "-V" | "--version" => {
                println!("focalraw {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            "--user" if i + 1 < args.len() => {
                username = args[i + 1].clone();
                i += 2;
            }
            "--lang" if i + 1 < args.len() => {
                lang_override = Some(args[i + 1].clone());
                i += 2;
            }
            other => {
                startup_paths.push(PathBuf::from(other));
                i += 1;
            }
        }
    }

    let mut viewport = egui::ViewportBuilder::default()
        .with_title(format!(
            "FocalRAW v{} - {username}",
            env!("CARGO_PKG_VERSION")
        ))
        .with_inner_size([1440.0, 920.0])
        .with_min_inner_size([960.0, 640.0]);
    if let Some(icon) = load_window_icon() {
        viewport = viewport.with_icon(std::sync::Arc::new(icon));
    }

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };

    eframe::run_native(
        "FocalRAW",
        options,
        Box::new(move |cc| {
            Ok(Box::new(MiruPhotoApp::new(
                cc,
                username,
                startup_paths,
                lang_override,
            )))
        }),
    )
}
