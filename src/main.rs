//! RustMediaGenerator: a portable desktop app for generating and editing
//! images with local AI models downloaded through the user's own Hugging Face CLI.

#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod engine;
mod hf;
mod models;
mod paths;
mod procs;
mod resolution;
mod settings;
mod theme;

use eframe::egui;

fn main() -> eframe::Result {
    let paths = paths::AppPaths::discover();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("RustMediaGenerator")
            .with_inner_size([1360.0, 880.0])
            .with_min_inner_size([960.0, 640.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "RustMediaGenerator",
        options,
        Box::new(move |cc| Ok(Box::new(app::App::new(cc, paths)))),
    )
}
