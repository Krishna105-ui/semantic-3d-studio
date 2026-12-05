// hide the console window in release builds
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    semantic_3d_studio_lib::run();
}
