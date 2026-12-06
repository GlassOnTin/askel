//! Primary `askel` CLI binary entry point.

#[allow(dead_code)]
#[path = "crucible_main.rs"]
mod cli;

fn main() {
    if let Err(e) = cli::run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
