#![forbid(unsafe_code)]

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = mnema::server::run_serve_binary(&args);
    if code != 0 {
        std::process::exit(code);
    }
}
