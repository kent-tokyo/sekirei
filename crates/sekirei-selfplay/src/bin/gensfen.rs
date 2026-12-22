//! See [`sekirei_selfplay::gensfen`].

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    sekirei_selfplay::gensfen::run(&args);
}
