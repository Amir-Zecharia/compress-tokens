use flate2::write::GzEncoder;
use flate2::Compression;
use sha2::{Digest, Sha256};
use std::io::Write;

/// Expected SHA-256 of src/tokenizer.json.
/// Update this value whenever the tokenizer is intentionally changed:
///   shasum -a 256 src/tokenizer.json
const TOKENIZER_SHA256: &str = "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b";

fn main() {
    let raw = std::fs::read("src/tokenizer.json").expect("src/tokenizer.json not found");

    // Verify integrity before embedding.
    let hash = format!("{:x}", Sha256::digest(&raw));
    assert!(
        hash == TOKENIZER_SHA256,
        "src/tokenizer.json SHA-256 mismatch!\n  expected: {}\n  got:      {}\n\
         If this is an intentional update, recalculate the hash with:\n\
           shasum -a 256 src/tokenizer.json\n\
         and update TOKENIZER_SHA256 in build.rs.",
        TOKENIZER_SHA256,
        hash
    );

    let out_dir = std::env::var("OUT_DIR").unwrap();
    let dest = std::path::Path::new(&out_dir).join("tokenizer.json.gz");

    let file = std::fs::File::create(&dest).expect("Failed to create compressed tokenizer");
    let mut encoder = GzEncoder::new(file, Compression::best());
    encoder
        .write_all(&raw)
        .expect("Failed to write compressed tokenizer");
    encoder.finish().expect("Failed to finish gzip encoding");

    println!("cargo:rerun-if-changed=src/tokenizer.json");
}
