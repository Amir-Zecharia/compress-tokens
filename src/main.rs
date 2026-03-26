mod compress;
mod model;

use anyhow::Result;
use candle_core::Device;
use candle_transformers::models::quantized_llama::ModelWeights;
use clap::Parser;
use serde_json::{json, Value};
use std::io::{self, Write};
use std::time::Duration;
use tokenizers::Tokenizer;
use tokio::io::{AsyncBufReadExt, BufReader as TokioBufReader};

/// Maximum bytes accepted for inline text inputs (1 MB).
const MAX_TEXT_BYTES: usize = 1024 * 1024;

/// Maximum bytes for a single stdin line (10 MB).
const MAX_LINE_BYTES: usize = 10 * 1024 * 1024;

/// Trusted HuggingFace repo IDs. COMPRESS_MODEL_REPO must be one of these.
const TRUSTED_REPOS: &[&str] = &[
    "HuggingFaceTB/smollm2-360M-instruct-GGUF",
    "bartowski/Llama-3.2-1B-Instruct-GGUF",
    "bartowski/Llama-3.2-3B-Instruct-GGUF",
];

/// Named model presets. Each maps to a HuggingFace repo + filename.
#[derive(clap::ValueEnum, Clone, Debug)]
enum ModelPreset {
    /// ~250MB — fastest startup, lowest RAM (SmolLM2-360M)
    Smollm,
    /// ~700MB — default, good balance of speed and quality (Llama-3.2-1B)
    Llama1b,
    /// ~2GB — best scoring quality (Llama-3.2-3B)
    Llama3b,
}

impl ModelPreset {
    fn repo_and_file(&self) -> (&'static str, &'static str) {
        match self {
            ModelPreset::Smollm => (
                "HuggingFaceTB/smollm2-360M-instruct-GGUF",
                "smollm2-360m-instruct-q4_k_m.gguf",
            ),
            ModelPreset::Llama1b => (
                "bartowski/Llama-3.2-1B-Instruct-GGUF",
                "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            ),
            ModelPreset::Llama3b => (
                "bartowski/Llama-3.2-3B-Instruct-GGUF",
                "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            ),
        }
    }
}

#[derive(Parser)]
#[command(
    name = "compress-tokens",
    about = "MCP server: compress text via local LLM surprisal scoring",
    long_about = "Runs as a background MCP server (JSON-RPC 2.0 over stdin/stdout).\n\
                  Loads the model once at startup; all requests are served in-process.\n\n\
                  Model selection priority:\n\
                  1. --model <path>  (local GGUF file, skips download)\n\
                  2. COMPRESS_MODEL_REPO / COMPRESS_MODEL_FILE env vars\n\
                  3. --preset <name> (default: llama1b)\n\
                  4. Default: bartowski/Llama-3.2-1B-Instruct-GGUF"
)]
struct Cli {
    /// Path to a local GGUF model file. Skips HuggingFace download entirely.
    #[arg(long, value_name = "PATH")]
    model: Option<std::path::PathBuf>,

    /// Named model preset. Ignored if --model is set.
    /// Overridden by COMPRESS_MODEL_REPO / COMPRESS_MODEL_FILE env vars.
    #[arg(long, value_name = "PRESET", default_value = "llama1b")]
    preset: ModelPreset,

    /// Exit after this many seconds of inactivity (0 = never)
    #[arg(long, value_name = "SECONDS", default_value = "60")]
    idle_timeout: u64,

    /// Disable the compress_file tool entirely (no filesystem access)
    #[arg(long, default_value = "false")]
    no_file_access: bool,
}

struct ServerState {
    weights: ModelWeights,
    tokenizer: Tokenizer,
    device: Device,
    no_file_access: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    eprintln!("[compress-tokens] Starting up...");
    let start = std::time::Instant::now();

    let model_path = if let Some(local) = cli.model {
        eprintln!("[compress-tokens] Using local model: {}", local.display());
        local
    } else {
        let (default_repo, default_file) = cli.preset.repo_and_file();
        let repo =
            std::env::var("COMPRESS_MODEL_REPO").unwrap_or_else(|_| default_repo.to_string());
        let file =
            std::env::var("COMPRESS_MODEL_FILE").unwrap_or_else(|_| default_file.to_string());
        // Validate repo against allowlist to prevent SSRF / model substitution attacks.
        if !TRUSTED_REPOS.contains(&repo.as_str()) {
            anyhow::bail!(
                "COMPRESS_MODEL_REPO '{}' is not in the trusted repo allowlist. \
                 Allowed: {:?}",
                repo,
                TRUSTED_REPOS
            );
        }
        eprintln!("[compress-tokens] Loading model {}/{} ...", repo, file);
        model::download_model(&repo, &file).await?
    };

    let device = model::select_device();
    let weights = model::load_model_weights(&model_path, &device)?;
    let tokenizer = model::load_tokenizer(&model_path)?;

    eprintln!(
        "[compress-tokens] Ready in {:.1}s. Listening on stdin.",
        start.elapsed().as_secs_f32()
    );

    let mut state = ServerState {
        weights,
        tokenizer,
        device,
        no_file_access: cli.no_file_access,
    };

    let idle_timeout = cli.idle_timeout;
    let stdout = io::stdout();
    let stdin = tokio::io::stdin();
    let reader = TokioBufReader::new(stdin);
    let mut lines = reader.lines();
    let mut last_activity = std::time::Instant::now();

    loop {
        let line: String = if idle_timeout > 0 {
            let elapsed = last_activity.elapsed();
            let idle_dur = Duration::from_secs(idle_timeout);
            if elapsed >= idle_dur {
                eprintln!(
                    "[compress-tokens] Idle timeout ({}s), shutting down.",
                    idle_timeout
                );
                break;
            }
            let remaining = idle_dur - elapsed;
            match tokio::time::timeout(remaining, lines.next_line()).await {
                Err(_) => {
                    eprintln!(
                        "[compress-tokens] Idle timeout ({}s), shutting down.",
                        idle_timeout
                    );
                    break;
                }
                Ok(Ok(None)) => break,
                Ok(Err(_)) => break,
                Ok(Ok(Some(l))) => l,
            }
        } else {
            match lines.next_line().await {
                Ok(None) => break,
                Err(_) => break,
                Ok(Some(l)) => l,
            }
        };
        // Reject oversized lines before JSON parsing to prevent OOM.
        if line.len() > MAX_LINE_BYTES {
            eprintln!(
                "[compress-tokens] Oversized input line ({} bytes), rejecting.",
                line.len()
            );
            let resp = json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32700, "message": "Input line too large" }
            });
            let mut out = stdout.lock();
            writeln!(out, "{}", resp)?;
            out.flush()?;
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[compress-tokens] JSON parse error: {}", e);
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": "Parse error" }
                });
                let mut out = stdout.lock();
                writeln!(out, "{}", resp)?;
                out.flush()?;
                continue;
            }
        };

        // Validate id is string, number, or null — reject oversized/nested values.
        let raw_id = req.get("id").cloned().unwrap_or(Value::Null);
        let id = match &raw_id {
            Value::Null | Value::Number(_) => raw_id,
            Value::String(s) if s.len() <= 256 => raw_id,
            Value::String(_) => Value::Null,
            _ => Value::Null,
        };
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");

        // Notifications — no response needed, and do NOT reset the idle clock
        if method.starts_with("notifications/") {
            continue;
        }

        // Reset idle clock only on real requests
        last_activity = std::time::Instant::now();

        let resp = match method {
            "initialize" => {
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": { "tools": {} },
                        "serverInfo": { "name": "compress-tokens", "version": "0.1.0" }
                    }
                })
            }
            "tools/list" => {
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "tools": [
                            {
                                "name": "compress_text",
                                "description": "Compress text by removing low-information tokens using local LLM surprisal scoring. You control the compression level via keep_ratio.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "text": {
                                            "type": "string",
                                            "description": "Text to compress"
                                        },
                                        "keep_ratio": {
                                            "type": "number",
                                            "description": "Fraction of tokens to keep (0.0–1.0). Default: 0.7",
                                            "default": 0.7
                                        }
                                    },
                                    "required": ["text"]
                                }
                            },
                            {
                                "name": "compress_text_auto",
                                "description": "Compress text using automatic keep_ratio detection via elbow analysis of the surprisal curve. The model decides the optimal compression level for each input — useful when you don't know how compressible the text is.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "text": {
                                            "type": "string",
                                            "description": "Text to compress"
                                        }
                                    },
                                    "required": ["text"]
                                }
                            },
                            {
                                "name": "compress_file",
                                "description": "Read a file, compress it by removing low-information tokens, and return the compressed text directly for use as context. Large files are processed in 2048-token chunks. Optionally saves to disk if output_path is provided. Rejects non-UTF-8 files.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "path": {
                                            "type": "string",
                                            "description": "Path to the input text file"
                                        },
                                        "output_path": {
                                            "type": "string",
                                            "description": "Optional: save compressed output to this path"
                                        },
                                        "keep_ratio": {
                                            "type": "number",
                                            "description": "Fraction of tokens to keep (0.0–1.0). Omit to use automatic elbow detection."
                                        }
                                    },
                                    "required": ["path"]
                                }
                            }
                        ]
                    }
                })
            }
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(json!({}));
                let tool_name = params.get("name").and_then(|n| n.as_str()).unwrap_or("");
                let arguments = params.get("arguments").cloned().unwrap_or(json!({}));
                let text = arguments.get("text").and_then(|t| t.as_str()).unwrap_or("");

                match tool_name {
                    "compress_text" => {
                        let keep_ratio_raw = arguments
                            .get("keep_ratio")
                            .and_then(|k| k.as_f64())
                            .unwrap_or(0.7);
                        if text.len() > MAX_TEXT_BYTES {
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "content": [{ "type": "text", "text": format!("Error: text exceeds maximum size ({} bytes)", MAX_TEXT_BYTES) }],
                                    "isError": true
                                }
                            })
                        } else if !keep_ratio_raw.is_finite()
                            || !(0.0..=1.0).contains(&keep_ratio_raw)
                        {
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "content": [{ "type": "text", "text": "Error: keep_ratio must be a finite number in [0.0, 1.0]" }],
                                    "isError": true
                                }
                            })
                        } else {
                            let keep_ratio = keep_ratio_raw as f32;
                            match run_compress(&mut state, text, keep_ratio) {
                                Ok((compressed, actual_ratio)) => {
                                    eprintln!(
                                    "[compress-tokens] compress_text: {} -> {} chars (keep_ratio={:.2}, actual={:.2})",
                                    text.len(), compressed.len(), keep_ratio, actual_ratio
                                );
                                    json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "result": {
                                            "content": [{ "type": "text", "text": compressed }],
                                            "isError": false
                                        }
                                    })
                                }
                                Err(e) => {
                                    eprintln!("[compress-tokens] Error: {}", e);
                                    json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "result": {
                                            "content": [{ "type": "text", "text": format!("Error: {}", e) }],
                                            "isError": true
                                        }
                                    })
                                }
                            }
                        } // end else (valid keep_ratio)
                    }
                    "compress_text_auto" => {
                        if text.len() > MAX_TEXT_BYTES {
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "content": [{ "type": "text", "text": format!("Error: text exceeds maximum size ({} bytes)", MAX_TEXT_BYTES) }],
                                    "isError": true
                                }
                            })
                        } else {
                            match run_compress_auto(&mut state, text) {
                                Ok((compressed, actual_ratio)) => {
                                    eprintln!(
                                    "[compress-tokens] compress_text_auto: {} -> {} chars (elbow ratio={:.2})",
                                    text.len(), compressed.len(), actual_ratio
                                );
                                    json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "result": {
                                            "content": [{ "type": "text", "text": compressed }],
                                            "isError": false
                                        }
                                    })
                                }
                                Err(e) => {
                                    eprintln!("[compress-tokens] Error: {}", e);
                                    json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "result": {
                                            "content": [{ "type": "text", "text": format!("Error: {}", e) }],
                                            "isError": true
                                        }
                                    })
                                }
                            }
                        } // end else (valid text size)
                    }
                    "compress_file" => {
                        let path = arguments.get("path").and_then(|p| p.as_str()).unwrap_or("");
                        let output_path = arguments.get("output_path").and_then(|p| p.as_str());
                        let keep_ratio_opt = arguments.get("keep_ratio").and_then(|k| k.as_f64());
                        let invalid_kr = keep_ratio_opt
                            .map(|kr| !kr.is_finite() || !(0.0..=1.0).contains(&kr))
                            .unwrap_or(false);
                        if state.no_file_access {
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "content": [{ "type": "text", "text": "Error: file access is disabled (--no-file-access)" }],
                                    "isError": true
                                }
                            })
                        } else if invalid_kr {
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "content": [{ "type": "text", "text": "Error: keep_ratio must be a finite number in [0.0, 1.0]" }],
                                    "isError": true
                                }
                            })
                        } else {
                            let keep_ratio = keep_ratio_opt.map(|k| k as f32);
                            match run_compress_file(&mut state, path, output_path, keep_ratio) {
                                Ok((compressed, saved_to, original_chars, actual_ratio)) => {
                                    eprintln!(
                                    "[compress-tokens] compress_file: {} ({} -> {} chars, ratio={:.2}){}",
                                    path, original_chars, compressed.len(), actual_ratio,
                                    saved_to.as_deref().map(|p| format!(", saved to {}", p)).unwrap_or_default()
                                );
                                    json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "result": {
                                            "content": [{ "type": "text", "text": compressed }],
                                            "isError": false
                                        }
                                    })
                                }
                                Err(e) => {
                                    eprintln!("[compress-tokens] Error: {}", e);
                                    json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "result": {
                                            "content": [{ "type": "text", "text": format!("Error: {}", e) }],
                                            "isError": true
                                        }
                                    })
                                }
                            }
                        } // end else (file access allowed, valid keep_ratio)
                    }
                    _ => {
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": -32601, "message": format!("Unknown tool: {}", tool_name) }
                        })
                    }
                }
            }
            _ => {
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32601, "message": format!("Method not found: {}", method) }
                })
            }
        };

        let mut out = stdout.lock();
        writeln!(out, "{}", resp)?;
        out.flush()?;
    } // end loop

    Ok(())
}

fn tokenize_and_score(state: &mut ServerState, text: &str) -> Result<(Vec<u32>, Vec<f32>)> {
    let encoding = state
        .tokenizer
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;
    let token_ids: Vec<u32> = encoding.get_ids().to_vec();
    let surprisals = compress::compute_surprisals(&mut state.weights, &token_ids, &state.device)?;
    Ok((token_ids, surprisals))
}

fn decode_kept(state: &mut ServerState, token_ids: &[u32], kept: Vec<usize>) -> Result<String> {
    let kept_ids: Vec<u32> = kept.iter().map(|&i| token_ids[i]).collect();
    state
        .tokenizer
        .decode(&kept_ids, true)
        .map_err(|e| anyhow::anyhow!("Decoding failed: {}", e))
}

/// Compress with an explicit keep_ratio. Returns (compressed_text, actual_ratio).
fn run_compress(state: &mut ServerState, text: &str, keep_ratio: f32) -> Result<(String, f32)> {
    if text.is_empty() {
        return Ok((String::new(), 1.0));
    }
    let (token_ids, surprisals) = tokenize_and_score(state, text)?;
    if token_ids.is_empty() {
        return Ok((String::new(), 1.0));
    }
    let kept = compress::select_tokens(&surprisals, keep_ratio);
    let actual_ratio = kept.len() as f32 / token_ids.len() as f32;
    let output = decode_kept(state, &token_ids, kept)?;
    Ok((output, actual_ratio))
}

/// Compress using elbow detection to auto-select keep_ratio. Returns (compressed_text, ratio_used).
fn run_compress_auto(state: &mut ServerState, text: &str) -> Result<(String, f32)> {
    if text.is_empty() {
        return Ok((String::new(), 1.0));
    }
    let (token_ids, surprisals) = tokenize_and_score(state, text)?;
    if token_ids.is_empty() {
        return Ok((String::new(), 1.0));
    }
    let ratio = compress::elbow_keep_ratio(&surprisals);
    let kept = compress::select_tokens(&surprisals, ratio);
    let output = decode_kept(state, &token_ids, kept)?;
    Ok((output, ratio))
}

const CHUNK_TOKENS: usize = 2048;

/// Compress a file in chunks. Returns (compressed_text, saved_to_path, original_chars, avg_ratio).
/// The compressed text is always returned. It is also saved to disk if output_path is provided.
fn run_compress_file(
    state: &mut ServerState,
    path: &str,
    output_path: Option<&str>,
    keep_ratio: Option<f32>,
) -> Result<(String, Option<String>, usize, f32)> {
    if path.is_empty() {
        anyhow::bail!("path must not be empty");
    }

    // Canonicalize path and reject anything that looks like path traversal.
    // We don't restrict to a specific directory (no --allowed-dirs yet), but we
    // reject paths containing null bytes or non-printable characters which
    // indicate injection attempts.
    if path.contains('\0') || path.bytes().any(|b| b < 0x20 && b != b'\t') {
        anyhow::bail!("path contains invalid characters");
    }
    let canonical_path = std::fs::canonicalize(path)
        .map_err(|e| anyhow::anyhow!("Cannot resolve path '{}': {}", path, e))?;

    let content = std::fs::read(&canonical_path)
        .map_err(|e| anyhow::anyhow!("Cannot read file '{}': {}", canonical_path.display(), e))?;
    let text = String::from_utf8(content).map_err(|_| {
        anyhow::anyhow!(
            "File '{}' is not valid UTF-8 — only text files are supported",
            path
        )
    })?;

    let original_chars = text.len();

    // Tokenize the whole text, then chunk by token count
    let encoding = state
        .tokenizer
        .encode(text.as_str(), false)
        .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;
    let all_token_ids: Vec<u32> = encoding.get_ids().to_vec();

    if all_token_ids.is_empty() {
        if let Some(p) = output_path {
            std::fs::write(p, "").map_err(|e| anyhow::anyhow!("Cannot write '{}': {}", p, e))?;
        }
        return Ok((
            String::new(),
            output_path.map(str::to_string),
            original_chars,
            1.0,
        ));
    }

    let mut compressed_parts: Vec<String> = Vec::new();
    let mut total_kept = 0usize;
    let mut total_tokens = 0usize;

    for chunk in all_token_ids.chunks(CHUNK_TOKENS) {
        let surprisals = compress::compute_surprisals(&mut state.weights, chunk, &state.device)?;

        let ratio = keep_ratio.unwrap_or_else(|| compress::elbow_keep_ratio(&surprisals));
        let kept_indices = compress::select_tokens(&surprisals, ratio);

        total_kept += kept_indices.len();
        total_tokens += chunk.len();

        let kept_ids: Vec<u32> = kept_indices.iter().map(|&i| chunk[i]).collect();
        let part = state
            .tokenizer
            .decode(&kept_ids, true)
            .map_err(|e| anyhow::anyhow!("Decoding failed: {}", e))?;
        compressed_parts.push(part);
    }

    let compressed = compressed_parts.join("");
    let avg_ratio = total_kept as f32 / total_tokens as f32;

    if let Some(p) = output_path {
        if p.contains('\0') || p.bytes().any(|b| b < 0x20 && b != b'\t') {
            anyhow::bail!("output_path contains invalid characters");
        }
        std::fs::write(p, &compressed)
            .map_err(|e| anyhow::anyhow!("Cannot write '{}': {}", p, e))?;
    }

    Ok((
        compressed,
        output_path.map(str::to_string),
        original_chars,
        avg_ratio,
    ))
}
