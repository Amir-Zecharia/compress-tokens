mod compress;
mod model;

use anyhow::Result;
use candle_core::Device;
use candle_transformers::models::quantized_llama::ModelWeights;
use clap::Parser;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(
    name = "compress-tokens",
    about = "MCP server: compress text via local LLM surprisal scoring",
    long_about = "Runs as a background MCP server (JSON-RPC 2.0 over stdin/stdout).\n\
                  Loads the model once at startup; all requests are served in-process.\n\n\
                  Model selection priority:\n\
                  1. --model <path>  (local GGUF file, skips download)\n\
                  2. COMPRESS_MODEL_REPO / COMPRESS_MODEL_FILE env vars\n\
                  3. Default: bartowski/Llama-3.2-1B-Instruct-GGUF"
)]
struct Cli {
    /// Path to a local GGUF model file. Skips HuggingFace download entirely.
    #[arg(long, value_name = "PATH")]
    model: Option<std::path::PathBuf>,
}

struct ServerState {
    weights: ModelWeights,
    tokenizer: Tokenizer,
    device: Device,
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
        let repo = std::env::var("COMPRESS_MODEL_REPO")
            .unwrap_or_else(|_| "bartowski/Llama-3.2-1B-Instruct-GGUF".to_string());
        let file = std::env::var("COMPRESS_MODEL_FILE")
            .unwrap_or_else(|_| "Llama-3.2-1B-Instruct-Q4_K_M.gguf".to_string());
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

    let mut state = ServerState { weights, tokenizer, device };

    let stdin = io::stdin();
    let stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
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

        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");

        // Notifications — no response needed
        if method.starts_with("notifications/") {
            continue;
        }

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
                        let keep_ratio = arguments
                            .get("keep_ratio")
                            .and_then(|k| k.as_f64())
                            .unwrap_or(0.7) as f32;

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
                    }
                    "compress_text_auto" => {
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
    }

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
