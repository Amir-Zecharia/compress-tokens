# compress-tokens

An [MCP](https://modelcontextprotocol.io) server that compresses text by removing low-information tokens using **local** LLM surprisal scoring via [candle](https://github.com/huggingface/candle). No API keys. No cloud. Everything runs on your machine.

## How it works

Each token in the input is scored by its **surprisal** — how unexpected it is given all preceding tokens, computed by a local quantized LLM. Tokens with low surprisal (predictable filler) are dropped; tokens with high surprisal (informative content) are kept. The remaining tokens are decoded back to text.

## Tools

| Tool | Description |
|---|---|
| `compress_text` | Compress with explicit `keep_ratio` (fraction of tokens to keep, default `0.7`) |
| `compress_text_auto` | Compress with automatic keep ratio via elbow detection on the surprisal curve |

## Installation

### Prerequisites

- Rust toolchain (`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`)
- [Claude Code](https://claude.ai/code)

### Build

```bash
git clone https://github.com/your-username/compress-tokens
cd compress-tokens
cargo build --release
```

On macOS, enable Metal GPU acceleration:

```bash
cargo build --release --features metal
```

### Register with Claude Code

```bash
claude mcp add compress-tokens ./target/release/compress-tokens --scope user
```

The server will download the default model (~700MB) on first startup and cache it locally. Subsequent starts load from cache.

## Configuration

### Use a different model

Via env vars in `~/.claude/settings.json`:

```json
{
  "env": {
    "COMPRESS_MODEL_REPO": "bartowski/Llama-3.2-3B-Instruct-GGUF",
    "COMPRESS_MODEL_FILE": "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
  }
}
```

### Use a local GGUF file (no download)

Pass `--model` when registering:

```bash
claude mcp add compress-tokens \
  "./target/release/compress-tokens --model /path/to/model.gguf" \
  --scope user
```

### Recommended models

| Model | Size | Quality | Notes |
|---|---|---|---|
| SmolLM2-360M-Instruct-Q4_K_M | ~250MB | Good | Fastest, lowest RAM |
| **Llama-3.2-1B-Instruct-Q4_K_M** | ~700MB | **Better** | **Default** |
| Llama-3.2-3B-Instruct-Q4_K_M | ~2GB | Best | Highest quality scoring |

## Usage

Once registered, Claude Code can call the tools automatically. You can also ask Claude directly:

> *"Compress this with compress_text at keep_ratio 0.6: [your text]"*

> *"Use compress_text_auto on this document: [text]"*

### `compress_text`

```json
{
  "text": "The quick brown fox jumps over the lazy dog near the riverbank.",
  "keep_ratio": 0.6
}
```

### `compress_text_auto`

```json
{
  "text": "The quick brown fox jumps over the lazy dog near the riverbank."
}
```

The auto variant picks the `keep_ratio` that best matches the natural information density of the input — useful when you don't know how compressible the text is in advance.

## Architecture

- **Zero cold-start**: model loads once at server startup, stays in memory
- **stdout discipline**: only valid JSON-RPC 2.0 ever written to stdout; all logging goes to stderr
- **No external APIs**: all inference runs locally via candle (CPU or Metal)
- **Protocol**: MCP 2024-11-05 over stdio

## License

MIT
