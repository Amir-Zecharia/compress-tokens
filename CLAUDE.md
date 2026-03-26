# compress-tokens

Rust MCP server for text compression using local LLM surprisal scoring. Tokens with low surprisal (predictable) are candidates for removal; the server exposes MCP tools to compress and reconstruct text.

## Build Commands

```bash
cargo build --release      # production build
cargo test                 # run all tests
cargo clippy -- -D warnings  # lint (warnings are errors)
cargo fmt                  # format code
```

CI runs on push/PR to main via GitHub Actions and enforces all of the above.

## Architecture

Three source files plus a build script:

- `src/main.rs` — MCP server entry point, JSON-RPC dispatch
- `src/compress.rs` — compression logic, surprisal scoring
- `src/model.rs` — local LLM interface
- `build.rs` — build-time configuration

### stdout discipline

The MCP protocol uses stdout for JSON-RPC messages. Nothing else may be written to stdout. All logging, debug output, and diagnostics must go to stderr. Violating this will break the MCP client.

## Babysitter Instructions

To run a semi-autonomous babysitter session for this project:

1. Start from the repo root: `/Users/amir/compress-tokens`
2. Before making changes, run `cargo clippy -- -D warnings` and `cargo test` to establish a clean baseline.
3. Work in small increments; after each logical change run the full check suite (`cargo fmt && cargo clippy -- -D warnings && cargo test`).
4. Never write to stdout from application code — use `eprintln!` / `tracing` targeting stderr.
5. Do not add Co-Authored-By Claude lines to commits.
6. Before pushing or marking a task done, perform a release-hygiene audit: remove dead code, verify no generated artifacts are committed, and confirm all documentation matches the implementation.
