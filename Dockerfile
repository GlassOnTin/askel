# Multi-stage zero-CUDA pure-Rust image for Crucible Studio & MCP runtime.
# Works on any x86_64/arm64 laptop, VPS, Fly.io, or Railway with --upstream-url or a mounted GGUF.

FROM rust:1.85-bookworm AS builder
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY host/ host/
COPY bindgen/ bindgen/
COPY crucible/ crucible/
COPY forge/ forge/
RUN cargo build --release -p crucible-runtime

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /src/target/release/crucible-runtime /usr/local/bin/crucible-runtime
COPY artifacts/kv-stats.wasm /app/artifacts/kv-stats.wasm
COPY artifacts/statement-parse.wasm /app/artifacts/statement-parse.wasm
EXPOSE 18790
ENTRYPOINT ["crucible-runtime", "serve", "--bind", "0.0.0.0:18790"]
