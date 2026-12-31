# Builds the benchmark adapter for slm-engine from the worktree; the harness runs the result under the pod's limits.
# The registry and target directories are cache mounts, so a rebuild after an engine change compiles only what changed.
# syntax=docker/dockerfile:1
FROM rust:1.98.1-slim-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/benchmark/server/target \
    cd benchmark/server && cargo build --release && cp target/release/slm-bench-server /usr/local/bin/

FROM debian:bookworm-slim
COPY --from=build /usr/local/bin/slm-bench-server /usr/local/bin/slm-bench-server
ENTRYPOINT ["slm-bench-server"]
