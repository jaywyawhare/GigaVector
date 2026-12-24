#!/usr/bin/env bash
# Start gvserver on a scratch database and run the JS, Python and Rust client suites against it.
set -euo pipefail

server=${1:-build/gvserver}
port=${GV_TEST_PORT:-18080}
key=client-test-key
dir=$(mktemp -d "${TMPDIR:-/tmp}/gv_clients.XXXXXX")

GV_DATA_DIR="$dir" GV_DIMENSION=4 GV_INDEX=flat GV_PORT="$port" GV_BIND=127.0.0.1 \
  GV_API_KEY="$key" "$server" > "$dir/log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; rm -rf "$dir"' EXIT

for _ in $(seq 50); do
  curl -sf "http://127.0.0.1:$port/health" > /dev/null && break
  kill -0 "$pid" 2>/dev/null || { cat "$dir/log"; exit 1; }
  sleep 0.2
done
curl -sf "http://127.0.0.1:$port/health" > /dev/null || { cat "$dir/log"; exit 1; }

export GV_URL="http://127.0.0.1:$port" GV_API_KEY="$key"
(cd clients/js && node --test)
(cd clients/python && python3 -m unittest)
(cd clients/rust && cargo build && cargo clippy --all-targets -- -D warnings && cargo test)
