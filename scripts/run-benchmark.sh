#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-$ROOT/config/config.development.yaml}"

cd "$ROOT"
cargo run --release -- --config "$CONFIG"
