#!/usr/bin/env bash
# All tests in one command: synthetic data only, no network, no API key, no real recordings.
# 全部测试：scripts/test.sh（浏览器测试用本机 Chrome；没有 Chrome 或 playwright 时自动跳过）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
step() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }

step "pytest (tests/)"
uv run --frozen --group browser --extra llm pytest

step "command line entry point"
uv run --frozen idgold --help >/dev/null

step "privacy check (git-tracked files)"
uv run --frozen python scripts/check_privacy.py

printf '\n\033[1;32mall passed\033[0m\n'
