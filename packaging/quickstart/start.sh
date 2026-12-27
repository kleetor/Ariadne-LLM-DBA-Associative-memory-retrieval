#!/usr/bin/env sh
# Ariadne quickstart launcher (macOS / Linux)
# Starts the 3D panel (ariadne-api) and the MCP server (ariadne-mcp --sse).
set -eu

cd "$(dirname "$0")"

UVX_FROM="${ARIADNE_UVX_FROM:-ariadne-mcp-server}"

if ! command -v uv >/dev/null 2>&1; then
  cat <<'EOF'
[quickstart] uv not found.

Install it first:
  macOS/Linux: curl -LsSf https://astral.sh/uv/install.sh | sh
  Windows:     powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"

Then run this script again.
EOF
  exit 1
fi

if [ ! -f .env ]; then
  cp .env.example .env
  echo "[quickstart] Created .env from .env.example."
  echo "[quickstart] Fill in OPENAI_* and EMBEDDING_* keys, then run this script again."
  exit 1
fi

# Export every KEY=VALUE line from .env into the process environment.
set -a
# shellcheck disable=SC1091
. ./.env
set +a

YAML_PATH="${ARIADNE_YAML:-./data/memory_graph.yaml}"
VIZ_PORT="${ARIADNE_VIZ_PORT:-8765}"
MCP_PORT="${ARIADNE_PORT:-8766}"

mkdir -p ./data

echo "[quickstart] panel : http://127.0.0.1:${VIZ_PORT}"
echo "[quickstart] mcp   : http://127.0.0.1:${MCP_PORT}/sse"
echo "[quickstart] graph : ${YAML_PATH}"

# 递归终止进程树：uvx 是包装启动器，真正服务在其子进程中（POSIX 下用 ps 找子孙 pid）。
# 只用位置参数 $1（不落全局变量）：递归调用不会覆盖父层待杀的 pid。
kill_tree() {
  [ -n "$1" ] || return 0
  for _c in $(ps -eo pid=,ppid= 2>/dev/null | awk -v p="$1" '$2 == p {print $1}'); do
    kill_tree "$_c"
  done
  kill "$1" 2>/dev/null || true
}

API_PID=""
MCP_PID=""

cleanup() {
  kill_tree "$API_PID"
  kill_tree "$MCP_PID"
}
trap cleanup INT TERM EXIT

uvx --from "$UVX_FROM" ariadne-api --yaml "$YAML_PATH" --host 127.0.0.1 --port "$VIZ_PORT" &
API_PID=$!
uvx --from "$UVX_FROM" ariadne-mcp --yaml "$YAML_PATH" --sse --host 127.0.0.1 --port "$MCP_PORT" &
MCP_PID=$!

wait "$MCP_PID"
