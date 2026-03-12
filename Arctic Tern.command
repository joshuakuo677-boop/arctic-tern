#!/bin/zsh

set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

cd "$ROOT_DIR"

echo "Launching Arctic Tern..."
echo

if [[ ! -f "$ROOT_DIR/backend/.env" ]]; then
  echo "缺少 backend/.env"
  echo "请先配置后端环境变量。"
  echo
  read -r "?按回车键关闭..."
  exit 1
fi

if [[ ! -f "$ROOT_DIR/frontend/.env.local" ]]; then
  echo "缺少 frontend/.env.local"
  echo "请先配置前端环境变量。"
  echo
  read -r "?按回车键关闭..."
  exit 1
fi

if [[ ! -x "$ROOT_DIR/backend/.venv/bin/python" ]]; then
  echo "缺少 backend/.venv/bin/python"
  echo "请先执行："
  echo "cd \"$ROOT_DIR/backend\""
  echo "python3 -m venv .venv"
  echo "source .venv/bin/activate"
  echo "pip install -r requirements.txt"
  echo
  read -r "?按回车键关闭..."
  exit 1
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "未找到 npm，请先安装 Node.js。"
  echo
  read -r "?按回车键关闭..."
  exit 1
fi

./scripts/dev.sh
