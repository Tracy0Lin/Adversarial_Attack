#!/usr/bin/env bash
set -euo pipefail

WEB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${WEB_ENV_FILE:-${WEB_DIR}/.env}"

if [[ -f "$ENV_FILE" ]]; then
  # .env is a shell-compatible, user-maintained deployment config.
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

export ATTACKVLM_RESULTS="${ATTACKVLM_RESULTS:-${WEB_DIR}/attackvlm_results}"
if [[ -z "${WEB_PYTHON:-}" ]]; then
  if [[ -x "${WEB_DIR}/../.venv/bin/python" ]]; then
    WEB_PYTHON="${WEB_DIR}/../.venv/bin/python"
  else
    WEB_PYTHON="${WEB_DIR}/.venv/bin/python"
  fi
fi

if [[ ! -x "$WEB_PYTHON" ]]; then
  echo "找不到可執行的網站 Python：$WEB_PYTHON" >&2
  echo "請在 ${ENV_FILE} 設定 WEB_PYTHON，或建立 ${WEB_DIR}/.venv。" >&2
  exit 1
fi

cd "$WEB_DIR"
exec "$WEB_PYTHON" app.py
