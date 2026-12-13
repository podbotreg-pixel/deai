#!/usr/bin/env bash
# DI-NET quickstart: одной командой собрать webchat и открыть «второй мозг».
#
#   ./quickstart.sh
#   ./quickstart.sh --port 18080 --dir ./dinet-data --no-open
#   ./quickstart.sh --model ~/models/qwen2.5-0.5b.gguf   # свободные ответы llama.cpp
#
# Приватность: сервер слушает ТОЛЬКО 127.0.0.1; документы, чат и память
# остаются в <dir> (права 700). Сеть роя включена по умолчанию;
# --offline выключает её полностью (--no-p2p/--no-net — по отдельности).
set -euo pipefail

PORT=8080
DIR="${DINET_DATA:-${XDG_DATA_HOME:-$HOME/.local/share}/dinet}"
OPEN=1
RELEASE=0
MODEL=""
OFFLINE=0

usage() {
  cat <<'EOF'
DI-NET quickstart — локальный «второй мозг» в браузере.

  --port N        порт localhost (по умолчанию 8080)
  --dir PATH      каталог памяти (по умолчанию ~/.local/share/dinet)
  --model PATH    GGUF-модель llama.cpp (сборка с --features llama)
  --offline       не поднимать сеть роя (только локально)
  --release       собрать оптимизированный бинарник (дольше первый раз)
  --no-open       не открывать браузер
  -h, --help      эта справка

После запуска: откройте http://localhost:<port> и нажмите «Попробовать демо».
Сеть роя включена по умолчанию; --offline оставляет всё на устройстве.
Ctrl+C останавливает сервер; данные остаются в <dir>.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="${2:?--port требует число}"; shift 2 ;;
    --dir) DIR="${2:?--dir требует путь}"; shift 2 ;;
    --model) MODEL="${2:?--model требует путь}"; shift 2 ;;
    --offline) OFFLINE=1; shift ;;
    --no-open) OPEN=0; shift ;;
    --release) RELEASE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "неизвестный аргумент: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$PORT" in
  ''|*[!0-9]*) echo "порт должен быть числом: $PORT" >&2; exit 2 ;;
esac

export PATH="$HOME/.cargo/bin:$PATH"
command -v cargo >/dev/null 2>&1 || {
  echo "нужен Rust/cargo: https://rustup.rs" >&2
  exit 1
}
if [ -n "$MODEL" ] && [ ! -f "$MODEL" ]; then
  echo "нет файла модели: $MODEL" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Сеть — часть клиента: собираем p2p всегда, чтобы «просто запустить»
# означало живой узел (--offline оставляет всё локально).
FEATURES=p2p
if [ -n "$MODEL" ]; then
  FEATURES=llama,p2p
fi
BUILD=(build -p dinet-client --bin webchat --features "$FEATURES")
if [ "$RELEASE" = 1 ]; then
  BUILD+=(--release)
  BIN="$ROOT/target/release/webchat"
else
  BIN="$ROOT/target/debug/webchat"
fi

echo "DI-NET: собираю webchat (первый раз — самый долгий шаг)…"
cargo "${BUILD[@]}"

mkdir -p "$DIR"
chmod 700 "$DIR" 2>/dev/null || true

URL="http://localhost:$PORT"
echo "DI-NET: память в $DIR (права 700; сеть: $([ "$OFFLINE" = 1 ] && echo выкл || echo ВКЛ))"
echo "DI-NET: откройте $URL и нажмите «Попробовать демо»"
if [ "$OPEN" = 1 ]; then
  (
    sleep 1
    if command -v xdg-open >/dev/null 2>&1; then
      xdg-open "$URL" >/dev/null 2>&1 || true
    elif command -v open >/dev/null 2>&1; then
      open "$URL" >/dev/null 2>&1 || true
    fi
  ) &
fi

RUN=("$DIR/mem" --port "$PORT")
if [ -n "$MODEL" ]; then
  RUN+=(--model "$MODEL")
fi
if [ "$OFFLINE" = 1 ]; then
  RUN+=(--offline)
fi
exec "$BIN" "${RUN[@]}"
