#!/usr/bin/env bash
# Сборка Debian-пакета DI-NET: webchat + OpenAI API + systemd user units.
#
#   ./packaging/debian/build.sh              # собрать бинарники и .deb
#   ./packaging/debian/build.sh --no-build   # взять готовые target/release
#
# Пакет ставит клиентов в /usr/bin, юниты в /usr/lib/systemd/user и
# примеры конфигурации в /usr/share/doc/dinet. Сеть в клиентах включена
# по умолчанию; systemd-юниты НЕ включаются автоматически.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

BUILD=1
for arg in "$@"; do
    case "$arg" in
        --no-build) BUILD=0 ;;
        -h|--help)
            sed -n '2,10p' "$0"
            exit 0
            ;;
        *)
            echo "неизвестный аргумент: $arg" >&2
            exit 2
            ;;
    esac
done

VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
[ -n "$VERSION" ] || { echo "не нашёл версию в Cargo.toml" >&2; exit 1; }
ARCH="$(dpkg --print-architecture)"
OUT="$ROOT/dist"
mkdir -p "$OUT"
STAGE="$(mktemp -d "$OUT/.stage.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

if [ "$BUILD" = 1 ]; then
    export PATH="$HOME/.cargo/bin:$PATH"
    echo "DI-NET: собираю release-бинарники (llama.cpp уже собран в target/)…"
    cargo build --release -p dinet-openai --features p2p
    cargo build --release -p dinet-client --bin webchat --features llama,p2p
fi

for bin in target/release/dinet-openai target/release/webchat; do
    [ -x "$bin" ] || { echo "нет $bin — соберите без --no-build" >&2; exit 1; }
done
mkdir -p "$OUT"

install -Dm755 target/release/dinet-openai "$STAGE/usr/bin/dinet-openai"
install -Dm755 target/release/webchat "$STAGE/usr/bin/dinet-webchat"
install -Dm755 packaging/debian/dinet "$STAGE/usr/bin/dinet"
sed -i "s/@VERSION@/$VERSION/g" "$STAGE/usr/bin/dinet"

install -Dm644 packaging/debian/dinet-webchat.service \
    "$STAGE/usr/lib/systemd/user/dinet-webchat.service"
install -Dm644 packaging/debian/dinet-openai.service \
    "$STAGE/usr/lib/systemd/user/dinet-openai.service"
install -Dm644 packaging/debian/dinet-webchat.desktop \
    "$STAGE/usr/share/applications/dinet-webchat.desktop"
install -Dm644 packaging/debian/peers.example \
    "$STAGE/usr/share/doc/dinet/peers.example"
install -Dm644 README.md "$STAGE/usr/share/doc/dinet/README.md"
install -Dm644 docs/OPENAI-API.md "$STAGE/usr/share/doc/dinet/OPENAI-API.md"
install -Dm644 docs/LLM-QUALITY.md "$STAGE/usr/share/doc/dinet/LLM-QUALITY.md"
install -Dm644 LICENSE-AGPL-3.0 "$STAGE/usr/share/doc/dinet/LICENSE-AGPL-3.0"
install -Dm644 LICENSE-APACHE "$STAGE/usr/share/doc/dinet/LICENSE-APACHE"

mkdir -p "$STAGE/DEBIAN"
cat >"$STAGE/DEBIAN/control" <<EOF
Package: dinet
Version: $VERSION
Section: net
Priority: optional
Architecture: $ARCH
Depends: libc6 (>= 2.31), libgomp1, libstdc++6
Recommends: systemd, libjs-bootstrap
Maintainer: DI-NET <dinet@localhost>
Description: децентрализованный локальный AI-клиент DI-NET
 Webchat «второй мозг» (локальная память + GGUF-модель) и
 OpenAI-совместимый API для IDE. Сеть роя включена по умолчанию;
 raw-документы и чат остаются на устройстве. Есть --offline.
EOF

SIZE="$(du -sk "$STAGE" | cut -f1)"
echo "Installed-Size: $SIZE" >>"$STAGE/DEBIAN/control"

cat >"$STAGE/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if [ "$1" = configure ]; then
    cat <<'MSG'
DI-NET установлен. Быстрый старт:

  dinet chat                 # webchat на http://localhost:8080 (сеть ВКЛ)
  dinet chat --offline       # только локально
  dinet api --model PATH.gguf
  dinet doctor               # проверить бинарники и каталоги

Фоновые user-сервисы (по желанию, не включаются автоматически):
  systemctl --user enable --now dinet-webchat
  systemctl --user enable --now dinet-openai

Соседи для интернета (mDNS работает в LAN сам):
  ~/.config/dinet/peers — по одному адресу ip:порт или multiaddr в строке.
MSG
fi
exit 0
EOF
chmod 755 "$STAGE/DEBIAN/postinst"

DEB="$OUT/dinet_${VERSION}_${ARCH}.deb"
dpkg-deb --build --root-owner-group "$STAGE" "$DEB" >/dev/null
echo "готово: $DEB"
dpkg-deb -I "$DEB" | sed -n '1,20p'
