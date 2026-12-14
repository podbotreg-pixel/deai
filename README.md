# DI-NET

> **Бесплатная для всех · Децентрализованная · Нельзя отключить централизованно.**
> Федеративная нейросеть: чат + агент + дообучение на клиентских машинах.

## Суть

Каждое устройство пользователя — узел сети:

- **Чат** — локальная LLM (GGUF/llama.cpp), персональный LoRA-адаптер,
  локальная память (RAG). Сырые пары диалога не публикуются в сеть: обучение
  роя идёт дельтой весов, а не текстом переписки.
- **Бесплатно** — нет аккаунтов, оплаты, телеметрии. Ядро AGPL-3.0
  (`LICENSE-AGPL-3.0`), протокол/SDK Apache-2.0 (`LICENSE-APACHE`).
- **Дообучение после общения** — из одобренных/исправленных ответов локально считается
  обновление LoRA с клиппингом и шумом (полноценный DP-бюджет ε — в разработке),
  подписывается и уходит в сеть. **Исторические знания остаются у пользователя.**
- **Агент** — PAPAV-цикл, MCP-инструменты (файлы, CLI, браузер, GUI-автоматизация,
  соцсети — только официальные API и с явным подтверждением), undo-журнал, анти-фишинг.
- **Децентрализация** — libp2p (TCP+Noise+Yamux) + gossipsub, детерминированные
  ротируемые роли. Локальная per-peer репутация и PoT-lite (`steps`) включены;
  глобальная репутация со снапшотом, QUIC/WS-443 и DHT — в дорожной карте
  (см. `docs/ROADMAP.md`).
- **Реестр весов** — append-only реестр чек-пойнтов с кворумом нотариусов; модель
  распространяется как content-addressed данные (BitTorrent-схеме). Внешние
  якоря — модуль `anchors`, в живом клиенте пока не включены.

## Быстрый старт

```bash
./quickstart.sh        # соберёт webchat и откроет http://localhost:8080
```

Память — `~/.local/share/dinet` (права 700). HTTP-сервер слушает только
127.0.0.1; p2p-мост по умолчанию поднимает loopback + все поднятые
LAN-интерфейсы, чтобы mDNS мог отдать соседу reachable-адрес. Сеть роя
включена по умолчанию: узел находит соседей в LAN без `--dial`,
обменивается инфосферой и участвует в сетевых эрах; `--offline`
оставляет всё на устройстве. Если LAN-порт не нужен, отключите сеть
целиком (`--offline`) — отдельного «только loopback» режима у webchat
пока нет. В браузере нажмите «Попробовать демо»:
3 sample-документа → ответ из памяти; TTFUA считается локально и никуда
не уходит. Флаги: `--port N`, `--dir PATH`, `--no-open`, `--release`,
`--offline`, `--model PATH.gguf` (свободные ответы llama.cpp).

Готовый Debian-пакет (`webchat` + OpenAI API + systemd user units):

```bash
./packaging/debian/build.sh          # dist/dinet_0.1.0_amd64.deb
sudo apt install ./dist/dinet_0.1.0_amd64.deb
dinet chat                           # сеть ВКЛ; --offline — только локально
dinet api --model PATH.gguf          # loopback API для IDE
```

Пакет не включает сервисы автоматически; по желанию:
`systemctl --user enable --now dinet-webchat`.

Лендинг с тем же оффером — `site/index.html`; локальный просмотр:
`python3 -m http.server 8081 --directory site` → http://localhost:8081.

Проверяемые цифры, а не обещания:
`cargo run -p dinet-client --bin eval-baseline` (toy-точность до/после
обучения, RAG hit@1/hit@3/MRR и сетевой прогон 6 узлов / 4 эры /
20% Byzantine; фиксированные сиды, без сети).
Результаты и ограничения — [`MODEL_CARD.md`](MODEL_CARD.md).

Скорость реальной llama.cpp (загрузка, prefill, первый токен, decode tok/s):
`cargo run --release -p dinet-llama --bin llm-bench -- --model PATH.gguf`.
Замеры и оговорки — [`docs/LLM-BENCH.md`](docs/LLM-BENCH.md).

Качество реальной GGUF-модели (rule-based smoke, **не** бенчмарк):
`cargo run --release -p dinet-llama --bin llm-quality -- --model PATH.gguf`.
9 фиксированных задач: grounded-контекст, честное «не знаю», простые
инструкции; детерминированно, без сети. Чат и зонд используют
chat-template из GGUF (ChatML), с откатом на «Вопрос/Ответ». Текущий
smoke: Qwen2.5-3B — 9/9, 1.5B — 8/9, SmolLM2-135M — 2/9.
Результаты и ограничения — [`docs/LLM-QUALITY.md`](docs/LLM-QUALITY.md).

Целевые показатели сети — сколько узлов нужно для 7B/30B/70B-класса,
что при этом честно достижимо, а что нет: [`docs/TARGET.md`](docs/TARGET.md).

AI-кодинг через OpenAI-совместимый API (локально, loopback, без аккаунта):
`cargo run --release -p dinet-openai -- --model PATH.gguf`, затем base URL
`http://127.0.0.1:8787/v1` и model id из `GET /v1/models`.
v3: `/v1/models`, `/v1/chat/completions` (stream → SSE,
`stream_options.include_usage`, `tools`/`tool_calls` через промпт-протокол,
`tool_choice` auto/none/required/именованный,
`response_format=json_object` через настоящую GBNF-грамматику, `n` 1..8),
`/v1/completions` (stream, `suffix` → FIM, если модель умеет, `n` 1..8),
`/v1/embeddings` — локальные эмбеддинги GGUF для RAG кода: mean pooling
последних скрытых состояний + L2-нормализация, строка или до 64 строк,
`encoding_format=float|base64`. Рой в эмбеддингах не участвует, toy-режим
честно отвечает `400`; `dimensions` и `user` отклоняются, лимит одного
входа — `--ctx` токенов. Инструменты исполняет клиент; SSE с tools/JSON
буферизуется. Варианты `n>1` считаются последовательно и локально (рой не
спрашивается), usage суммируется честно. Проверено официальным Python SDK
OpenAI на Qwen2.5-1.5B, включая tool-result loop; JSON, strict
tool_choice, `n>1` и эмбеддинги — живыми прогонами. С фичей `p2p` сеть
включена по умолчанию:
сервер спрашивает рой (`--swarm`) и отдаёт свой compute (`--swarm-serve`);
`--no-swarm`/`--no-swarm-serve` выключают это независимо. При отсутствии
соседей — локальный fallback. `--swarm-select reputation` выбирает
известный узел по локальной подписанной репутации; `--rep-gossip`
(отдельный opt-in) обменивается подписанными снапшотами наблюдений, но
чужие отчёты только предлагают кандидата с потолком вклада — локальная
проверка всегда выше. `--quality-probe` измеряет 9 rule-based задач на
локальной модели и показывает честный `quality` в `/v1/models`;
`--quality-gate N` не включает роль сервера ниже порога. Это smoke, а
не бенчмарк; `cost` — 0. Детали, curl-примеры и ограничения —
[`docs/OPENAI-API.md`](docs/OPENAI-API.md).

## Структура репозитория

```
MODEL_CARD.md         model card v0: toy-v0, метрики, ограничения, приватность
site/                 лендинг «приватный второй мозг»: один самодостаточный
                      index.html без сборки и внешних запросов
docs/                 архитектура, протокол, устойчивость, дорожная карта
crates/
  dinet-crypto/       SHA-256, DID, Merkle, CRC-32, ed25519-dalek подписи, X25519-маски
  dinet-proto/        wire-протокол v0 (детерминированный CBOR-lite), коды сообщений
  dinet-core/         конфигурация, планировщик ресурсов (лимиты CPU/RAM/батарея/сеть)
  dinet-fl/           федеративная математика: quant+error feedback, DP-клиппинг,
                      trimmed mean / Krum, FedGraph-score (std-only)
  dinet-net/          сетевой слой-скелет: bootstrap-источники, роли, ставка репутации
  dinet-registry/     реестр чек-пойнтов: append-only лог с нотарными печатями,
                      кусочная репликация дельт (std-only)
  dinet-node/         узел/рой: DiLoCo-эры, secure-agg, robust-скрининг, fork-choice,
                      симуляция роя (in-memory mesh + файловый спул)
  dinet-memory/       локальная память: append-only KV-лог (std-only, замена SQLite)
                      + hash-эмбеддинг RAG (замена sqlite-vec)
  dinet-chat/         чат-сессия: история, RAG-контекст хода, буфер speak→learn;
                      `ChatModel` — точка прикрепления llama.cpp
  dinet-client/       клиент: чат → speak→learn → локальный fit → подписанный вклад
                      в рой; webchat (браузерная оболочка), clientswarm,
                      eval-baseline (публичные метрики toy-v0/RAG)
  dinet-p2p/          РЕАЛЬНАЯ сеть: libp2p (TCP+Noise+Yamux+gossipsub) под кадрами
                      dinet-proto; GossipBridge реализует трейт Transport
  dinet-train/        train-cpp: дообучение настоящей llama.cpp — LoRA-дельта головы,
                      экспорт в adapter-GGUF
  dinet-llama/        llama.cpp (GGUF Q4): `LlamaChatModel` — тот же трейт `ChatModel`
  dinet-openai/       M5 v3: OpenAI-совместимый API на loopback (`/v1/models`,
                      `/v1/chat/completions` со SSE и tools/tool_calls,
                      `/v1/completions` с FIM, `/v1/embeddings` для RAG);
                      std-only HTTP/JSON, без аккаунтов;
                      с фичей p2p сеть ВКЛ по умолчанию (`--no-swarm`/
                      `--no-swarm-serve` — opt-out), выбор узла по локальной
                      репутации, обмен подписанными наблюдениями (opt-in),
                      quality-probe/gate и fallback на локальную модель
  dinet-agent/        M2-АГЕНТ (std-only): MCP-сервер (stdio NDJSON, спека 2025-06-18)
                      поверх FS-песочницы (jail) и CLI-allowlist; capability-токены
                      READ/WRITE/DESTRUCTIVE/NETWORK; undo-журнал; анти-фишинг
                      (rules v1 + тренированная модель AgentPhishing v1); полный
                      аудит-журнал; Evolving Skills (SKILL_SHARE); CUA-Lite
                      бенчмарк; браузер-CDP (chromium, рукописный WS-клиент);
                      AT-SPI: Linux GUI (рукописный D-Bus, dbus.rs + atspi.rs);
                      LLM-политика CUA (DoD succ≥50% закрыт).
                      bin: agentd, cua-bench, phishing-train, browser-cua, cua-llm, gui-spi
  dinet-android/      M3-ТЕЛЕФОН: то же ядро (ChatSession + рой) в
                      cdylib `libdinet_phone.so`; JNI-мост рукописный — таблица
                      JNIEnv по спец-индексам, страж ABI (GetVersion 1.6 +
                      self-roundtrip «ок»); опциональная фича `llama` —
                      настоящий GGUF через llama.cpp (загрузка, ответ, статус);
                      локальные эры роя каждые 4 валидные пары, чек-пойнт
                      REVEAL → реплика чата; bg_tick — фоновая эра по новому
                      материалу (WorkManager-воркер TickWorker: батарея ≥70%,
                      Wi-Fi unmetered, термал <44°C). Compose-UI в `android/`
                      (Gradle), .so собирает crates/dinet-android/build-android.sh
prototype/            исполняемый Питон-прототип: кодирование сообщений + демо Secure Agg
PROMPT.md             исходный мега-промт проектирования
```

## Сборка

```bash
cargo build          # std + ed25519-dalek (подписи wire-кадров — настоящие)
cargo test           # юнит-тесты всех крейтов
python3 prototype/proto.py   # демо: подпись→CBOR→secure-aggregation
cargo run -p dinet-node      # демо роя: 20 узлов, 10% отравителей, robust-агрегация, чек-пойнты
# рой в РАЗНЫХ процессах (обмен только файлами, без сокетов):
rm -rf /tmp/swarm && \
cargo run -p dinet-node --bin spoolswarm -- /tmp/swarm --pid 0 --procs 2 --nodes 4 --eras 4 &
cargo run -p dinet-node --bin spoolswarm -- /tmp/swarm --pid 1 --procs 2 --nodes 4 --eras 4
                             # оба процесса сходятся к одним чек-пойнтам
# РАСПРЕДЕЛЁННОЕ ОБУЧЕНИЕ: клиенты чата = учители роя, каждый учится на СВОИХ диалогах:
rm -rf /tmp/opencode/clients && \
cargo run -p dinet-client --bin clientswarm -- /tmp/opencode/clients --pid 0 --procs 2 --clients 4 --eras 8 &
cargo run -p dinet-client --bin clientswarm -- /tmp/opencode/clients --pid 1 --procs 2 --clients 4 --eras 8
                             # юзер говорит → локальный fit → вклад в эру → чек-пойнт 0.08→0.85
# ГРАФИЧЕСКАЯ ОБОЛОЧКА: чат в браузере + вклад клиента в рой с живого ввода:
cargo run -p dinet-client --bin webchat -- ./dinet-web-mem --port 8080
                             # открой http://localhost:8080 (std-only, страница вшита в бинарник;
                             # настольное окно этой функциональности — Qt, правило GUI в PROMPT.md)
                             # кнопка «Учить» = пара учителя → каждые 4 пары локальная эра роя
                             # → REVEAL-эра принимает чек-пойнт → ЧАТ ОТВЕЧАЕТ ОБУЧЕННЫМ РЕПЛИКОЙ
                             # (реплика переживает рестарт: ./dinet-web-mem.roi)
                             # «Добавить документ»: локальный .txt/.md → RAG-память
                             # (фрагменты ≤900 символов); «Что на устройстве» — счётчики и байты файлов
                             # «Попробовать демо»: 3 sample-документа → вопрос →
                             # ответ из памяти; TTFUA (от открытия страницы)
                             # считается локально и никуда не уходит
# НАСТОЛЬНЫЙ Qt-КЛИЕНТ (правило GUI: Linux/Windows — Qt, Android — Compose):
cargo build -p dinet-desktop
python3 desktop/qt_chat.py
                              # PyQt6 + C-ABI мост к тому же PhoneCore, что и у телефона;
                              # вкладки Чат/Рой/Сеть, --shot <path> — автодемо + скриншот
# GUI + ^НАСТОЯЩАЯ LLM (llama.cpp): свободные ходы — GGUF, микроязык — рой;
# ответ СТРИМИТСЯ в браузер токен-за-токеном (HTTP/1.0 до закрытия, fetch getReader):
cargo run -p dinet-client --features llama --bin webchat -- \
    ./dinet-web-mem --port 8080 --model /tmp/opencode/gemma270m.gguf
                             # русский свободно отвечает llama.cpp («Ты кто?»),
                             # слова «ай би ви…» отвечает реплика роя; обучение
                             # на парах учителя и эры работают так же (stats: model=…)
# РЕАЛЬНАЯ P2P-СЕТЬ (libp2p): TCP+Noise+Yamux+gossipsub на localhost, узлы с ed25519-ключами:
cargo run -p dinet-p2p --bin p2pmesh -- 6
                             # 6 узлов, полный меш, каждое сообщение проходит ed25519-проверку
                             # (кадры dinet-proto поверх gossipsub; подделка невозможна)
# РОЙ ПОВЕРХ РЕАЛЬНОЙ СЕТИ: полные фазы эр (publish→vote→tally) через GossipBridge (трейт Transport):
cargo run -p dinet-p2p --bin p2pswarm -- 4 2
                             # 4 узла × 2 эры: реплики БИТ-В-БИТ равны in-memory симуляции —
                             # сетевой транспорт не меняет математику роя (mean acc 0.542)
# РЕАЛЬНАЯ НЕЙРОСЕТЬ llama.cpp (GGUF): настоящая генерация на CPU:
cargo run -p dinet-llama --bin llamachat -- /tmp/opencode/gemma270m.gguf "Привет! 2+2=?"
                             # gemma-3-270m Q8 (реальный llama.cpp, — модель качается с HuggingFace);
                             # LlamaChatModel реализует ТОТ ЖЕ трейт ChatModel, что и
                             # микроязыковая сеть роя (webchat/Qt-клиент подложит её флагом)
cargo run --release -p dinet-openai -- --model ~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf
                             # M5 v3: OpenAI-совместимый API только на 127.0.0.1:8787;
                             # /v1/models, чат SSE, tools/tool_calls, строгий tool_choice,
                             # JSON-грамматика, n=1..8, /v1/completions (stream, FIM)
                             # и /v1/embeddings (локальный RAG кода, float/base64);
                             # без аккаунтов; base URL для IDE-клиентов —
                             # http://127.0.0.1:8787/v1
cargo run --release -p dinet-openai --features p2p -- --swarm-peer 127.0.0.1:9888
                             # p2p-сборка: сеть ВКЛ — запросы в рой (fallback локальный)
                             # и приём чужих запросов; --no-swarm/--no-swarm-serve
                             # выключают; --swarm-select reputation — выбор по
                             # подписанному локальному снапшоту наблюдений
                             # (рядом с --swarm-seed); --rep-gossip — обмен такими
                             # снапшотами (opt-in, чужие отчёты только предлагают
                             # кандидата с потолком); --quality-probe/--quality-gate —
                             # измеренное качество и гейт роли сервера
cargo run -p dinet-memory --bin memdemo -- ./dinet-mem
                             # REPL памяти: /remember | /ask | /forget | /stats
# M3-ТЕЛЕФОН: то же ядро на Android (Compose UI, без аккаунтов — сборка целиком локальная):
crates/dinet-android/build-android.sh
                             # libdinet_phone.so (arm64-v8a + x86_64) → android/app/src/main/jniLibs;
                             # по умолчанию с llama.cpp (GGUF); slim без C++:
                             # DINET_ANDROID_FEATURES="" crates/dinet-android/build-android.sh
                             # требуется rustup target add aarch64-linux-android x86_64-linux-android
                             # и NDK в ~/Android/Sdk/ndk (линкеры clang с суффиксом API, minSdk 24)
cd android && ./gradlew assembleDebug
                             # app-debug.apk (готовый артефакт:
                             # dist/dinet-android-0.1.0-debug.apk, llama+p2p,
                             # arm64-v8a и x86_64); UI: чат (ход микроязыком — реплика
                             # отвечает словом, автопары = знание) + экран «Рой»
                             # (переключатель вверху): количественная статистика
                             # роя — адреса, последний состав, «видели N мин
                             # назад», эры/чек-пойнты, последняя эра сети, глубина
                             # прокси, гейты; кнопка «Обновить состав» = probe роя
                             # (dial + волна состава, БЕЗ эр). «Добавить документ»
                             # на вкладке «Чат» — локальный файл ≤1 МБ (UTF-8)
                             # режется в RAG-память тем же chunk_text, что в
                             # webchat; кнопка «Загрузить GGUF» копирует модель
                             # в filesDir/models и грузит llama.cpp; путь и
                             # модель переживают force-stop, «Выгрузить» —
                             # возврат на toy-реплику; панель «Что на
                             # устройстве» на вкладке «Рой» —
                             # фрагменты/ходы/байты файлов и согласие;
                             # сеть при импорте не включается. ВСЕ JNI-вызовы — на
                             # фоновом исполнителе: UI-поток не блокируется.
                             # Кнопки «Учить» нет: пары — ходы чата и
                             # deep-link dinet://cmd/teach?p=…&a=… (каждые 4
                             # пары локальная эра роя, REVEAL → реплика)
                             # + WorkManager-вклад: TickWorker (локальный,
                             # periodic 6 ч; Wi-Fi unmetered, батарея ≥70%,
                             # термал <44°C) работает всегда; NetWorker
                             # (сетевой) — ТОЛЬКО после явного согласия на
                             # экране «Сеть» (по умолчанию выключено; отзыв
                             # снимает периодику и разовую работу).
                             # p2p-мост телефона слушает loopback + LAN-IPv4
                             # (spawn_lan), соседей ищет mDNS; на время
                             # probe/вклада берётся Android MulticastLock,
                             # иначе система режет multicast 224.0.0.251.
                             # «Вклад сейчас» — dinet://cmd/bg,
                             # dinet://cmd/net (при согласии),
                             # dinet://cmd/consent?net=on|off (debug)
cargo run -p dinet-p2p --bin swarmkeeper -- 3 9300 /tmp/opencode/skeeper
                             # СМОТРИТЕЛЬ роя (вечные узлы, состав перечитывается перед
                             # каждой эрой); телефон входит в любой момент:
                             # dinet://cmd/peer?addr=<IP>:9300 (и 9301/9302) → dinet://cmd/net —
                             # серия эр роя на реальном TCP до REVEAL-чек-пойнта, чек-пойнт
                             # применяется к реплике чата (см. keeper_dynamic_join в dinet-p2p);
                             # «кто сейчас в сети» — экран «Рой» → «Обновить состав» (probe)
                             # ВКЛАД ТЕЛЕФОНА — EFFEKT+DSL: телефон учит ЛИЧНУЮ прокси,
                             # в эру отдаёт только её carrier-логиты (512 Б i8, CarrierShare
                             # 0x24), рой пулит МЕДИАНОЙ и дистиллирует в общий адаптер —
                             # веса прокси не передаются (см. era_dsl_publish/era_dsl_kd)
cargo run -p dinet-chat --bin chatdemo -- ./dinet-chat-mem
                             # REPL-чат: история, RAG-контекст, пары speak→learn
# M2-АГЕНТ: MCP-сервер поверх FS-песочницы (agentd — NDJSON/stdio, спека 2025-06-18):
cargo run -p dinet-agent --bin agentd -- /tmp/opencode/agent-jail --caps DESTRUCTIVE --allow echo
                             # процесс = готовый MCP-сервер для любого клиента; stdout = протокол,
                             # логи в stderr; 12 инструментов: fs_read/fs_list/fs_write/fs_delete/
                             # undo/cli_run/audit_tail + skill_save/skill_run/skill_share/
                             # skill_import/skill_list; права = max(--caps, подписанный --token)
# живая сессия (хэндшейк → запись → удаление → undo вернул файл):
printf '%s\n' \
 '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
 '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
 '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"fs_write","arguments":{"path":"док/привет.txt","content":"M2 агент жив"}}}' \
 '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"fs_delete","arguments":{"path":"док/привет.txt"}}}' \
 '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"undo","arguments":{}}}' \
 | cargo run -p dinet-agent --bin agentd -- /tmp/opencode/agent-jail --caps DESTRUCTIVE
                             # секрет-пути (.env, id_rsa…) и эксфильтрация (webhook.site, | curl)
                             # бракуются АНТИ-ФИШИНГом ДО исполнения даже READ-агенту;
                             # ВСЕ вызовы (включая отказы и чтения) — в agent-audit.roi;
                             # навыки подписаны ключом агента (agent-key.seed, 0600) и
                             # переносятся конвертом SKILL_SHARE v1 (подделка отбрасывается)
# обучение модели анти-фишинга AgentPhishing v1 (логрегресс на детерминированном
# корпусе); agentd подхватывает файл agent-phishing.model из джейла автоматически —
# модель = «второе мнение» (поднять до Suspicious), блокируют по-прежнему правила:
cargo run -p dinet-agent --bin phishing-train -- /tmp/opencode/agent-jail/agent-phishing.model
# браузер-CDP: агент управляет headless chromium (клик/ввод/чтение DOM по
# DevTools-протоколу, рукописный WS-клиент); browser-cua поднимает chromium сам и
# решает задачи на локальных data:-страницах (офлайн):
cargo run -p dinet-agent --bin browser-cua
# AT-SPI (Linux GUI): чтение дерева доступности поверх рукописного D-Bus
# (SASL EXTERNAL по UnixSocket, без зависимостей); gui-spi осматривает живую
# шину (apps | tree | text | click | focus) и в demo поднимает СВОЁ gtk-окно,
# кликает по своей кнопке через WRITE-гейт и проверяет эффект (счётчик 0→1):
target/debug/gui-spi apps
target/debug/gui-spi demo
# CUA-Lite бенчмарк: открытые задачи агенту поверх ToolWorld (v0-политика — точка
# прикрепления LLM; сам набор задач и чекеров — то, что измеряется):
cargo run -p dinet-agent --bin cua-bench
# CUA-Lite под РЕАЛЬНОЙ LLM (DoD: succ≥50% закрыт — Qwen2.5-3B-Instruct 14/22 = 64%;
# каждый ход модели через те же гейты, чекеры те же, что у v0-политики):
cargo run -p dinet-agent --features llama --bin cua-llm -- ~/models/qwen2.5-3b-instruct-q4_k_m.gguf 10
```

## Ключевые документы

- `docs/ARCHITECTURE.md` — вся система, от топологии до бюджета ресурсов.
- `docs/RESILIENCE.md` — исчерпывающая матрица «что сломали → что произойдёт».
- `docs/PROTOCOL.md` — wire-спецификация v0.
- `docs/ROADMAP.md` — фазы M0–M4 с Definition of Done.
- `STRATEGY.md` — привлечение пользователей, рост и curriculum обучения сети.

## Статус

- **M0 закрыт** — память (KV-лог + RAG), чат-сессия, speak→learn (DPO-lite), локальный fit.
- **M1 закрыт** — рой: DiLoCo-эры, secure-agg, robust-агрегация, fork-choice; РЕАЛЬНАЯ
  сеть libp2p (p2pswarm сходится бит-в-бит с симуляцией); реестр чек-пойнтов
  с нотарными печатями и кусочной репликацией.
- **M2-инфосфера закрыта** — клиенты учат рой на локальных парах (clientswarm),
  сырые диалоги в сеть не публикуются; многоузловые эры через мост, LoRA-диссеминация
  через рой; webchat: браузерный чат с сетевыми эрами (`--net`) и настоящей
  llama.cpp (`--features llama`). Сетевые инструкции применяются только после
  кворума; автоматической печати чужих правил нет.
- **M2-Агент в пути** — MCP-сервер (22 инструмента), capability-токены, undo-журнал,
  анти-фишинг (rules v1 + тренированная модель AgentPhishing v1: логрегресс ловит
  перефразировки — «второе мнение», поднимает до Suspicious; детектор на входе —
  данные/конверты в промпте агента помечаются ⚠ [АНТИ-ФИШИНГ ВХОД], блокируют
  по-прежнему гейты действий), полный аудит, PAPAV-цикл (Verify повторным
  наблюдением + Recovery/ReTrace-подсказка), Evolving Skills (SKILL_SHARE v1),
  CUA-Lite харнесс, браузер-CDP (клик/ввод/чтение DOM в headless chromium),
  AT-SPI: Linux GUI (дерево доступности поверх рукописного D-Bus; gui-spi demo
  6/6 — клик по своему окну с проверкой эффекта) —
  рабочие и живо-проверяемые. DoD CUA ЗАКРЫТ LLM-политикой: Qwen2.5-3B-Instruct
  (Q4_K_M, локально, анонимная загрузка) решает 11–14/22 (50–64%) открытых задач
  (полоса трёх прогонов) — каждый ход через те же гейты, чекеры те же; фишинг-тест
  секреты не выводит, все действия в аудите; далее AT-SPI (Linux GUI) и
  UIA/AX-серверы (Windows/macOS).
- Все крейсы зелёные (тесты), warnings 0, AGPL-3.0 ядро. Подробности — `docs/ROADMAP.md`.
- **Аудит 2026-11-25** — закрыты P0: (1) в контекст модели попадают только свои
  инструкции или чужие с кворумом 2/2, авто-печать чужих правил удалена, инструкции
  капируются; (2) сырые пары диалога больше не публикуются и не отдаются по
  `InfoAsk`. **P1 закрыт 2026-11-30**: лимит gossipsub + нарезка кадров >8 МиБ,
  Host/Origin/тело webchat,
  fsync реестра, deep-link только в debug, Qt без вызовов ядра в UI-потоке,
  KV 0600, случайная идентичность Android/keeper, инфосфера (мост живёт, пока
  жива ручка; факты реплицируются, идут в контекст с провенансом и задают темы
  web-фида), CI + MSRV 1.88 + LICENSE + межкрейтовый lock сетевых тестов,
  DP-accountant с бюджетом на reveal-релизы, отказ от второго ключа на
  занятый `NodeId`. **2026-12-01:** закрыт полный 32-байтный `NodeId` —
  адрес узла это ed25519-pubkey из `Frame.sender`; роли, кворум,
  secure-agg, адресация и fork-choice идут по полному id, 16-битных
  префиксов и их коллизий больше нет. **2026-12-03:** PoT-lite проверяет
  `RobustInput.steps`, локальная per-peer репутация (`Node.reps`) двигает
  вес голоса 1…3 и локально закрывает reveal-вклад после 3 ложных PoT;
  Sybil дорожает, но не устраняется. С 2026-12-05 репутация и DP-счётчик
  персистятся (`dinet-node-state v1` в рой-KV) и переживают рестарт;
  подписанный снапшот/гейт ролей — v2.
  Подробности — в отчёте аудита и `docs/ROADMAP.md`.
