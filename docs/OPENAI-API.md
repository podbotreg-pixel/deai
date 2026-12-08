# OpenAI-совместимый API — DI-NET v0

> Версия: 0 · 2026-12-08 · статус: **локальный v0, не полная
> совместимость с OpenAI**. Работает без аккаунта, оплаты и сети.
> Стриминг, tools, embeddings и сетевой роутинг — следующие версии.

## 1. Что уже работает

Бинарь `dinet-openai` поднимает HTTP-сервер **только на loopback**
(по умолчанию `127.0.0.1:8787`) и отдаёт два маршрута OpenAI:

| Метод | Путь | Что делает |
|---|---|---|
| `GET` | `/v1/models` | честный список: id, backend, `prompt_mode`, `network:"off"` |
| `GET` | `/v1/models/{id}` | модель по id или 404 |
| `POST` | `/v1/chat/completions` | один ход без стриминга |
| `GET` | `/health` | проверка живости; токен не требуется |

`/v1/chat/completions` принимает `model`, `messages` (system/user/
assistant), `max_tokens` (или `max_completion_tokens`), `temperature`,
`top_p`, `seed`, `stop`, `stream=false`. Ответ — объект
`chat.completion` с `choices[].message`, `finish_reason`
(`stop`/`length`) и `usage`.

Явно **отклоняются**, а не молча игнорируются:

- `stream=true` — SSE появится в v1;
- `tools`, `functions`, роль `tool` — агентский слой в v2;
- `n > 1` — v0 отдаёт один вариант;
- `response_format` кроме `text` — JSON-режим в v2;
- `max_tokens` больше контекста, пустой `stop`, больше 4 стоп-строк.

Неизвестные поля запроса игнорируются — так OpenAI-клиенты переживают
свои необязательные расширения.

## 2. Запуск

```bash
cd /path/to/deai
cargo build --release -p dinet-openai

# настоящая GGUF (рекомендуется для AI-кодинга)
./target/release/dinet-openai \
  --model ~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --threads 2 --ctx 2048 --max-tokens 128 --temp 0.2

# без --model: toy-режим, только для проверки формы API
./target/release/dinet-openai
```

Опции: `--model`, `--model-name`, `--listen` (только loopback),
`--threads`, `--ctx`, `--max-tokens`, `--temp`, `--token`,
`DINET_OPENAI_TOKEN`, `--help`.

`--listen 0.0.0.0:8787` завершается ошибкой: в v0 сеть не включается,
сетевой роутинг — только в v2 при явном согласии.

## 3. Примеры

```bash
# список моделей (если задан --token)
curl -H 'Authorization: Bearer TOKEN' http://127.0.0.1:8787/v1/models

# чат
curl http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen2.5-1.5b-instruct-q4_k_m",
    "messages": [
      {"role": "system", "content": "Ты — помощник по коду. Отвечай кратко."},
      {"role": "user", "content": "Что делает эта функция? ..."}
    ],
    "temperature": 0,
    "max_tokens": 128
  }'
```

Для инструментов AI-разработки, поддерживающих OpenAI API, задайте:

- base URL: `http://127.0.0.1:8787/v1`;
- API key: любой непустой (или совпадающий с `--token`; без `--token`
  заголовок не проверяется);
- model: id из `GET /v1/models`.

> **Важно:** v0 не умеет SSE. Клиенты, которые всегда просят
> `stream=true` (часть IDE-плагинов), заработают только после v1.
> Проверка Continue/Cline/Aider — критерий готовности v1, а не v0.

## 4. Живая проверка 2026-12-08

Хост: Linux x86_64, i7-11800H; `dinet-openai` release; Qwen2.5-1.5B
Instruct Q4_K_M, `ctx=2048`, `max_tokens=64`, `temp=0.2`, bearer-токен.

- `GET /v1/models` → `id=qwen2.5-1.5b-instruct-q4_k_m`,
  `backend=llama.cpp`, `prompt_mode=chat-template(GGUF)`,
  `network=off`.
- `POST /v1/chat/completions` (system «Отвечай одним словом»,
  user «Столица Франции?», `temperature=0`) → `content="Париж."`,
  `finish_reason="stop"`, `usage={prompt:28, completion:4, total:32}`.
- `stop=["."]` → `content="Париж"`, `finish_reason="stop"`;
  стоп-строка обрезана в ядре, а не в UI.
- `max_tokens=1` → `content="Ст"`, `finish_reason="length"`;
  незавершённый UTF-8 не отдаётся.
- Серверный дефолт тоже честный: с `--max-tokens 1` запрос без
  `max_tokens` → `"Ст"`, `finish_reason="length"` (ядро возвращает
  `stopped_by_limit`, а не угадывает по длине текста).
- JSON глубже 64 уровней → `400` `{"error":{"message":"JSON глубже 64
  уровней",...}}`, без падения сервера.
- Без токена → `401` с OpenAI-формой `{"error":{...}}`; чужой id
  модели → `404 model_not_found`; `stream=true` и `tools` → `400` с
  текстом, что именно не поддержано.
- `--listen 0.0.0.0:8788` → отказ на старте, код 1.

## 5. Тесты

`cargo test -p dinet-openai` — 9 тестов без модели и сети:

- JSON-парсер: вложенность, экранирование, `\uXXXX`, суррогатные пары,
  ограничение глубины, отклонение мусора;
- JSON-сериализация: кавычки, переводы строк, управляющие символы;
- разбор chat-запроса: валидные поля и явные отказы (`stream`, `tools`,
  `n`, `response_format`, лимиты, роли, отсутствие user-хода);
- форма `/v1/models` и `network:"off"`;
- bearer-токен: 401 без/с неверным, 200 с верным; `/health` открыт;
- форма `chat.completion`, `usage`, необязательность `model`,
  404 на чужую модель;
- loopback-валидация адреса.

Плюс `cargo test -p dinet-llama --lib` — 18 тестов (chat-template,
stop-маркеры, дополнительные стоп-строки, fallback сообщений, UTF-8).

## 6. Ограничения v0

1. **Нет стриминга.** `stream=true` — 400; SSE и FIM — v1.
2. **Нет tools/JSON-режима.** `tools`, `functions`, `tool` — v2.
3. **Нет сети.** Модель только локальная; сетевой рой — v2 при
   `рой:consent_net=1`.
4. **Один запрос за раз.** Модель под мьютексом: параллельные запросы
   ждут в очереди; это честно для одного CPU/телефона, но не сервер.
5. **Контекст обрезается слева.** При переполнении старые сообщения
   (включая system) могут потеряться; лимит `ctx` задаётся при старте.
6. **toy-режим — только проверка формы API.** Он отвечает фиксированным
   шаблоном, игнорирует сэмплинг/`max_tokens` (кроме `stop`), а usage —
   оценка по словам, не токенайзер. Для GGUF usage считается реальным
   токенайзером llama.cpp, лимиты и `finish_reason` соблюдаются.
7. **Нет аккаунтов, биллинга, rate-limit и телеметрии.** Это не
   OpenAI-облако и не многопользовательский сервис.
8. **Совместимость неполная.** Проверены curl и форма ответа; живые
   IDE-клиенты — критерий v1.

## 7. Дальше

- **v1:** SSE `data: {...}` + `[DONE]`, `/v1/completions` с FIM,
  живые Continue/Cline/Aider без правок кода;
- **v2:** tools/tool_calls через allowlist агентского слоя,
  `json_object`, маршрутизация локальная/сетевая только по согласию;
- **v3:** `/v1/embeddings` для RAG кода и стабильный контракт версии.

Связанные документы: [`docs/ROADMAP.md`](ROADMAP.md) (M5),
[`docs/TARGET.md`](TARGET.md) (сколько узлов нужно),
[`docs/LLM-QUALITY.md`](LLM-QUALITY.md) (качество GGUF).
