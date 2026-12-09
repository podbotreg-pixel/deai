# OpenAI-совместимый API — DI-NET v1

> Версия: 1 · 2026-12-09 · статус: **локальный v1, не полная
> совместимость с OpenAI**. Работает без аккаунта, оплаты и сети.
> SSE-стриминг, `/v1/completions` и FIM проверены официальным Python
> SDK OpenAI. Tools, embeddings и сетевой роутинг — следующие версии.

## 1. Что работает

Бинарь `dinet-openai` поднимает HTTP-сервер **только на loopback**
(по умолчанию `127.0.0.1:8787`):

| Метод | Путь | Что делает |
|---|---|---|
| `GET` | `/v1/models` | честный список: id, backend, `prompt_mode`, `network:"off"` |
| `GET` | `/v1/models/{id}` | модель по id или 404 |
| `POST` | `/v1/chat/completions` | чат; `stream=true` → SSE |
| `POST` | `/v1/completions` | сырой completion; `suffix` → FIM, `stream=true` → SSE |
| `GET` | `/health` | проверка живости; токен не требуется |

Общие поля запросов: `model` (необязателен; если задан — должен
совпадать с загруженной моделью), `max_tokens` (или
`max_completion_tokens`), `temperature` (0..2), `top_p` (0..1),
`seed`, `stop` (строка или до 4 строк по ≤128 символов), `stream`,
`stream_options.include_usage`.

### Чат

`messages` — непустой массив `system`/`user`/`assistant`, нужен хотя бы
один `user`. Без стрима ответ — `chat.completion` с
`choices[].message`, `finish_reason` (`stop`/`length`) и `usage`.

`stream=true` → `Content-Type: text/event-stream; charset=utf-8`.
События (`data: {...}\n\n`):

1. `chat.completion.chunk` с `delta:{"role":"assistant","content":""}`;
2. чанки `delta:{"content":"..."}` по мере генерации (только целый UTF-8);
3. финальный чанк `delta:{}` с `finish_reason`;
4. при `stream_options.include_usage=true` — чанк с `choices:[]` и
   `usage`;
5. `data: [DONE]`.

### Completions и FIM

`prompt` — **одна непустая строка** (массив строк в v1 не поддержан).
Без `suffix` промпт подаётся как есть, без chat-template. С `suffix`
строится FIM-промпт из токенов словаря модели:

```
<|fim_prefix|>{prompt}<|fim_suffix|>{suffix}<|fim_middle|>
```

Если у модели нет FIM-токенов (`fim_pre`/`fim_suf`/`fim_mid`), запрос
с `suffix` получает `400` **до** SSE-заголовков — это честнее, чем
молча проигнорировать `suffix`. У Qwen2.5 токены есть, у SmolLM2 — нет.

Ответ — `text_completion` с `choices[].text`, `logprobs:null`,
`finish_reason` и `usage`. В SSE объект тоже `text_completion`, в
каждом чанке `choices[].text`, затем `[DONE]`.

### Что явно отклоняется

- `tools`, `functions`, роль `tool` — агентский слой в v2;
- `n > 1` — v1 отдаёт один вариант;
- `response_format` кроме `text` — JSON-режим в v2;
- `prompt` массивом, пустой `prompt`, `prompt` длиннее 32 768 символов;
- `suffix` без FIM-токенов у модели;
- `stream` не bool, `stream_options` не объект,
  `include_usage` не bool;
- `max_tokens` больше контекста, пустой `stop`, больше 4 стоп-строк.

Неизвестные поля запроса игнорируются — так OpenAI-клиенты переживают
свои необязательные расширения.

Если ошибка случилась **до** SSE (400/404), клиент получает обычный
JSON `{"error":{...}}`. Если поток уже начался, статус изменить нельзя:
сервер отдаёт `data: {"error":{...}}` и `data: [DONE]`. Тело запроса и
ответа не логируется — только метод, путь, статус и длительность.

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

`--listen 0.0.0.0:8787` завершается ошибкой: сеть не включается,
сетевой роутинг — только в v2 при явном согласии.

## 3. Примеры

```bash
# список моделей (если задан --token)
curl -H 'Authorization: Bearer TOKEN' http://127.0.0.1:8787/v1/models

# чат без стрима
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

# чат SSE: curl -N не буферизует строки
curl -N http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Столица Франции?"}],
       "temperature":0,"max_tokens":16,"stream":true,
       "stream_options":{"include_usage":true}}'

# сырой completion
curl http://127.0.0.1:8787/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Столица Франции —","temperature":0,"max_tokens":8}'

# FIM: заполнить тело функции между prefix и suffix
curl http://127.0.0.1:8787/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"def add(a: int, b: int) -> int:\n    ",
       "suffix":"\n\nprint(add(2, 3))","temperature":0,"max_tokens":24}'
```

### Сторонний клиент

Проверен официальный Python SDK `openai==3.66.0`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="любой")
stream = client.chat.completions.create(
    model="qwen2.5-1.5b-instruct-q4_k_m",
    messages=[{"role": "user", "content": "Столица Франции?"}],
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

SDK также принял `client.completions.create(..., suffix=...)` без
стрима и со стримом и вернул `NotFoundError` со `status_code=404` на
чужую модель. Continue/Cline/Aider живьём **ещё не проверены** —
это следующий критерий, а не заявленное свойство v1.

## 4. Живая проверка 2026-12-09

Хост: Linux x86_64, i7-11800H; `dinet-openai` release; Qwen2.5-1.5B
Instruct Q4_K_M, `ctx=2048`, серверный `max_tokens=64`, `temp=0.2`,
bearer-токен.

- `GET /v1/models` → `backend=llama.cpp`,
  `prompt_mode=chat-template(GGUF)`, `network=off`.
- Чат без стрима: «Столица Франции? Ответь одним словом.» →
  `"Париж"`, `finish_reason="stop"`, usage 23/3/26.
- Чат SSE: 6 событий, склеенный `delta.content` → `"Париж"`,
  `finish_reason="stop"`, usage 23/3/26, затем `[DONE]`; без
  `include_usage` чанка usage нет. Официальный SDK прочитал тот же
  поток и вернул `CompletionUsage(completion_tokens=3, ...)`.
- `stop=["."]` в SSE → `"Париж"` (точка не доставлена),
  `finish_reason="stop"`.
- `max_tokens=4` → `"Три основных"`, `finish_reason="length"`
  (обрыв по лимиту, а не по EOS).
- Сырой completion «Столица Франции —» → `" Paris, France. В этом
  городе находится"`, `finish_reason="length"` (8 токенов).
- FIM-промпт: gated-тест подтвердил, что `<|fim_prefix|>`,
  `<|fim_suffix|>` и `<|fim_middle|>` токенизируются **специальными
  токенами**, а не текстом. Ответ 1.5B-Instruct повторил функцию, а не
  заполнил середину: токены FIM есть, FIM-обучения у instruct-модели
  нет. Это ограничение модели, не API.
- SmolLM2-135M Q8 (нет FIM-токенов): `suffix` → `400` JSON с
  `code=unsupported_parameter` и заголовком `application/json`, без
  SSE; completion без `suffix` и чат SSE работают.
- Python SDK 3.66.0: чат без стрима, чат SSE с usage,
  FIM-completion без стрима и со стримом, 404 на чужую модель.
- Входные ограничения v0 сохранены: без токена 401, глубже 64 уровней
  JSON 400, `tools`/`n>1`/non-text `response_format` 400,
  `--listen 0.0.0.0` отказ на старте.

## 5. Тесты

`cargo test -p dinet-openai` — 14 тестов без модели и сети:

- JSON-парсер: вложенность, экранирование, `\uXXXX`, суррогатные пары,
  ограничение глубины, отклонение мусора;
- JSON-сериализация: кавычки, переводы строк, управляющие символы;
- разбор chat-запроса: валидные поля, `stream`, `stream_options`,
  явные отказы (`tools`, `n`, `response_format`, лимиты, роли,
  отсутствие user-хода);
- разбор completion-запроса: строка `prompt`, `suffix`, стрим,
  отказы на массив/пустой prompt и нестроковый suffix;
- форма `/v1/models` и `network:"off"`;
- bearer-токен: 401 без/с неверным, 200 с верным; `/health` открыт;
- форма `chat.completion`, `usage`, необязательность `model`,
  404 на чужую модель;
- форма `text_completion` и 400 на `suffix` без FIM (toy);
- SSE чата: роль → контент → finish → usage → `[DONE]`,
  usage-чанк только при `include_usage`;
- SSE completion: `text_completion`-чанки, usage, `[DONE]`;
- loopback-валидация адреса.

Плюс `cargo test -p dinet-llama --lib` — 21 тест. FIM и потоковый
UTF-8 проверяются gated-тестами на реальной GGUF:

```bash
DI_NET_GGUF=~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  cargo test -p dinet-llama --lib fim_tokens_are_reported_honestly
DI_NET_GGUF=~/models/smollm2-135m-q8_0.gguf \
  cargo test -p dinet-llama --lib fim_tokens_are_reported_honestly
```

Первый прогон проверяет наличие, порядок и специальную токенизацию
FIM; второй — что `fim_prompt` возвращает `None`. Тест
`stream_messages_emits_valid_utf8` на обеих моделях проверяет, что
поток состоит из целых UTF-8-кусков.

## 6. Ограничения v1

1. **Нет tools/JSON-режима.** `tools`, `functions`, `tool` — v2.
2. **Нет сети.** Модель только локальная; сетевой рой — v2 при
   `рой:consent_net=1`.
3. **Один запрос за раз.** Модель под мьютексом: параллельные запросы
   ждут в очереди; SSE держит модель до `[DONE]`.
4. **Контекст обрезается слева.** При переполнении старые сообщения
   (включая system) могут потеряться; лимит `ctx` задаётся при старте.
5. **toy-режим — только проверка формы API.** Он отвечает фиксированным
   шаблоном, игнорирует сэмплинг/`max_tokens` (кроме `stop`), а usage —
   оценка по словам, не токенайзер. SSE в toy отдаёт один текстовый
   чанк. Для GGUF usage считается реальным токенайзером llama.cpp,
   лимиты и `finish_reason` соблюдаются.
6. **FIM — это механизм, а не качество.** API строит правильный
   FIM-промпт, но заполнение зависит от модели: Qwen2.5-1.5B-Instruct
   повторяет функцию, SmolLM2 не имеет FIM-токенов. Кодовая модель
   (Qwen2.5-Coder и т.п.) не проверялась.
7. **Completions ограничен.** Одна строка `prompt`, без `echo`,
   `logprobs`, массива промптов и `best_of`.
8. **Нет аккаунтов, биллинга, rate-limit и телеметрии.** Это не
   OpenAI-облако и не многопользовательский сервис.
9. **После начала SSE статус не меняется.** Ошибка генерации приходит
   событием `{"error":...}` и `[DONE]`.
10. **Совместимость неполная.** Официальный OpenAI SDK проверен;
    Continue/Cline/Aider и другие IDE-клиенты — ещё нет.

## 7. Дальше

- **v2:** tools/tool_calls через allowlist агентского слоя,
  `json_object`, маршрутизация локальная/сетевая только по согласию;
- **v3:** `/v1/embeddings` для RAG кода и стабильный контракт версии;
- отдельно: живые Continue/Cline/Aider и кодовая FIM-модель.

Связанные документы: [`docs/ROADMAP.md`](ROADMAP.md) (M5),
[`docs/TARGET.md`](TARGET.md) (сколько узлов нужно),
[`docs/LLM-QUALITY.md`](LLM-QUALITY.md) (качество GGUF).
