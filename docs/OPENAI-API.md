# OpenAI-совместимый API — DI-NET v2b

> Версия: 2b · 2026-12-09 · статус: **локальный API + маршрутизация в
> рой по явному согласию; не полная совместимость с OpenAI**.
> Работает без аккаунта и оплаты. SSE-стриминг, `/v1/completions`, FIM,
> `tools`/`tool_calls` проверены официальным Python SDK OpenAI; запросы
> к рою — двумя живыми процессами (toy-клиент и Qwen-сервер). Именованный
> `tool_choice`, JSON-режим, embeddings и выбор модели — следующие версии.

## 1. Что работает

Бинарь `dinet-openai` поднимает HTTP-сервер **только на loopback**
(по умолчанию `127.0.0.1:8787`):

| Метод | Путь | Что делает |
|---|---|---|
| `GET` | `/v1/models` | честный список: id, backend, `prompt_mode`, `network` (`off`/`swarm`), `swarm_serve` |
| `GET` | `/v1/models/{id}` | модель по id или 404 |
| `POST` | `/v1/chat/completions` | чат, `tools`/`tool_calls`; `stream=true` → SSE; при `--swarm` — запрос в рой |
| `POST` | `/v1/completions` | сырой completion; `suffix` → FIM, `stream=true` → SSE; при `--swarm` — запрос в рой |
| `GET` | `/health` | проверка живости; токен не требуется; `"api":"v2b"`, `network`, `swarm_serve` |

Общие поля запросов: `model` (необязателен; если задан — должен
совпадать с загруженной моделью), `max_tokens` (или
`max_completion_tokens`), `temperature` (0..2), `top_p` (0..1),
`seed`, `stop` (строка или до 4 строк по ≤128 символов), `stream`,
`stream_options.include_usage`.

### Чат

`messages` — непустой массив (до 128 сообщений) с ролями
`system`/`user`/`assistant`/`tool`, нужен хотя бы один `user`-ход.
`content` — строка или `null` (null допустим у assistant с
`tool_calls`). Без стрима ответ — `chat.completion` с
`choices[].message`, `finish_reason` (`stop`/`length`/`tool_calls`) и
`usage`.

`stream=true` → `Content-Type: text/event-stream; charset=utf-8`.
События (`data: {...}\n\n`):

1. `chat.completion.chunk` с `delta:{"role":"assistant","content":""}`;
2. чанки `delta:{"content":"..."}` по мере генерации (только целый UTF-8);
3. при `tools` — один чанк `delta:{"tool_calls":[...]}` на весь ответ;
4. финальный чанк `delta:{}` с `finish_reason`;
5. при `stream_options.include_usage=true` — чанк с `choices:[]` и
   `usage`;
6. `data: [DONE]`.

Без `tools` поток остаётся настоящим токен-стримингом. С `tools` ответ
буферизуется: пока он не разобран, неизвестно, текст это или вызов.
Это осознанный компромисс v2a, а не «стриминг инструментов».

### Tools: промпт-протокол, исполняет клиент

`llama-cpp-2 0.1.160` не передаёт `tools` в Jinja chat-template,
поэтому сервер сам добавляет system-инструкцию: схемы функций в
`<tools>`, формат вызова:

```
<tool_call>{"name":"get_weather","arguments":{"city":"Париж"}}</tool_call>
```

Запрос:

```json
{
  "model": "qwen2.5-1.5b-instruct-q4_k_m",
  "messages": [{"role": "user", "content": "Какая погода в Париже?"}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "Погода в городе",
      "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"]
      }
    }
  }],
  "tool_choice": "auto",
  "temperature": 0,
  "max_tokens": 96
}
```

Ответ с вызовом:

```json
{
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": null,
      "tool_calls": [{
        "id": "call-...-9",
        "type": "function",
        "function": {
          "name": "get_weather",
          "arguments": "{\"city\":\"Париж\"}"
        }
      }]
    },
    "finish_reason": "tool_calls"
  }]
}
```

`arguments` — **строка** с компактным JSON-объектом, как у OpenAI.
Инструмент исполняет клиент; сервер не имеет доступа к внешним
сервисам. Результат возвращается историей:

```json
[
  {"role": "user", "content": "Какая погода в Париже?"},
  {"role": "assistant", "content": null,
   "tool_calls": [{"id": "call-...-9", "type": "function",
     "function": {"name": "get_weather",
                  "arguments": "{\"city\":\"Париж\"}"}}]},
  {"role": "tool", "tool_call_id": "call-...-9", "content": "+21 °C, ясно"},
  {"role": "user", "content": "Ответь пользователю одним предложением."}
]
```

Сервер синтезирует историю `assistant.tool_calls` в блоки
`<tool_call>` и передаёт роль `tool` в chat-template модели. Это
проверено на Qwen2.5: шаблон рендерит `<tool_response>`.

Поддержано:

- `tool_choice`: `auto` (по умолчанию) и `none`; `required` и
  именованный выбор — явный 400;
- несколько блоков `<tool_call>` в одном ответе;
- вызов без закрывающего `</tool_call>` — принимается, если JSON
  сбалансирован (Qwen обрывает тег на `stop`);
- `arguments` объектом или строкой с JSON-объектом;
- неизвестный инструмент или кривые аргументы **не** отдаются как
  `tool_calls`: блок остаётся текстом в `content`, чтобы клиент не
  получил вызов, который не сможет исполнить.

Ограничения v2a:

- качество вызовов зависит от модели: проверена Qwen2.5-1.5B-Instruct;
  маленькие модели могут игнорировать протокол;
- стриминг с `tools` буферизован (см. выше);
- параллельные вызовы не гарантируются, хотя парсер принимает несколько
  блоков;
- `strict`-схемы и валидация аргументов по JSON Schema не выполняются.

### Completions и FIM

`prompt` — **одна непустая строка** (массив строк не поддержан).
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
каждом чанке `choices[].text`, затем `[DONE]`. `tools`/`tool_choice` в
`/v1/completions` отклоняются: инструменты — только у чата.

### Сеть роя (v2b)

Рой — **отдельное явное согласие**, а не часть локального сервера. Оба
флага по умолчанию выключены и включаются независимо:

- `--swarm` — спрашивать рой до локальной модели; при молчании роя
  отвечает локальная модель (fallback), запрос не падает;
- `--swarm-serve` — принимать чужие `InferAsk` и считать их своей
  моделью (compute-вклад). Можно включить без `--swarm`: узел только
  отдаёт compute, но не спрашивает.

Сборка с сетью: `cargo build --release -p dinet-openai --features p2p`.
Без фичи `p2p` флаги завершают запуск явной ошибкой, а не тихо
игнорируются.

Путь запроса:

1. HTTP-запрос разобран и проинструктирован (`tools` уже в messages);
2. `SwarmAsk` → JSON (только messages/prompt, `suffix` и параметры
   генерации) → подписанный кадр `InferAsk` (0x5E) → broadcast в канал 12;
3. узел с `--swarm-serve` дедуплицирует `(sender, req_id)`, считает
   локальной моделью и публикует `InferReply` (0x5F) **адресно**
   запросившему;
4. первый ответ будит ожидающего; остальные игнорируются;
5. нет ответа за `--swarm-timeout-ms` (по умолчанию 15000) → локальный
   fallback с причиной.

Ограничения v0: первый ответивший выигрывает, выбора по репутации или
качеству нет; запрос видит любой участник канала (но получает только
текст запроса, без памяти/файлов/ключей); шифрование транспортное
(Noise), не end-to-end; повторная публикация идёт с тем же `req_id` и не
запускает вторую генерацию; явные `--swarm-peer` переподключаются после
10 с тишины канала (рестарт соседа не требует рестарта клиента).

Провенанс в JSON-ответе (при `--swarm`; без сети форма v2a не меняется):

```json
"dinet": {
  "network": "swarm",
  "peer": "2950fd579b21d088",
  "model": "qwen1.5b",
  "backend": "llama.cpp"
}
```

```json
"dinet": {
  "network": "local-fallback",
  "reason": "рой не ответил за 3000 мс"
}
```

`model` в верхнем уровне ответа остаётся **локальным** id: клиент
подключался к этому серверу. Фактическая удалённая модель и бэкенд —
только в `dinet`; `usage` — реальные токены удалённой модели. В SSE
провенанс стоит в финальном чанке с `finish_reason`; удалённый ответ
буферизуется и отдаётся чанками, потому что токен-поток живёт в процессе,
который сгенерировал текст.

### Что явно отклоняется

- `functions`, `function_call` — устаревший формат; используйте
  `tools`/`tool_choice`;
- `tool_choice=required` и именованный `tool_choice` — v2c;
- `tools` в `/v1/completions`;
- `tools` не массив, больше 32 функций, повтор имени, имя не
  `[A-Za-z0-9_-]{1,64}`, `parameters` не объект, суммарные схемы
  длиннее 32 768 символов;
- роль `tool` без `tool_call_id`, `tool_calls` без `id`/`function.name`,
  `arguments` не JSON-объект;
- `n > 1` — отдаётся один вариант;
- `response_format` кроме `text` — JSON-режим в v2c;
- `prompt` массивом, пустой `prompt`, `prompt` длиннее 32 768 символов;
- `suffix` без FIM-токенов у модели; при `--swarm` — только если рой не
  ответил и локальная модель тоже без FIM;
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
# без сети
cargo build --release -p dinet-openai
# с роем (libp2p)
cargo build --release -p dinet-openai --features p2p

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

Рой (только с фичей `p2p`):

```
--swarm                спрашивать рой (fallback локальный)
--swarm-serve          принимать чужие InferAsk (compute-вклад)
--swarm-listen ADDR    мост: ip:порт или multiaddr (127.0.0.1/tcp/0)
--swarm-peer ADDR      явный сосед, можно повторять (mDNS — авто)
--swarm-timeout-ms N   ожидание ответа, 100..600000 (15000)
--swarm-seed PATH      ключ узла (~/.local/share/dinet/openai-swarm.seed)
```

Два процесса на одной машине: B считает Qwen и отдаёт compute, A
(например, toy) спрашивает рой и получает ответ Qwen. HTTP-порт и порт
моста — разные.

```bash
# B: модель + приём запросов
./target/release/dinet-openai \
  --model ~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf --model-name qwen1.5b \
  --listen 127.0.0.1:8788 --max-tokens 160 --threads 2 --ctx 2048 \
  --swarm-serve --swarm-listen /ip4/127.0.0.1/tcp/9888 \
  --swarm-seed /tmp/swarm-b.seed

# A: toy + запросы в рой
./target/release/dinet-openai \
  --listen 127.0.0.1:8787 \
  --swarm --swarm-listen /ip4/127.0.0.1/tcp/9887 \
  --swarm-peer 127.0.0.1:9888 --swarm-timeout-ms 15000 \
  --swarm-seed /tmp/swarm-a.seed
```

`--listen 0.0.0.0:8787` по-прежнему завершается ошибкой: HTTP-сервер не
выходит в сеть. В сеть выходит только мост роя, и только когда задан
`--swarm` или `--swarm-serve`.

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

# tools: модель возвращает tool_calls, исполняет клиент
curl http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Какая погода в Париже?"}],
       "tools":[{"type":"function","function":{
         "name":"get_weather","description":"Погода в городе",
         "parameters":{"type":"object",
           "properties":{"city":{"type":"string"}},"required":["city"]}}}],
       "tool_choice":"auto","temperature":0,"max_tokens":96}'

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
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Погода в городе",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]
r = client.chat.completions.create(
    model="qwen2.5-1.5b-instruct-q4_k_m",
    messages=[{"role": "user", "content": "Какая погода в Париже?"}],
    tools=tools,
)
call = r.choices[0].message.tool_calls[0]
print(call.function.name, call.function.arguments)

# результат инструмента возвращается историей
r2 = client.chat.completions.create(
    model="qwen2.5-1.5b-instruct-q4_k_m",
    messages=[
        {"role": "user", "content": "Какая погода в Париже?"},
        {"role": "assistant", "content": None,
         "tool_calls": [call.model_dump()]},
        {"role": "tool", "tool_call_id": call.id, "content": "+21 °C, ясно"},
        {"role": "user", "content": "Ответь одним предложением."},
    ],
    tools=tools,
)
print(r2.choices[0].message.content)
```

SDK также прочитал SSE с `tool_calls` и usage, принял
`client.completions.create(..., suffix=...)` без стрима и со стримом и
вернул `NotFoundError` со `status_code=404` на чужую модель.
Continue/Cline/Aider живьём **ещё не проверены** — это следующий
критерий, а не заявленное свойство v2a.

## 4. Живая проверка 2026-12-09

Хост: Linux x86_64, i7-11800H; `dinet-openai` release; Qwen2.5-1.5B
Instruct Q4_K_M, `ctx=2048`, серверный `max_tokens=160`, `temp=0.2`,
bearer-токен.

Базовый v1 (сохранён): чат SSE «Столица Франции?» → `"Париж"`,
`finish_reason="stop"`, usage 23/3/26; `stop=["."]` и `max_tokens=4`
ведут себя как раньше; FIM-токены Qwen специальные, но instruct-модель
повторяет функцию вместо заполнения середины; SmolLM2-135M получает
400 на `suffix`.

Tools, официальный SDK:

- non-stream «Какая погода в Париже?» → `finish_reason="tool_calls"`,
  `content=null`, `get_weather({"city":"Париж"})`,
  usage 166/15/181.
- tool-result loop: ответ `"+21 °C, ясно"` → модель вернула
  `"В Париже сейчас +21 °C, с ясной погодой."`, `finish_reason="stop"`,
  usage 221/20/241. История `assistant.tool_calls` + роль `tool`
  прошла через chat-template.
- вопрос без инструмента «Сколько будет 2+2?» при тех же `tools` →
  `"4"`, `finish_reason="stop"`, вызовов нет, usage 165/1/166.
- SSE с `tools`: роль → один чанк `tool_calls` целиком
  (`get_weather({"city":"Tokyo"})`) → `finish_reason="tool_calls"` →
  usage 167/14/181 → `[DONE]`.
- SSE без `tools`: 29 текстовых чанков, то есть настоящий поток не
  сломан.
- `tool_choice="none"`: вызовов нет; текст ответа не проверялся на
  факты (модель без инструментов «вспомнила» погоду).
- сырой SSE на «Какая погода в Каире?»: `{"city":"Каир"}` в
  `tool_calls`, затем finish/usage/`[DONE]`.

Отказы (сырой HTTP): `tools` в `/v1/completions` → 400
`invalid_request_error`; имя `"bad name"` → 400; `tool_choice=required`
и именованный `tool_choice` → 400 с явным «не поддержано в v2a».
`/health` отдаёт `"api":"v2a"`.

### Swarm, два процесса (v2b)

Хост тот же. A — `dinet-openai` без модели (toy), HTTP 8787, мост 9887,
`--swarm --swarm-peer 127.0.0.1:9888 --swarm-timeout-ms 20000/3000`.
B — Qwen2.5-1.5B-Instruct Q4_K_M, HTTP 8788, мост 9888,
`--swarm-serve` (без `--swarm`). Разные seed-файлы, оба процесса —
release-сборка с `--features p2p`.

- `GET /health` A: `"network":"swarm","swarm_serve":false`; B:
  `"network":"off","swarm_serve":true`. `/v1/models` показывает те же
  поля в `dinet`.
- Чат через рой: «Столица Франции? Ответь одним словом.» → `"Париж"`,
  usage 23/3/26, 0.44 с, `dinet.network="swarm"`, peer
  `2950fd579b21d088`, model `qwen1.5b`, backend `llama.cpp`. Локальная
  toy-модель такого ответа дать не может — ответ действительно удалённый.
- Tools через рой: `tools=[get_weather]` → `finish_reason="tool_calls"`,
  `get_weather({"city":"Париж"})`, usage 175/15/190, 2.34 с. Инструкция
  tools добавляет system-ход на A, B видит его в messages и отвечает
  `<tool_call>`, A разбирает вызов.
- SSE через рой: 5 событий (роль → контент → finish с `dinet` → usage →
  `[DONE]`), usage 23/12/35, 0.93 с. Контент удалённого ответа
  буферизован и порезан на чанки; `[DONE]` и форма чанков — как в v2a.
- FIM через рой: `prefix`/`suffix` уходят в `InferAsk`, B строит
  FIM-промпт своей модели, A получает `text_completion` с
  `dinet.network="swarm"`, usage 20/25/45, 1.56 с. Качество заполнения —
  ограничение instruct-модели (см. §6), не транспорта.
- Fallback: B остановлен, A перезапущен с `--swarm-timeout-ms 3000`.
  Ответ пришёл от локальной toy-модели за 3.01 с с
  `dinet.network="local-fallback"`,
  `reason="рой не ответил за 3000 мс"`; статус 200, не 500.
- Переподключение: B запущен снова; после 10 с тишины A повторно
  dial'ит явного соседа, и следующий запрос снова идёт через рой
  (`dinet.network="swarm"`). Рестарт B не потребовал рестарта A.
- Контроль согласий: у B `--swarm` выключен — он не спрашивает никого,
  хотя обслуживает чужие запросы; у A `--swarm-serve` выключен — он
  только спрашивает. Оба поведения видны в `/health`.

Тела запросов/ответов на проводе — только messages/prompt и параметры
генерации; память, документы, seed-файлы и ключи в `InferAsk` не
попадают. Логи процессов содержат только метаданные (peer, статус,
длительность), не текст.

## 5. Тесты

`cargo test -p dinet-openai` — 28 тестов без модели и сети:

- JSON-парсер: вложенность, экранирование, `\uXXXX`, суррогатные пары,
  ограничение глубины, отклонение мусора;
- JSON-рендер: компактная сериализация, целые числа, round-trip;
- разбор chat-запроса: валидные поля, `stream`, `stream_options`,
  явные отказы (`n`, `response_format`, лимиты, роли, отсутствие
  user-хода);
- tools: разбор схем, инъекция system-инструкции, `tool_choice`
  `auto`/`none`, история `assistant.tool_calls`, роль `tool`,
  отказы на кривые схемы/имена/`required`/`functions`;
- парсер `<tool_call>`: закрытый и оборванный тег, два блока, текст
  вокруг, `arguments` объектом и строкой, неизвестный инструмент и
  кривые аргументы остаются текстом;
- форма сообщения с `tool_calls` и SSE-дельты;
- разбор completion-запроса: строка `prompt`, `suffix`, стрим,
  отказы на массив/пустой prompt, нестроковый suffix и `tools`;
- форма `/v1/models`, `/health` с `api:v2b`, `network:"off"` и
  `swarm_serve:false`;
- тела роя: roundtrip `SwarmAsk` chat/completion (+suffix), отказы на
  незнакомый kind/роль/лимит `max_tokens`, roundtrip `SwarmReply` с
  честными счётчиками, JSON `local-fallback`/`swarm` провенанса;
- bearer-токен: 401 без/с неверным, 200 с верным; `/health` открыт;
- форма `chat.completion`, `usage`, необязательность `model`,
  404 на чужую модель;
- форма `text_completion` и 400 на `suffix` без FIM (toy);
- SSE чата: роль → контент → finish → usage → `[DONE]`,
  usage-чанк только при `include_usage`; с tools — буферизация и
  отсутствие ложных вызовов;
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

Плюс `cargo test -p dinet-proto` — 6 тестов, включая roundtrip
`InferAsk`/`InferReply` в общем наборе типов; `cargo clippy -p
dinet-openai --features p2p --all-targets -- -D warnings` — чисто.

## 6. Ограничения v2b

1. **Tools — промпт-протокол, не нативный function calling.**
   llama.cpp 0.1.160 не передаёт `tools` в шаблон; сервер добавляет
   инструкцию сам. Модель может её проигнорировать, вызвать не тот
   инструмент или вернуть кривой JSON. Валидация — имя + объект
   аргументов, без JSON Schema.
2. **Сеть — только по явному согласию и только по запросу.** При
   `--swarm` запрос сначала уходит в рой; при молчании отвечает локальная
   модель. Выбора узла по репутации/качеству нет: выигрывает первый
   ответ. `--swarm-serve` — отдельное согласие на compute-вклад; без
   обоих флагов поведение полностью локальное (v2a).
3. **Один запрос за раз.** Модель под мьютексом: параллельные запросы
   ждут в очереди; SSE держит модель до `[DONE]`.
4. **Контекст обрезается слева.** При переполнении старые сообщения
   (включая system с инструкцией tools) могут потеряться; лимит `ctx`
   задаётся при старте.
5. **toy-режим — только проверка формы API.** Он отвечает фиксированным
   шаблоном, игнорирует сэмплинг/`max_tokens` (кроме `stop`), не умеет
   tool_calls, а usage — оценка по словам, не токенайзер. SSE в toy
   отдаёт один текстовый чанк. Для GGUF usage считается реальным
   токенайзером llama.cpp, лимиты и `finish_reason` соблюдаются.
6. **FIM — это механизм, а не качество.** API строит правильный
   FIM-промпт, но заполнение зависит от модели: Qwen2.5-1.5B-Instruct
   повторяет функцию, SmolLM2 не имеет FIM-токенов. Кодовая модель
   (Qwen2.5-Coder и т.п.) не проверялась.
7. **Completions ограничен.** Одна строка `prompt`, без `echo`,
   `logprobs`, массива промптов, `best_of` и tools.
8. **Нет аккаунтов, биллинга, rate-limit и телеметрии.** Это не
   OpenAI-облако и не многопользовательский сервис.
9. **После начала SSE статус не меняется.** Ошибка генерации приходит
   событием `{"error":...}` и `[DONE]`.
10. **Совместимость неполная.** Официальный OpenAI SDK проверен;
    Continue/Cline/Aider и другие IDE-клиенты — ещё нет.
11. **Рой v0 не выбирает и не проверяет качество.** Первый ответивший
    узел выигрывает; репутация, цена и голосование за модель — v2c.
    Шифрование — транспортное Noise; приложение не шифрует тело
    отдельным ключом. Удалённый узел видит текст запроса (это его работа),
    но не получает память, файлы и ключи вызывающего.
12. **Модель в ответе — локальный id.** Фактическая удалённая модель
    видна только в `dinet.model`; клиенты, которые жёстко проверяют
    `model` на равно исходному, должны смотреть `dinet`.

## 7. Дальше

- **v2c:** именованный `tool_choice`/`required`, `json_object`,
  `n>1`, выбор модели по репутации/качеству и подписанный снапшот;
- **v3:** `/v1/embeddings` для RAG кода и стабильный контракт версии;
- отдельно: живые Continue/Cline/Aider, кодовая FIM-модель и проверка
  tools на второй модели.

Связанные документы: [`docs/ROADMAP.md`](ROADMAP.md) (M5),
[`docs/TARGET.md`](TARGET.md) (сколько узлов нужно),
[`docs/LLM-QUALITY.md`](LLM-QUALITY.md) (качество GGUF).
