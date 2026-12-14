# OpenAI-совместимый API — DI-NET v3

> Версия: 3 · 2026-12-14 · статус: **локальный API; в p2p-сборке сеть
> роя включена по умолчанию; не полная совместимость с OpenAI**.
> Работает без аккаунта и оплаты. SSE-стриминг, `/v1/completions`, FIM,
> `tools`/`tool_calls`, строгий `tool_choice`, JSON-режим и
> `/v1/embeddings` проверены живыми прогонами на Qwen2.5-1.5B и
> SmolLM2-135M; официальный Python SDK OpenAI — на чате. `n>1`, выбор
> узла по репутации, обмен подписанными снапшотами, сеть по умолчанию
> и `--quality-probe`/`--quality-gate` — живыми прогонами; запросы к
> рою — двумя-тремя процессами. Эмбеддинги — локальные, без роя;
> полноценный quality-eval — следующая версия.

## 1. Что работает

Бинарь `dinet-openai` поднимает HTTP-сервер **только на loopback**
(по умолчанию `127.0.0.1:8787`):

| Метод | Путь | Что делает |
|---|---|---|
| `GET` | `/v1/models` | честный список: id, backend, `prompt_mode`, `network` (`off`/`swarm`), `swarm_serve`, `selection`, `known_servers`, `rep_gossip`, `gossip_reporters`, `gossip_peers`, `cost:0`, `quality`, `quality_source`, `quality_gate` |
| `GET` | `/v1/models/{id}` | модель по id или 404 |
| `POST` | `/v1/chat/completions` | чат, `tools`/`tool_calls`, `tool_choice` до именованного, `response_format=json_object`, `n` 1..8; `stream=true` → SSE; при `--swarm` (по умолчанию в p2p-сборке) и `n=1` — запрос в рой |
| `POST` | `/v1/completions` | сырой completion, `n` 1..8; `suffix` → FIM, `stream=true` → SSE; при `--swarm` и `n=1` — запрос в рой |
| `POST` | `/v1/embeddings` | эмбеддинги GGUF для локального RAG: строка или до 64 строк, `float`/`base64`; только на устройстве, toy → 400 |
| `GET` | `/health` | проверка живости; токен не требуется; `"api":"v3"`, `network`, `swarm_serve`, `selection`, `known_servers`, `rep_gossip`, `gossip_reporters`, `gossip_peers`, `quality`, `quality_source`, `quality_gate` |

Общие поля запросов: `model` (необязателен; если задан — должен
совпадать с загруженной моделью), `max_tokens` (или
`max_completion_tokens`), `temperature` (0..2), `top_p` (0..1),
`seed`, `stop` (строка или до 4 строк по ≤128 символов), `n` (1..=8),
`stream`, `stream_options.include_usage`.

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

- `tool_choice`: `auto` (по умолчанию), `none`, `required` и
  именованный `{"type":"function","function":{"name":"..."}}`;
- `required` требует хотя бы один вызов, именованный — только указанную
  функцию; system-инструкция подстраивается под выбор, а ответ
  фильтруется по контракту;
- нарушение контракта — честный `500` с кодом `tool_choice_unmet`, а не
  тихая подмена ответа обычным текстом;
- несколько блоков `<tool_call>` в одном ответе;
- вызов без закрывающего `</tool_call>` — принимается, если JSON
  сбалансирован (Qwen обрывает тег на `stop`);
- `arguments` объектом или строкой с JSON-объектом;
- неизвестный инструмент или кривые аргументы **не** отдаются как
  `tool_calls`: блок остаётся текстом в `content`, чтобы клиент не
  получил вызов, который не сможет исполнить.

Ограничения tools:

- качество вызовов зависит от модели: проверена Qwen2.5-1.5B-Instruct;
  маленькие модели могут игнорировать протокол;
- стриминг с `tools` (и с JSON-режимом) буферизован (см. выше);
- параллельные вызовы не гарантируются, хотя парсер принимает несколько
  блоков;
- `strict`-схемы и валидация аргументов по JSON Schema не выполняются;
  контракт `tool_choice` проверяет имя вызова, не аргументы.

### JSON-режим (v2c)

`response_format: {"type":"json_object"}` включает **настоящее
ограничение декодера**, а не только просьбу в промпте: для GGUF-модели
`dinet-llama` добавляет GBNF-грамматику llama.cpp, которая маскирует
логиты всего, что не продолжает один JSON-объект. Модель физически не
может выдать markdown, пояснение или текст вокруг JSON.

```json
{
  "model": "qwen2.5-1.5b-instruct-q4_k_m",
  "messages": [{"role": "user",
    "content": "Столица Франции. Верни JSON с полями city и country."}],
  "response_format": {"type": "json_object"},
  "max_tokens": 120,
  "temperature": 0
}
```

Фрагмент живого ответа на Qwen2.5-1.5B Q4:

```json
"message": {"role": "assistant",
            "content": "{\"city\":null,\"country\":\"France\"}"},
"finish_reason": "stop",
"usage": {"prompt_tokens": 70, "completion_tokens": 9, "total_tokens": 79}
```

Честные ограничения:

- грамматика структурная: объект валиден, но поля и значения не
  проверяются по схеме (`json_schema` не поддержан);
- JSON компактный, без пробелов: это проверенная `json.gbnf` из
  llama-cpp-2, а не «красивый» вывод;
- если `max_tokens` оборвал объект, ответ не выдаётся как валидный:
  нестрим → `500 invalid_json`, SSE → событие `{"error":...}` и
  `[DONE]`;
- toy-бэкенд без удалённого GGUF-ответа → `400 unsupported_parameter`
  (у toy нет грамматики); если JSON посчитал удалённый GGUF-узел роя —
  ответ проходит;
- `tools` + `json_object` несовместимы (вызов инструмента — не
  JSON-объект сообщения) → `400` до генерации;
- в `/v1/completions` `response_format=json_object` отклоняется: режим
  только для чата; `text` принимается как no-op;
- SSE с JSON буферизуется: чанки отдаются после проверки объекта.

Историческая заметка: первый живой прогон падал с
`GGML_ASSERT(!stacks.empty())` в llama.cpp. Причина — генератор вызывал
`accept` после `sample`, хотя `llama_sampler_sample` уже принимает
выбранный токен; грамматика отвергала повторный символ и оставляла
пустой стек. Двойной accept убран; грамматика проверена gated-тестом на
SmolLM2-135M и живьём на Qwen2.5-1.5B.

### Несколько вариантов (v2d)

`n` (1..=8, по умолчанию 1) возвращает несколько независимых ответов.
Генерация **последовательная**, не параллельная: слабый узел не получает
`n` одновременных контекстов. При `n>1` запрос не уходит в рой, даже с
`--swarm`: протокол v2b возвращает один ответ, и гонка «первый
ответивший» не даёт честных вариантов. Если сеть была включена,
провенанс — `dinet.network="local-fallback"` с причиной `n>1`, а не
тихая подмена; без `--swarm` форма ответа прежняя.

- без стрима: `choices` длины `n` с `index` 0..n-1, у каждого свой
  `finish_reason`; `usage.prompt_tokens` считается один раз,
  `completion_tokens` — сумма по вариантам (как у OpenAI);
- SSE: варианты буферизуются и отдаются последовательно, каждый со своим
  `index`; `usage` — один чанк в конце;
- `seed`: вариант `i` получает `seed+i`, иначе при фиксированном seed
  ответы были бы одинаковыми; без seed — обычная случайная выборка;
- `tools`/`json_object`: контракт проверяется для каждого варианта;
  нарушение любого — 500 / SSE-error, без частичного ответа;
- предел 8 — защита от случайного `n=128` на локальной модели; больше —
  явный 400.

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

### Эмбеддинги (v3)

`POST /v1/embeddings` считает векторы **на этом устройстве** (рой в
них не участвует) для локального RAG кода. Работает только с GGUF;
toy-режим получает честный `400 unsupported_parameter`, а не
псевдовектор из хеша.

```json
{"model": "smollm2-135m-q8_0",
 "input": ["fn main() {}", "pub fn helper() {}"],
 "encoding_format": "float"}
```

- `input` — непустая строка или массив до 64 непустых строк; каждая
  ≤32 768 символов и ≤`--ctx` токенов. Пустые строки и массивы
  токенов отклоняются (`400 invalid_input`), а не токенизируются за
  клиента.
- `encoding_format` — `float` (по умолчанию) или `base64`
  (little-endian f32). `dimensions` и `user` отклоняются явно:
  размерность задаёт модель, аккаунтов и идентификаторов нет.
- `model` необязателен; чужой id — `404 model_not_found`.

Ответ — OpenAI-форма:

```json
{"object":"list","data":[
  {"object":"embedding","index":0,"embedding":[0.01,-0.02,0.03]},
  {"object":"embedding","index":1,"embedding":[0.03,0.01,-0.01]}],
 "model":"smollm2-135m-q8_0",
 "usage":{"prompt_tokens":34,"total_tokens":34}}
```

Вектор — **mean pooling последних скрытых состояний** модели
(llama.cpp `LLAMA_POOLING_TYPE_MEAN`) с L2-нормализацией; норма ≈ 1.
Это не сертифицированный sentence-embedding и не обученный ретривер:
качество семантики зависит от чат-модели. Живой замер Qwen2.5-1.5B-
Instruct разделил родственный код и посторонний текст (косинус 0.974
против 0.217); у SmolLM2-135M разделение слабее (0.995 против 0.828),
хотя форма и норма верны. `usage` — реальные токены токенизатора, не
оценка по словам. Пачка считается последовательно в одном контексте,
KV-кэш очищается между текстами; ошибка входа — `400`, сбой llama.cpp
— `500`.

### Сеть роя (v2b; v2g — включена по умолчанию в p2p-сборке)

В сборке `--features p2p` сеть — часть обычного запуска, а не
отдельный режим: узел спрашивает рой и принимает чужие запросы. Оба
согласия выключаются независимо, явными флагами:

- `--swarm` / `--no-swarm` — спрашивать ли рой до локальной модели
  (по умолчанию **ВКЛ** в p2p-сборке); при молчании роя отвечает
  локальная модель (fallback), запрос не падает;
- `--swarm-serve` / `--no-swarm-serve` — принимать ли чужие `InferAsk`
  и считать их своей моделью (compute-вклад; по умолчанию **ВКЛ**);
  можно оставить запросы в рой, но не принимать чужие;
- `--swarm-select broadcast|reputation` — как выбирать получателя
  (по умолчанию `broadcast`, поведение v2b не меняется);
- `--swarm-tries N` — сколько известных узлов максимум перебрать в
  `reputation` (1..4, по умолчанию 2);
- `--rep-gossip` / `--no-rep-gossip` — обмениваться подписанными
  снапшотами наблюдений (канал 13, требует `--swarm`; **opt-in**, по
  умолчанию выключено).

Чтобы вернуть полностью локальное поведение v2a, достаточно
`--no-swarm --no-swarm-serve` (или собрать без `p2p`). Сборка с сетью:
`cargo build --release -p dinet-openai --features p2p`. Без фичи `p2p`
сетевые флаги завершают запуск явной ошибкой, а не тихо игнорируются.

Путь запроса:

1. HTTP-запрос разобран и проинструктирован (`tools` уже в messages);
2. `SwarmAsk` → JSON (только messages/prompt, `suffix`, параметры
   генерации и флаг `json`) → подписанный кадр `InferAsk` (0x5E) →
   broadcast в канал 12 (или адресно выбранному узлу в `reputation`);
3. узел с `--swarm-serve` дедуплицирует `(sender, req_id)`, считает
   локальной моделью и публикует `InferReply` (0x5F) **адресно**
   запросившему;
4. первый ответ будит ожидающего; остальные игнорируются;
5. нет ответа за `--swarm-timeout-ms` (по умолчанию 15000) → локальный
   fallback с причиной.

Ограничения v0: первый ответивший выигрывает (если не включён
`reputation`); запрос видит любой участник канала (но получает только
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
  "backend": "llama.cpp",
  "selected_by": "broadcast"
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

### Выбор узла и подписанный снапшот (v2e)

`--swarm-select reputation` — не «доверие к модели», а локальная память
о том, кто из узлов уже отвечал **этому клиенту**:

- счёт узла: `3*ok − 2*fail` (успешный ответ / ошибка или таймаут на
  адресный запрос), затем свежесть последнего успеха; узлы без успехов
  кандидатами не считаются;
- запрос идёт адресно лучшему: тот же `InferAsk`, но в тему
  `dinet/v0/12/t{peer_hex}`; ответ принимается только от выбранного
  ключа (подпись кадра проверена мостом);
- при молчании/ошибке — следующий известный, всего до
  `--swarm-tries`; общий таймаут делится между попытками;
- известных узлов нет (первый запуск, пустой/битый снапшот) — **одна**
  broadcast-разведка, чтобы выучить ответившего; провенанс
  `selected_by="broadcast-discovery"`;
- если не ответил никто — локальный fallback, а не 500.

Наблюдения сохраняются в `*.rep.json` рядом с `--swarm-seed`
(`openai-swarm.seed` → `openai-swarm.rep.json`). Файл подписан ed25519
ключом узла, пишется атомарно (tmp + rename), при загрузке проверяются
версия, `node` и подпись. Подмена, чужой seed и мусор игнорируются с
предупреждением в журнал, сервер стартует с пустой картой. В снапшоте
нет промптов/ответов/ключей — только публичные id узлов, счётчики,
время, задержка и имена model/backend.

Это **локальный** снапшот: файл сам по себе не летает по сети и не
является консенсусом, сертификатом качества или защитой от сибиллы.
Обмен такими снапшотами (`--rep-gossip`) — ниже; измеренное качество —
`--quality-probe` (ниже). `GET /v1/models` показывает это честно:
`cost:0` (биллинга нет), `quality:null` и
`quality_source:"not-measured"`, пока зонд не запускали (качество
удалённой модели не измерялось), `known_servers` — сколько узлов уже
ответили, `selection` — текущий режим.

Пример (2026-12-12, A — toy на 8787, B — Qwen2.5-1.5B на 8788):

```json
"dinet": {
  "network": "swarm",
  "peer": "c5dd66fa58c18d9f",
  "model": "qwen1.5b",
  "backend": "llama.cpp",
  "selected_by": "reputation"
}
```

### Обмен наблюдениями (v2f)

`--rep-gossip` — отдельное согласие: без него узел не публикует и не
принимает снапшоты (проверено живьём: `gossip_reporters` остаётся 0).

- каждый узел публикует в канал 13 кадром `RepGossip` (0x60) **свой**
  подписанный снапшот — те же байты, что лежат в `*.rep.json`; не чаще
  одного раза в 30 секунд и только когда есть успешные наблюдения;
- принимается только снапшот, подписанный **тем же ключом**, что подписал
  кадр; переслать чужой снапшот как свой нельзя;
- от одного репортёра хранится только строго более новый `updated`;
  память ограничена 64 репортёрами (вытесняется самый старый);
- чужие отчёты — это **подсказка, а не доказательство**: вклад одного
  репортёра по одному узлу обрезается до 4 успехов/ошибок, суммарный
  счёт всех репортёров — до ±24. Локально проверенный узел всегда выше;
  gossip-кандидат проверяется обычным адресным `InferAsk`;
- выбранный по подсказке узел помечается `selected_by="gossip"`;
- принятые снапшоты живут только в памяти: рестарт начинает с локальной
  истории, а не с чужих заявлений; в наш подписанный файл они не
  попадают никогда.

Поля `/v1/models` и `/health`: `rep_gossip` (согласие), `gossip_reporters`
(сколько чужих снапшотов принято), `gossip_peers` (сколько узлов имеют
положительные «услышанные» наблюдения). `quality` не меняется от
gossip: наблюдение «ответил» — не измерение качества, поэтому без
`--quality-probe` там по-прежнему `null`.

Живая проверка 2026-12-12 (S — Qwen2.5-1.5B с `--swarm-serve`; B и A —
toy-клиенты с `--swarm --rep-gossip --swarm-select reputation`, у A
свежий seed без локальной истории):

- B спросил S через `broadcast-discovery` → «Париж» за 449 мс и
  опубликовал свой снапшот;
- A до любого запроса: `known_servers:0`, `gossip_reporters:1`,
  `gossip_peers:1`;
- первый запрос A → «Берлин» за 440 мс, `selected_by="gossip"`,
  локальной разведки не было; после ответа `known_servers:1`;
- B перезапущен: снапшот загружен по подписи, запрос → «Рим» через
  `reputation`, опубликован новый снапшот; узел C без `--rep-gossip`
  ничего не принял (`gossip_reporters:0`);
- `--rep-gossip` без `--swarm` → явная ошибка запуска.

### Качество модели и гейт роли (v2g)

`quality` в API — не self-report и не обещание «модель хорошая», а
результат маленького локального зонда на **загруженной** модели:

- `--quality-probe` — при старте прогнать 9 фиксированных rule-based
  задач (grounded / unknown / instruction) и показать сводку в
  `/health` и `/v1/models`;
- `--quality-gate N` — включать роль `--swarm-serve` только при
  `pass >= N` (1..9); требует `--model` и `--swarm-serve`;
- `--quality-out PATH` — записать полный JSON зонда (совместим с
  `llm-quality --json`), включая ответы и метаданные хоста.

Сводка в API:

```json
"quality": {
  "source": "rule-based-smoke-9",
  "schema": "dinet-llm-quality/v0",
  "not_benchmark": true,
  "pass": 2,
  "clean": 2,
  "total": 9,
  "model": "smollm2-135m-q8_0",
  "model_sha256": "5a13…ba83",
  "measured_at": 1797180435
},
"quality_source": "rule-based-smoke-9",
"quality_gate": {"required": 9, "pass": 2, "total": 9, "ok": false}
```

Без зонда — честно `"quality":null`, `"quality_source":"not-measured"`,
`"quality_gate":null`. `pass` — сколько задач решено, `clean` — сколько
решено без подмешивания обманки; `not_benchmark:true` запрещает
выдавать эти числа за бенчмарк. Зонд детерминированный (`temp=0`), сеть
не использует и измеряет только локальную модель: это не оценка
удалённых узлов роя.

Гейт влияет **только на роль сервера**: при провале узел не принимает
чужие `InferAsk`, но локальный чат и запросы к рою продолжают работать.
Живая проверка 2026-12-13 на SmolLM2-135M Q8_0: `rule-pass 2/9`;
`--quality-gate 9` выключил `swarm_serve`, `/health` показал
`quality_gate.ok=false`. Подробности задач и baseline —
[`docs/LLM-QUALITY.md`](LLM-QUALITY.md).

### Что явно отклоняется

- `functions`, `function_call` — устаревший формат; используйте
  `tools`/`tool_choice`;
- `tool_choice` без `tools`, с незнакомой функцией или `type` не
  `function`;
- `tools` в `/v1/completions`;
- `tools` не массив, больше 32 функций, повтор имени, имя не
  `[A-Za-z0-9_-]{1,64}`, `parameters` не объект, суммарные схемы
  длиннее 32 768 символов;
- роль `tool` без `tool_call_id`, `tool_calls` без `id`/`function.name`,
  `arguments` не JSON-объект;
- `n` вне 1..=8 (`0`, `9`, строка) — варианты считаются
  последовательно, без параллельных контекстов;
- `response_format` кроме `text`/`json_object`; `json_schema` не
  поддержан;
- `response_format=json_object` в `/v1/completions` — только чат
  (`text` — no-op);
- `tools` + `json_object` — несовместимы;
- `json_object` на toy-бэкенде без ответа GGUF-узла роя;
- `prompt` массивом, пустой `prompt`, `prompt` длиннее 32 768 символов;
- `suffix` без FIM-токенов у модели; при `--swarm` — только если рой не
  ответил и локальная модель тоже без FIM;
- `stream` не bool, `stream_options` не объект,
  `include_usage` не bool;
- `max_tokens` больше контекста, пустой `stop`, больше 4 стоп-строк;
- embeddings: пустой `input`, пустая строка, >64 строк, строка >32 768
  символов, вход длиннее `--ctx` токенов, массив токенов,
  `dimensions`, `user`, `encoding_format` кроме `float`/`base64`.

Неизвестные поля запроса в чате/completions игнорируются — так
OpenAI-клиенты переживают свои необязательные расширения. В
embeddings явно неподдержанные `dimensions`/`user` не игнорируются:
это изменило бы контракт ответа, поэтому лучше честный `400`.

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
--swarm-listen ADDR    мост: auto (loopback + LAN, по умолчанию) |
                       ip:порт | multiaddr
--swarm-peer ADDR      явный сосед, можно повторять (mDNS — авто)
--swarm-timeout-ms N   ожидание ответа, 100..600000 (15000)
--swarm-seed PATH      ключ узла (~/.local/share/dinet/openai-swarm.seed)
```

`auto` поднимает отдельный TCP-листенер на loopback и на каждом
поднятом не-loopback IPv4-интерфейсе: libp2p-mdns игнорирует loopback и
отдаёт соседу только адрес того интерфейса, на который пришёл запрос.
Поэтому `0.0.0.0` здесь недостаточно. Для строго локального моста:
`--swarm-listen /ip4/127.0.0.1/tcp/0`; для фиксированного адреса —
`--swarm-listen /ip4/192.168.0.14/tcp/9888`. HTTP API при этом всегда
остаётся loopback-only.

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
и именованный `tool_choice` тогда, в v2a, → 400 с явным «не
поддержано» (в v2c они работают, см. ниже). `/health` тогда отдавал
`"api":"v2a"`.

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

### JSON и строгий tool_choice (v2c)

Хост тот же, 2026-12-10. B — Qwen2.5-1.5B-Instruct Q4_K_M на 8788; A —
toy на 8787 с `--swarm --swarm-peer 127.0.0.1:9888`; отдельный toy без
сети — на 8786. Все процессы — release, `--features p2p`.

- JSON локально: «Столица Франции…» + `response_format=json_object`,
  `temp=0`, `max_tokens=120` → `finish_reason="stop"`, контент
  `{"city":null,"country":"France"}`; `json.loads` принял объект;
  usage 70/9/79. Значения не проверялись по схеме — грамматика
  структурная.
- SSE JSON: «Столица Японии» → один content-чанк
  `{"city":null,"country":"Japan"}`, finish-чанк, usage-чанк 70/9/79,
  `[DONE]`. Поток буферизован, форма чанков как в v2a.
- `tool_choice=required`: «Какая погода в Париже?» → `finish_reason`
  `tool_calls`, `content=null`, `get_weather({"city":"Париж"})`,
  usage 184/15/199.
- именованный `tool_choice` `get_weather` при двух инструментах →
  `get_weather({"city":"Paris"})`, `finish_reason="tool_calls"`.
- именованный `tool_choice` `get_time` (модель вызвала `get_weather`) →
  `500 tool_choice_unmet`, без подмены ответа.
- toy без сети + `json_object` → `400 unsupported_parameter` до
  генерации.
- JSON через рой: A (toy, `--swarm`) → B (Qwen, `--swarm-serve`) →
  контент `{"city":null,"country":"Germany"}`, `finish_reason="stop"`,
  `dinet.network="swarm"`, peer `74d561aa2177a778`, model `qwen1.5b`,
  backend `llama.cpp`, usage 71/9/80. В `InferAsk` уходит только флаг
  `json:true`, грамматика применяется на узле с GGUF.
- SSE JSON через рой: контент-чанк, finish-чанк с `dinet`, `[DONE]`.
- `/v1/completions` + `response_format=json_object` → `400
  invalid_request_error`; `text` — no-op (принимается).
- Логи A/B: ни одного `GGML_ASSERT`; после исправления двойного accept
  грамматика стабильна.

### Несколько вариантов (v2d)

Хост тот же, 2026-12-12; B — Qwen2.5-1.5B Q4_K_M на 8788, A — toy с
`--swarm` на 8787 (соседей нет).

- chat `n=2`, `temp=0.8`, `max_tokens=32` → два выбора `"Берлин"`,
  `finish_reason="stop"`, usage 29/6/35: промпт посчитан один раз,
  completion — 3+3.
- SSE `n=2`, `temp=0.9` → чанки с `index` 0 и 1, по finish-чанку на
  вариант, usage 23/8/31, `[DONE]`.
- completions `n=2`, `temp=0.5`, `max_tokens=12` → «…Реймс…» и
  «…Париж…», оба `finish_reason="length"`, usage 8/24/32 (12+12).
- `seed=2026`, `temp=0.9`, `n=2`: два прогона дали одинаковую пару
  («Допустим, случайное число», «53») — seed воспроизводим, а варианты
  различаются за счёт `seed+i`.
- `n=9` → `400` «допустимо 1..8 (генерация последовательная)».
- toy с `--swarm`, `n=2` → ответ за 25 мс, `dinet.network=
  "local-fallback"`, причина `n>1: варианты считает локальная модель
  последовательно`; рой не спрашивался.
- логи A/B: без `GGML_ASSERT` и паник.

### Выбор узла по репутации (v2e)

Хост тот же, 2026-12-12; B — Qwen2.5-1.5B Q4_K_M с `--swarm-serve` на
8788; A — toy с `--swarm` на 8787, seed и снапшот в `/tmp/opencode`.

- первый запрос в режиме `broadcast`: `"Париж"` за 445 мс,
  `selected_by="broadcast"`, `known_servers` 0→1; появился
  `v2e-a.rep.json` (420 Б) с подписью, `ok=1`, latency 435 мс.
- рестарт A с `--swarm-select reputation`, тот же seed: журнал
  `репутация 1 узлов ... (подпись ок)`; запрос → `"Берлин"` за 479 мс,
  `selected_by="reputation"`, снапшот `ok=2`.
- B остановлен, A с `--swarm-timeout-ms 3000`: toy-fallback за 3009 мс,
  `dinet.network="local-fallback"`, причина `репутация: 1 известных
  узлов не ответили (рой не ответил за 3000 мс)`; в снапшоте `fail=1`.
- B поднят: первый запрос сразу после рестарта ещё попал в окно
  redial (10 с) и дал fallback; после redial — `"Мадрид"` за 436 мс,
  снова `selected_by="reputation"`. Это честное ограничение
  переподключения, не «магия».
- подмена `ok:3` → `ok:9` в файле: рестарт A пишет `подпись не
  сходится`, `known_servers=0`; следующий запрос —
  `selected_by="broadcast-discovery"`, снапшот перезаписан honest
  `ok=1`.
- логи A/B: без паник и `GGML_ASSERT`.

### Эмбеддинги (v3, 2026-12-14)

Release-сборка `cargo build --release -p dinet-openai --features p2p`;
запуск с `--no-swarm --no-swarm-serve --ctx 512`, чтобы замер был
локальным. Запрос:

```bash
curl -s http://127.0.0.1:8787/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"smollm2-135m-q8_0","input":["fn main() {}","pub fn main() {}"],"encoding_format":"float"}'
```

- SmolLM2-135M Q8_0: размерность 576, норма 1.000000, usage 11
  токенов на строку; одиночный запрос — медиана 27,1 мс (5 прогонов,
  min 25,8 / max 28,5), пачка из 3 — 105 мс, usage 60; повтор
  бит-в-бит; base64 совпал с float; косинус «родственный код» 0.9954
  против «посторонний текст» 0.8277.
- Qwen2.5-1.5B-Instruct Q4_K_M: размерность 1536, пачка из 3 — 529 мс,
  одиночный запрос — ~150 мс; косинус 0.9741 против 0.2167.
- Живая валидация: пустая строка, `dimensions`, `user`, массив
  токенов, 65 строк, `encoding_format=hex`, 4001 токен при `ctx=512`,
  чужой `model` — все получили честные `400`/`404`.
- toy-режим на том же бинаре: `400 unsupported_parameter` с текстом
  «укажите --model PATH.gguf»; `/v1/models` без модели показывает
  `api:"v3"` и `backend:"toy"`.

Латентность — локальный quality-eval на конкретной машине (2 потока),
а не публичный бенчмарк; сравнивать её с облачными embeddings нельзя.

## 5. Тесты

`cargo test -p dinet-openai` — 42 теста без модели и сети; с
`--features p2p` — 50 (восемь тестов снапшота, выбора и gossip):

- JSON-парсер: вложенность, экранирование, `\uXXXX`, суррогатные пары,
  ограничение глубины, отклонение мусора;
- JSON-рендер: компактная сериализация, целые числа, round-trip;
- разбор chat-запроса: валидные поля, `stream`, `stream_options`,
  явные отказы (`n`, `response_format`, лимиты, роли, отсутствие
  user-хода);
- tools: разбор схем, инъекция system-инструкции, `tool_choice`
  `auto`/`none`/`required`/именованный, история `assistant.tool_calls`,
  роль `tool`, отказы на кривые схемы/имена/незнакомую функцию/
  `functions`;
- контракт `tool_choice`: `required` без вызова и не тот именованный
  вызов дают ошибку, а не подмену; `none` запрещает разбор вызовов;
- JSON-режим: `response_format=json_object` включает `gen.json` и
  system-инструкцию, `text` не включает, `tools`+JSON → 400;
- `ensure_json_object`: принимает объект (с пробелами), отвергает
  массив, текст вокруг JSON и мусор;
- `n`: разбор 1..8 и отказы 0/9/строки, `seed+i` для вариантов,
  агрегация usage (промпт один раз, completion — сумма);
- `n>1`: два варианта в chat и completions, их `index`;
  SSE-поток с `index` 0 и 1;
- репутация: строгий разбор `--swarm-select`, порядок кандидатов
  (счёт, свежесть, исключение узлов без успехов), подписанный
  снапшот roundtrip, отказ на подмену и чужой seed, отсутствие файла —
  не ошибка;
- v2f gossip: чужой снапшот проверяется его же ключом, подмена
  отвергается; слияние хранит только строго новый `updated`, откат
  не перетирает; вклад репортёра и суммарный счёт обрезаются
  потолками, локально проверенный узел не дублируется gossip-кандидатом;
  при переполнении вытесняется самый старый репортёр;
- парсер `<tool_call>`: закрытый и оборванный тег, два блока, текст
  вокруг, `arguments` объектом и строкой, неизвестный инструмент и
  кривые аргументы остаются текстом;
- форма сообщения с `tool_calls` и SSE-дельты;
- разбор completion-запроса: строка `prompt`, `suffix`, стрим,
  отказы на массив/пустой prompt, нестроковый suffix и `tools`;
- embeddings: строка и массив строк, `float`/`base64`, null-поля;
  отказы на пустой/слишком длинный вход, >64 строк, массив токенов,
  `dimensions`, `user`, чужой `encoding_format`; OpenAI-форма ответа,
  `usage` и байты base64 (little-endian f32); toy → 400, чужая
  модель → 404;
- форма `/v1/models`, `/health` с `api:"v3"` и `dinet.api:"v3"`,
  `network:"off"`,
  `selection`, `known_servers`, `rep_gossip:false`, `gossip_reporters`,
  `cost:0`, `quality:null`, `quality_source:"not-measured"`,
  `quality_gate:null` и `swarm_serve:false`;
- качество и гейт в `/v1/models` и `/health`: измеренные `pass/clean/
  total`, `not_benchmark:true`, `model_sha256` и
  `quality_gate.ok=false` при `pass < required`;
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

Плюс `cargo test -p dinet-llama --lib` — 34 теста, включая 10 тестов
зонда: девять задач, границы `pass/clean`, JSON-сводка и честный
`not_benchmark`, плюс unit-проверку L2-нормализации. FIM, потоковый
UTF-8, JSON-грамматика и эмбеддинги проверяются gated-тестами на
реальной GGUF:

```bash
DI_NET_GGUF=~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  cargo test -p dinet-llama --lib fim_tokens_are_reported_honestly
DI_NET_GGUF=~/models/smollm2-135m-q8_0.gguf \
  cargo test -p dinet-llama --lib fim_tokens_are_reported_honestly
```

Первый прогон проверяет наличие, порядок и специальную токенизацию
FIM; второй — что `fim_prompt` возвращает `None`. Тест
`stream_messages_emits_valid_utf8` на обеих моделях проверяет, что
поток состоит из целых UTF-8-кусков. JSON-грамматика:

```bash
DI_NET_GGUF=~/models/smollm2-135m-q8_0.gguf \
  cargo test -p dinet-llama --lib json_grammar_outputs_object_gated_by_env
```

Он требует, чтобы ответ начинался с `{`, а без обрыва по лимиту — ещё и
закрывался `}`; обрыв по `max_tokens` считается честным. Эмбеддинги:

```bash
DI_NET_GGUF=~/models/smollm2-135m-q8_0.gguf \
  cargo test -p dinet-llama --lib embeddings_are_normalized_deterministic_and_limited_gated_by_env
```

Тест проверяет одну размерность на пачку, конечность значений, норму
≈1, детерминизм повтора, различие разных текстов и отказ на пустой и
слишком длинный (`ctx=128`) вход.

Плюс `cargo test -p dinet-proto` — 6 тестов, включая roundtrip
`InferAsk`/`InferReply` в общем наборе типов; `cargo clippy -p
dinet-openai --features p2p --all-targets -- -D warnings` — чисто.

## 6. Ограничения v3

1. **Tools — промпт-протокол, не нативный function calling.**
   llama.cpp 0.1.160 не передаёт `tools` в шаблон; сервер добавляет
   инструкцию сам. Модель может её проигнорировать, вызвать не тот
   инструмент или вернуть кривой JSON. Контракт `tool_choice`
   проверяется по имени вызова; аргументы по JSON Schema не
   валидируются. Нарушение strict-контракта — `500 tool_choice_unmet`,
   а не выдуманный ответ.
2. **JSON-режим — только структура.** Грамматика гарантирует один
   компактный JSON-объект, но не поля и не значения (`json_schema` не
   поддержан). Обрыв по `max_tokens` даёт `500 invalid_json`/SSE-error,
   а не обрезанный «валидный» JSON. У toy-бэкенда грамматики нет.
3. **Сеть включена по умолчанию в p2p-сборке.** При `--swarm` (ВКЛ)
   запрос сначала уходит в рой; при молчании отвечает локальная модель.
   `--swarm-select reputation` выбирает адресно по **локальным**
   наблюдениям, но это не качество и не глобальный консенсус; по
   умолчанию — прежний broadcast. `--no-swarm` и `--no-swarm-serve`
   выключают запросы и compute-вклад независимо; `--rep-gossip` —
   по-прежнему отдельное opt-in-согласие. Без `p2p`-фичи поведение
   полностью локальное (v2a).
4. **Один запрос за раз.** Модель под мьютексом: параллельные запросы
   ждут в очереди; SSE держит модель до `[DONE]`.
5. **Контекст обрезается слева.** При переполнении старые сообщения
   (включая system с инструкцией tools/JSON) могут потеряться; лимит
   `ctx` задаётся при старте.
6. **toy-режим — только проверка формы API.** Он отвечает фиксированным
   шаблоном, игнорирует сэмплинг/`max_tokens` (кроме `stop`), не умеет
   tool_calls и JSON-грамматику, а usage — оценка по словам, не
   токенайзер. SSE в toy отдаёт один текстовый чанк. Для GGUF usage
   считается реальным токенайзером llama.cpp, лимиты и `finish_reason`
   соблюдаются.
7. **FIM — это механизм, а не качество.** API строит правильный
   FIM-промпт, но заполнение зависит от модели: Qwen2.5-1.5B-Instruct
   повторяет функцию, SmolLM2 не имеет FIM-токенов. Кодовая модель
   (Qwen2.5-Coder и т.п.) не проверялась.
8. **Completions ограничен.** Одна строка `prompt`, без `echo`,
   `logprobs`, массива промптов, `best_of`, JSON-режима и tools.
9. **Нет аккаунтов, биллинга, rate-limit и телеметрии.** Это не
   OpenAI-облако и не многопользовательский сервис.
10. **После начала SSE статус не меняется.** Ошибка генерации приходит
    событием `{"error":...}` и `[DONE]`.
11. **Совместимость неполная.** Официальный OpenAI SDK проверен;
    Continue/Cline/Aider и другие IDE-клиенты — ещё нет.
12. **Рой не проверяет качество и не защищает от сибиллы.** В
    `broadcast` первый ответивший выигрывает; в `reputation` счёт — это
    только «ответил/ошибся/молчал на наш запрос», а не оценка модели.
    Узел может ответить плохим текстом и получить `ok`; накрутка
    возможна, пока запросы идут через него. Цена `0` — не рыночная, а
    отсутствие биллинга. Шифрование — транспортное Noise; приложение не
    шифрует тело отдельным ключом. Удалённый узел видит текст запроса
    (это его работа), но не получает память, файлы и ключи вызывающего.
    Сеть включена по умолчанию, поэтому для полностью локального
    режима нужны явные `--no-swarm --no-swarm-serve` (или сборка без
    `p2p`).
13. **Модель в ответе — локальный id.** Фактическая удалённая модель
    видна только в `dinet.model`; клиенты, которые жёстко проверяют
    `model` на равно исходному, должны смотреть `dinet`.
14. **`n>1` — последовательно и только локально.** Варианты считаются
    один за другим под тем же мьютексом: время растёт примерно линейно,
    параллельной генерации нет. Рой при `n>1` не спрашивается:
    провенанс — `local-fallback` с причиной. Максимум 8 вариантов; SSE с
    `n>1` буферизует каждый вариант перед отдачей (настоящий токен-поток
    остаётся у `n=1`).
15. **Снапшот репутации — наблюдения, а не качество.** Он подписан
    ключом этого узла и защищает от подмены на диске, но не от
    владельца ключа и не от поддельных ответов в сети. `--rep-gossip`
    ограничивает вклад каждого репортёра и суммарный счёт, но
    бесплатные ключи могут предлагать плохих кандидатов: мы их
    проверяем сами, а локальные наблюдения всегда выше. Принятые
    снапшоты не персистятся и не попадают в наш подписанный файл.
    Гейта ролей по общему снапшоту нет: `--quality-gate` смотрит только
    на локальный зонд. После рестарта соседа явный redial ждёт до 10 с
    тишины канала: короткий `--swarm-timeout-ms` может дать один
    честный fallback.
16. **Quality — 9 задач, а не оценка модели.** `--quality-probe`
    проверяет grounded/unknown/instruction на одном языке, одном
    chat-template и фиксированных правилах; RAG-retrieval не
    измеряется. `pass`/`clean` нельзя сравнивать с публичными
    бенчмарками или выдавать за качество LLM в целом. Гейт влияет
    только на приём чужих запросов и не сравнивает соседей: узел с
    высоким локальным smoke не получает автоматического доверия роя.
17. **Эмбеддинги — механика, не обученный ретривер.** Mean pooling
    последних скрытых состояний + L2 — это не модель, обученная на
    парах «запрос → код», и не сертифицированный sentence-embedding.
    Размерность зависит от GGUF, `dimensions` не поддержан; батч
    считается последовательно (один контекст, KV-кэш очищается),
    максимум 64 строки и `--ctx` токенов на строку; массивы токенов и
    `user` отклоняются. Рой эмбеддинги не считает: только это
    устройство, без сетевого вклада. Сравнение качества retrieval на
    реальных репозиториях — отдельная задача, текущие косинусы лишь
    проверяют, что вектор осмысленно разделяет тексты.

## 7. Дальше

- **quality-eval:** факты/галлюцинации/вредность на большем наборе,
  несколько шаблонов и human-judge; гейт ролей по общему снапшоту,
  а не только по локальному smoke;
- **v3 дальше:** маршрутизация код-запросов между fast/quality
  моделями, оценка retrieval на реальном коде, стабильный контракт
  версии; при желании — эмбеддинги в разрешённом рое (сейчас только
  локально);
- отдельно: живые Continue/Cline/Aider, кодовая FIM-модель и проверка
  tools на второй модели.

Связанные документы: [`docs/ROADMAP.md`](ROADMAP.md) (M5),
[`docs/TARGET.md`](TARGET.md) (сколько узлов нужно),
[`docs/LLM-QUALITY.md`](LLM-QUALITY.md) (качество GGUF).
