# Bonsai-compression (MCP)

Локальный MCP-сервер `bonsai-compression` — предварительная компрессия больших документов. Получает
документ (код, HTML, логи, JSON, документацию, текст), разбивает его на
структурные чанки, последовательно обрабатывает их локальной моделью
**Bonsai-8B** через `llama-server` и возвращает компактный структурированный
**residue** объёмом ~2–4 тыс. токенов для передачи основной LLM/агенту.

Исходный документ никуда не отправляется — всё происходит локально на
`127.0.0.1`.

## Область применения (решение от 22.09.2026)

MCP используется **только для компрессии контекста на модели Bonsai-8B-Q1_0**
(`compress_file` / `compress_text` / `inspect_chunks` / `query_file` /
`query_text`). Модель Ternary-Bonsai-2-27B-PQ2_0 протестирована отдельно (9/9
задач, см. `tests/capability/`), но как движок компрессии не используется: при
~59 tok/s prompt-обработки и ~9.9 tok/s генерации она сжимает документ 147K
токенов около 50 минут против 167 секунд у 8B — при одинаковом итоговом residue
2-4K токенов.

## Архитектура

```
compress_file(path) / compress_text(text)      — общий residue документа
query_file(path, query) / query_text(text, query) — только фрагменты по запросу
server_status() / start_server(...)            — состояние и явный запуск модели
        │
        ▼
   MCP-сервер (stdio)            bonsai_compressor/server.py
        │
        ▼
   Orchestrator                  bonsai_compressor/compressor.py
   [compress] read → tokenize → chunk → Bonsai (последовательно) → merge → final
   [query]    read → tokenize → chunk → Bonsai-отбор по запросу → сборка ответа
        │
        ├── tokenization.py      точный /tokenize + LRU-кэш + fallback
        ├── chunking.py          структурный chunking + overlap 400
        ├── prompts.py           шаблоны промптов (ТЗ п.11, query-промпты) + маркеры
        ├── state.py             checkpoints / кэш / runs.jsonl
        ├── document.py          чтение, категории, нормализация, sha256
        ├── config.py            config.yaml + env BCC_*
        ├── errors.py            типы ошибок
        ├── model_server.py      auto-start llama-server + обработчики сбоев
        └── llm_client.py        HTTP-клиент llama-server
```

Ключевой принцип: внешний агент вызывает один инструмент и получает только
итоговый residue + метаданные, а не исходные чанки.

## Установка и зависимости

> **Требование: Windows.** Авто-запуск модели и диагностика порта
> (`bonsai_compressor/model_server.py`) построены на `netstat`/`tasklist`/
> `taskkill`/PowerShell/WMI — POSIX-веток нет. Сам HTTP-клиент и компрессия
> работают на любой ОС, где llama-server уже запущен вручную на настроенном
> порту, но `server_status`/`start_server`/авто-старт рассчитаны на Windows.

```bash
python -m venv .venv
. .venv/Scripts/activate            # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt     # requests, PyYAML, mcp (нужен 2.x)
pip install pytest                  # для тестов
```

### Крупные файлы: модель и бинарники llama.cpp

В репозиторий **не входят** GGUF-модель (~1.1 ГБ) и сборка `llama.cpp`
(~0.6 ГБ): GitHub отклоняет файлы больше 100 МБ. В клонированном репозитории
лежат только README этих каталогов. Проверить, что всё на месте:

```bash
python -X utf8 scripts/fetch_models.py
```

Положить файлы на место — один из трёх способов:

```bash
# 1. Скопировать с локального диска (пути внутри проекта создаются автоматически)
python -X utf8 scripts/fetch_models.py \
    --model-src /path/to/Bonsai-8B-Q1_0.gguf \
    --llama-src /path/to/llama.cpp/bin/cuda

# 2. Собрать llama.cpp самому (нужна CUDA) — см. vendor/llama.cpp/README.md

# 3. Вообще ничего не копировать — указать пути через окружение (PowerShell)
$env:BCC_MODEL_PATH = "D:\path\to\Bonsai-8B-Q1_0.gguf"
$env:BCC_LLAMA_BIN  = "D:\path\to\llama-server.exe"
```

Ожидаемая раскладка (пути в `config.yaml` относительные, раскрываются от корня
репозитория — см. `bonsai_compressor/config.py`):

```text
models/Bonsai-8B/Bonsai-8B-Q1_0.gguf          модель (1.1 ГБ)
vendor/llama.cpp/bin/cuda/llama-server.exe    runtime (0.6 ГБ, CUDA-сборка)
```

Абсолютные пути из `BCC_*` используются как есть — их можно указывать на
любой диск, в том числе на сетевой.

### Проверка установки

```bash
python -X utf8 -m pytest -q -m "not live"    # юнит-тесты: GPU и сеть не нужны
```

Флаг `-m "not live"` обязателен: без него коллекционируются и живые тесты
(`tests/test_live.py`), которые при запущенном llama-server реально выполнятся
(в том числе компрессия 100K+ токенов — минуты). Живые тесты требуют
запущенного `llama-server` и без него пропускаются.

### Регистрация в MCP-клиенте

```json
{
  "mcpServers": {
    "bonsai-compression": {
      "command": "python",
      "args": ["-X", "utf8", "scripts/run_mcp_server.py"],
      "cwd": "<абсолютный путь к клону репозитория>"
    }
  }
}
```

Готовый пример — `.lmstudio/mcp.json` (в нём `cwd` — `"."`, клиент должен быть
запущен из корня репозитория).

## Запуск llama-server (модель)

Обычно сервер модели **запускать вручную не нужно**: MCP поднимает его сам при
первом обращении к модели (см. «Авто-запуск модели и обработчики»). Если сервер
уже слушает `127.0.0.1:8080` — он используется как есть (`mode=external`) и MCP
его не трогает.

Ручной запуск (например, чтобы держать модель постоянно, вне MCP):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_server.ps1
```

Скрипт читает **те же** параметры, что и авто-старт MCP (пути, порт, контекст,
`-ngl` и сэмплинг-флаги `extra_args` — из `config.yaml` с учётом переменных
окружения `BCC_*`), поэтому ручной запуск не расходится с авто-стартом при
изменении конфига.

## Авто-запуск модели и обработчики

Перед первым обращением к Bonsai MCP вызывает `ensure_server()`
(`bonsai_compressor/model_server.py`):

- сервер отвечает на `/health` → ничего не запускается (быстрый путь, ~0.25 с);
- сервер отвечает 503 (модель грузится) → MCP **ждёт** готовности, второй
  экземпляр не запускает;
- сервера нет → MCP запускает `llama-server.exe` с параметрами из `server_launch`
  и ждёт `/health` (поллинг `health_poll_sec`, лимит `startup_timeout_sec`);
- параллельные вызовы не поднимают второй сервер: старт защищён single-flight
  замком (`threading.Lock`) — остальные вызовы ждут результат первого.

Сервер поднимается **до точной токенизации**: для документов, которые могут дойти
до модели (грубая оценка `len(text)/chars_per_token` ≥ `min_input_tokens`),
`ensure_server()` вызывается раньше `/tokenize`. Иначе счётчик уходил бы в
fallback («~4 символа на токен»), а неудачные HTTP-запросы с ретраями съедали бы
~13 с на каждый вызов. Кэш-хит и слишком короткие документы сервер не поднимают.

### Конфигурация `server_launch`

```yaml
server_launch:
  auto_start: true                            # false = не запускать автоматически
  llama_bin: "vendor/llama.cpp/bin/cuda/llama-server.exe"   # BCC_LLAMA_BIN
  model_path: "models/Bonsai-8B/Bonsai-8B-Q1_0.gguf"        # BCC_MODEL_PATH
  port: 8080                                  # BCC_PORT
  ctx: 32768                                  # BCC_CTX
  gpu_layers: 99                              # BCC_NGL
  startup_timeout_sec: 180                    # BCC_STARTUP_TIMEOUT_SEC
  health_poll_sec: 1.0                        # BCC_HEALTH_POLL_SEC
  allow_ram_fallback: true                    # BCC_ALLOW_RAM_FALLBACK
  keep_alive_on_exit: true                    # BCC_KEEP_ALIVE_ON_EXIT
  detach_from_job: "auto"                     # auto | always | never (BCC_DETACH_FROM_JOB)
  extra_args: ["-fa", "on", "--no-cache-prompt", "--temp", "0.5", "--top-p", "0.85",
               "--top-k", "20", "--min-p", "0", "--reasoning-budget", "0",
               "--reasoning-format", "none"]
```

Env-переменные: `BCC_AUTO_START`, `BCC_LLAMA_BIN`, `BCC_MODEL_PATH`, `BCC_PORT`,
`BCC_CTX`, `BCC_NGL`, `BCC_STARTUP_TIMEOUT_SEC`, `BCC_HEALTH_POLL_SEC`,
`BCC_ALLOW_RAM_FALLBACK`, `BCC_KEEP_ALIVE_ON_EXIT`, `BCC_DETACH_FROM_JOB`,
`BCC_EXTRA_ARGS` (через пробел).

Проверки свободной VRAM (`nvidia-smi`) в конфиге и в коде нет: в окружении MCP
адаптер NVML не инициализируется, проба возвращала `null` и только мешала
принимать решение. Запуск идёт в GPU (`-ngl 99`), а нехватку памяти ловит сам
llama-server — см. обработчик 6 (авто-ретрай в RAM по факту падения) и
`start_server(force_ram=true)` для явного RAM-режима.

### Скрытый запуск (без консольных окон)

Авто-старт **не открывает видимых окон**:

| Способ запуска | Как скрывается окно |
|---|---|
| обычный `Popen` (`detach_from_job=never`, либо когда breakaway разрешён) | `CREATE_NO_WINDOW` |
| отдельный процесс через WMI (`detach_from_job=auto/always` + запрет breakaway) | `Win32_ProcessStartup.ShowWindow = 0` (SW_HIDE) для `.cmd`-лаунчера; llama-server наследует скрытую консоль |
| служебные утилиты (`netstat`, `tasklist`, PowerShell/WMI) | `CREATE_NO_WINDOW` |

Проверка (должно быть пусто):

```powershell
Get-Process cmd,llama-server -ErrorAction SilentlyContinue |
  Where-Object { $_.MainWindowHandle -ne 0 }
```

Эту же проверку выполняет `scripts/check_autostart.py` (шаг 5 и финал): он
сравнивает окна до/во время/после работы MCP и требует ноль видимых окон.

### Инструменты состояния

| Инструмент | Назначение |
|---|---|
| `server_status()` | состояние сервера **без запуска**: `running`, `mode`, `health`, `model`, `model_matches`, `port`, `pid`, `owner_process`, `started_by_us`, `uptime_sec`, `log_path`, `detail` |
| `start_server(force_ram, force_restart)` | осознанный старт/перезапуск: `force_ram=true` — загрузить модель в RAM (CPU), `force_restart=true` — остановить чужой llama-server с другой моделью и поднять настроенную |

### Обработчики нештатных ситуаций

| № | Сценарий | Поведение | Ответ вызывающему |
|---|---|---|---|
| 1 | `/health` отвечает | ничего не запускается | результат вызова; `server_status()` → `mode=external`/`started_gpu`/`started_cpu` |
| 2 | порт занят, `/health` молчит (чужой процесс) | не трогаем, `kill` запрещён даже при `force_restart` | `error`, `code=port_busy`, `details.pid`, `details.owner_process`, `hint` |
| 3 | на порту llama-server с другой моделью | молча не перезапускаем; совпадение модели проверяется по пути, имени файла и размеру файла (относительный `-m` не даёт ложного mismatch) | `error`, `code=model_mismatch`, `needs_confirmation=true`, `required_action=start_server(force_restart=true)`, `details.current_model` |
| 3a | `force_restart`, а остановить не удалось (имя процесса не подтверждено / taskkill вернул ошибку) | fail-safe: PID не трогаем, запуск на занятом порту не выполняется | `error`, `code=kill_failed`, `details.pid`, `hint` с ручным `taskkill` |
| 4 | нет `llama-server.exe` | файл не запускаем | `code=binary_missing`, `hint` с `BCC_LLAMA_BIN` |
| 5 | нет файла модели | не запускаем | `code=model_file_missing`, `hint` с `BCC_MODEL_PATH` |
| 6 | GPU-старт упал по факту (лог: OOM/CUDA) и `allow_ram_fallback=true` | один автоматический ретрай `-ngl 0` | `mode=started_cpu`, `detail` с пометкой о ретрае; иначе `code=vram_exhausted`, `details.log_tail`, `details.log_path` |
| 7 | старт не поднялся за `startup_timeout_sec` | ошибка | `code=startup_timeout`, `details.log_tail` (20 строк), `details.log_path` |
| 8 | параллельные вызовы при старте | single-flight: один старт, остальные ждут | все получают валидный статус |
| 9 | `BCC_AUTO_START=0`, сервера нет | не запускаем | `code=server_not_running`, `hint`; явный `start_server()` при этом работает |
| 10 | выход MCP-процесса | `keep_alive_on_exit=false` — гасим только свой процесс; `true` — оставляем работать | — |
| 11 | ошибка доступа к модели | остаётся `LLMError` | `error` + `hint` (авто-запуск, `server_status`/`start_server`, `start_server.ps1`) |

### RAM-режим (если GPU-старт не поднимается)

Авто-ретрай в RAM включается сам по факту падения GPU-старта (обработчик 6).
Явно перевести модель в CPU можно инструментом:

```
start_server(force_ram=true)   → mode="started_cpu" (LLM в RAM, ~медленнее)
compress_text(text=...)        → обычный вызов после этого
```

Схемы `compress_*`/`query_*` не менялись: `force_ram` поддерживает только
`start_server`.

### Логи и состояние сервера

- `.compressor/logs/llama-server-<ts>.log` — stdout/stderr запущенного нами
  сервера (первая строка — команда запуска, режим и `-ngl`);
- `.compressor/logs/llama-server-<ts>.launch.cmd` — лаунчер, которым сервер был
  запущен «отдельно» от MCP (см. ниже);
- `.compressor/server_state.json` — запись о запущенном нами сервере:
  `pid`, `mode`, `ngl`, `detached`, `note`, `log_path`, `started_at`, `port`.
  По ней `server_status()` отличает «наш» сервер (`started_by_us=true`, есть
  `uptime_sec`) от внешнего (`mode=external`).

### Отвязка от Job Object клиента (Windows)

MCP SDK при stdio-транспорте помещает процесс сервера в Job Object с
`KILL_ON_JOB_CLOSE` и при закрытии сессии завершает всё дерево процессов — включая
запущенный нами llama-server. Поэтому при `detach_from_job=auto` (по умолчанию)
запуск идёт с `CREATE_BREAKAWAY_FROM_JOB`, а если Job Object это запрещает
(типичный случай — `WinError 5`) и `keep_alive_on_exit=true`, сервер запускается
«отдельно» через WMI (`Win32_Process.Create` → `cmd.exe` → `llama-server.exe`) —
такой процесс не наследует job клиента и переживает закрытие сессии. Окно этого
лаунчера скрыто (`Win32_ProcessStartup.ShowWindow = 0`, SW_HIDE). Если WMI
недоступен — используется обычный запуск, а причина фиксируется в `detail`.

Управление отдельным процессом идёт по pid владельца порта (`taskkill`), поэтому
`keep_alive_on_exit=false` и `force_restart` работают одинаково в обоих режимах.

### Диагностика состояния сервера

`server_status()` отдаёт всё, что нужно для разбора неудачного вызова: `running`,
`mode`, `health`, `model` (из `/props`), `model_matches`, `port`, `pid`,
`owner_process`, `started_by_us`, `uptime_sec`, `log_path`, `detail`. Свободная
VRAM не показывается: проба (`nvidia-smi`/NVML) в окружении MCP не работает и
убрана из кода — фактическую нехватку памяти видно по логу llama-server и
`details.log_tail` в ошибке.

## Запуск MCP-сервера

```bash
python -X utf8 scripts/run_mcp_server.py
```

Транспорт — `stdio`, как требует MCP. Имя сервера: `bonsai-compression`.

Инструменты:

| Инструмент | Назначение |
|---|---|
| `compress_file(path)` | сжать локальный файл в residue |
| `compress_text(text, source)` | сжать произвольный текст |
| `inspect_chunks(path)` | показать план чанков без вызова модели (debug) |
| `query_file(path, query)` | точечный поиск: только релевантные запросу фрагменты файла |
| `query_text(text, query, source)` | точечный поиск по произвольному тексту |
| `server_status()` | состояние llama-server без запуска (диагностика) |
| `start_server(force_ram, force_restart)` | явный старт/перезапуск модели (подтверждение агента) |

## Конфигурация

Все значения — в `config.yaml`, переопределяются переменными окружения `BCC_*`.
Пути в конфиге относительные и раскрываются от корня репозитория, поэтому
репозиторий переносится на другой диск без правок; абсолютный путь (например,
из `BCC_MODEL_PATH`) используется как есть:

```yaml
server:
  base_url: "http://127.0.0.1:8080"   # только localhost (ТЗ п.22)
model:
  name: "Bonsai-8B-Q1_0"
  context: 32768
chunking:
  target_chunk_tokens: 16000
  overlap_tokens: 400
compression:
  chunk_residue_target_tokens: 1200   # ориентир для модели
  chunk_residue_max_tokens: 1800      # жёсткий max_tokens генерации чанка
  final_residue_target_tokens: 3000
  final_residue_max_tokens: 4200
  final_residue_soft_limit: 4000      # превышение фиксируется в metadata
  temperature: 0.3
  top_p: 0.9
  repeat_penalty: 1.15
  min_input_tokens: 2000              # меньше — модель не вызывается
tokenization:
  chars_per_token_fallback: 4.0
  token_cache_size: 4096
paths:
  state_dir: ".compressor"            # checkpoints / cache / logs
server_launch:                        # авто-запуск модели (см. раздел выше)
  auto_start: true
  llama_bin: "vendor/llama.cpp/bin/cuda/llama-server.exe"
  model_path: "models/Bonsai-8B/Bonsai-8B-Q1_0.gguf"
  port: 8080
  ctx: 32768
  gpu_layers: 99
```

Переменные окружения: `BCC_BASE_URL`, `BCC_CONTEXT`, `BCC_CHUNK_TOKENS`,
`BCC_OVERLAP_TOKENS`, `BCC_MIN_INPUT_TOKENS`, `BCC_STATE_DIR` (относительное
значение раскрывается от корня репозитория, а не от текущего каталога — как и
пути в config.yaml) и `BCC_*` для секции `server_launch` (полный список — в
разделе «Авто-запуск модели»).

## Формат результата

`compress_file`/`compress_text` возвращают JSON:

```json
{
  "source": "I:\\project\\large.html",
  "input_tokens": 103842,
  "chunks": 7,
  "chunk_target_tokens": 16000,
  "overlap_tokens": 400,
  "residue_tokens_before_final": 8324,
  "final_residue_tokens": 3142,
  "model": "Bonsai-8B-Q1_0",
  "context": 32768,
  "compression_ratio": 33.0,
  "content": "…итоговый residue…",
  "cache_hit": false,
  "final_residue_exceeded": false,
  "final_fallback": false,
  "final_fallback_reason": null,
  "chunk_sizes": [15942, …],
  "chunk_residue_sizes": [1187, …],
  "prompt_tps": 2200.0,
  "gen_tps": 90.0,
  "wall_time_sec": 41.2
}
```

Поле `skipped_reason` присутствует, если документ меньше порога
`min_input_tokens` (2000): модель не вызывается, `content` = исходный текст,
`compression_ratio` = 1.0. Это осознанное решение: сжимать очень маленькие
документы моделью бессмысленно и дороже, чем отдать их как есть.

Если `final_residue_tokens` превышает `final_residue_soft_limit` (4000) —
ставится `final_residue_exceeded: true` (не ошибка, а признак в metadata).

Если финальный проход схлопнулся в заглушку, `final_fallback: true`, а
`content` — склейка chunk-residue (`final_fallback_reason` объясняет причину);
подробности — в разделе «Защита финального residue от схлопывания».

## Точечный поиск по документу (`query_file` / `query_text`)

Обычная компрессия отдаёт **общий** residue документа. Если агенту нужно не «всё
важное», а конкретный факт из огромного документа, полезнее точечный поиск:
агент формулирует запрос и получает только релевантные фрагменты — в разы
меньше общего residue (на художественных книгах — в 25-50 раз, см.
TEST_LEDGER).

| Инструмент | Параметры | Назначение |
|---|---|---|
| `query_file` | `path: str, query: str = ""` | точечный поиск по локальному файлу |
| `query_text` | `text: str, query: str = "", source: str = "<text>"` | точечный поиск по строке |

Как это работает:

1. Документ читается и разбивается на чанки тем же структурным chunker'ом, что
   и обычная компрессия (`chunk_text`), — на одни и те же границы.
2. Каждый чанк отдельным независимым запросом отправляется модели с промптом
   `SELECT_SYSTEM_PROMPT` (запрос агента задаёт цель отбора). Модель либо
   возвращает блок `[RELEVANT] … [/RELEVANT]`, либо ровно строку
   `[NOT_RELEVANT]`.
3. Чанки с `[NOT_RELEVANT]` отбрасываются; из релевантных собирается единый
   точечный ответ промптом `QUERY_FINAL_SYSTEM_PROMPT` (маркер
   `[FINAL_RESIDUE]`).
4. Если не релевантен ни один чанк — сборка не вызывается вовсе: результат
   `not_found: true`, `matched_chunks: 0`, `content = "[NOT_RELEVANT]"`.

Стоимость: один вызов модели на чанк (как у компрессии), но генерация короче —
извлечение вместо пересказа.

### Поведение при пустом запросе

Если `query` пустой или состоит только из пробелов, выполняется **обычная
компрессия** документа и возвращается тот же результат, что у
`compress_file`/`compress_text` (тот же `content`), плюс флаг
`redirected_to_compression: true`. Это позволяет агенту вызывать
`query_*` не задумываясь: без запроса инструмент вырождается в компрессию.
Пустой запрос использует **обычные** кэш и чекпоинты (см. ниже), а не
query-изолированные.

### Базовый промпт отбора

Промпт задаёт цель отбора, но запрещает отвечать на запрос, рассуждать и
добавлять факты, которых нет во фрагменте (`prompts.py`):

```
Ты извлекаешь из фрагмента документа только то, что нужно для ответа на запрос агента.
Запрос задаёт цель отбора. Не отвечай на запрос и не рассуждай — верни ТОЛЬКО релевантные данные из фрагмента.
Не добавляй факты, которых нет во фрагменте. Сохраняй точные значения: числа, пути, имена, версии, API,
параметры конфигурации, ограничения, даты.
Если во фрагменте нет ничего релевантного запросу — верни ровно одну строку [NOT_RELEVANT] и больше ничего.
Если релевантное есть — верни строго в формате:

[RELEVANT]
Scope:
...
Facts:
...
Locations:
...
[/RELEVANT]

Целевой объём: не более {max_chunk_tokens} токенов.
```

Запрос агента подставляется в пользовательское сообщение вместе с фрагментом
(`SELECT_USER_TEMPLATE`). Сборка финального ответа — отдельный системный
промпт `QUERY_FINAL_SYSTEM_PROMPT` (маркер `[FINAL_RESIDUE]`), в него также
передаётся запрос, чтобы сохранялось только относящееся к нему.

### Пример вызова

```
query_file(path="I:\\project\\large_log.json",
           query="Какие ошибки привели к падению и в каком модуле?")
```

Ответ (сокращённо):

```json
{
  "source": "I:\\project\\large_log.json",
  "query": "Какие ошибки привели к падению и в каком модуле?",
  "redirected_to_compression": false,
  "not_found": false,
  "input_tokens": 98057,
  "chunks": 7,
  "matched_chunks": 7,
  "chunk_relevance": [true, true, true, true, true, true, true],
  "residue_tokens": 57,
  "compression_ratio": 1720.3,
  "content": "…только факты по запросу…",
  "wall_time_sec": 59.8,
  "cache_hit": false
}
```

Полный набор полей: `source`, `query`, `redirected_to_compression`,
`not_found`, `final_fallback`, `final_fallback_reason`, `input_tokens`, `chunks`,
`matched_chunks`, `chunk_relevance` (список bool по чанкам), `residue_tokens`,
`compression_ratio` (`input_tokens / residue_tokens`), `content`, `model`,
`context`, `chunk_target_tokens`, `overlap_tokens`, `chunk_sizes`,
`chunk_residue_sizes`, `wall_time_sec`, `prompt_tps`, `gen_tps`,
`total_prompt_tokens`, `total_completion_tokens`, `degenerate_retries`,
`cache_hit`.

### Изоляция кэша и чекпоинтов по запросу

Чтобы query-прогоны не смешивались с обычной компрессией и друг с другом:

- ключ кэша = `sha256(doc.sha256 + нормализованный query + cache_fingerprint())`
  (нормализация — trim + схлопывание пробельных серий, регистр сохраняется);
- файл чекпоинта для query-режима — `<doc_hash[:24]>-q<query_hash[:8]>.json`
  (обычная компрессия по-прежнему `<doc_hash[:32]>.json`);
- два разных запроса по одному документу дают два независимых кэша и два
  независимых чекпоинта; повторный тот же запрос — `cache_hit: true` без
  вызовов модели.

В режиме отбора кэш проверяется **до** разбиения на чанки, поэтому повторный
запрос стоит один дисковый read.

### Ограничения точечного поиска

- Отбор делает та же квантованная 8B-модель: она склонна считать релевантными
  чанки с косвенными упоминаниями сущности (на книгах Gutenberg
  `matched_chunks` доходил до всех чанков), а качество итогового ответа
  ограничено моделью — он короче и точнее общего residue, но может быть неполным.
- `not_found` определяется по маркеру `[NOT_RELEVANT]` (и по пустому набору
  релевантных чанков), а не семантически.
- Если релевантных фрагментов много и они не влезают в контекст, включается
  групповое сжатие (`_reduce_relevant`, до 4 проходов); иначе финальный ответ
  ограничен `final_residue_max_tokens`.

## Сэмплирование и защита от вырождения

Модель **Bonsai-8B Q1_0** при `temperature: 0.0` на длинной генерации входит в
цикл повтора (на книгах Gutenberg наблюдались «- Бутер» ×200+, «зал суда,
заседательные залы…» ×100+, все residue упирались в `max_tokens`,
`finish_reason=length`). Эксперименты против живого сервера дали метрику
`degen` (доля самого частого повтора 8-граммы):

| Параметры | Результат |
|---|---|
| `t=0.0` | вырождено, `degen=8.5`, `finish_reason=length` |
| `t=0.0` + `repeat_penalty=1.1` | вырождено так же |
| `dry_penalty=0.3` | вырождено (параметр не поддерживается) |
| `xtc_probability=0.2` | вырождено |
| **`t=0.3` + `repeat_penalty=1.15` + `top_p=0.9`** | **STOP, `degen=0.008`, осмысленный residue** |

Поэтому по умолчанию используются валидированные параметры
`temperature=0.3`, `top_p=0.9`, `repeat_penalty=1.15`.

Дополнительно включён **degeneration guard**: после каждой генерации считается
`bonsai_compressor.llm_client.degenerate_score()` (доля самого частого
8-граммного повтора). Если она выше порога `DEGENERATION_THRESHOLD = 0.05`,
делается одна повторная попытка с эскалацией (`temperature +0.15`,
`repeat_penalty +0.05`); берётся менее вырожденный результат, число ретраев
пишется в метаданные как `degenerate_retries`. Порог калиброван: вырожденные
тексты дают `1.7–8.5`, нормальные — `~0.008`.

### Защита финального residue от схлопывания (`final_fallback`)

Отдельный дефект: иногда **финальный проход** схлопывался в заглушку — модель
возвращала `...` (в журнале: `README.md`, `residue_tokens_before_final=600`,
`final_residue_tokens=1`). Degeneration guard такое не ловит: у «...» меньше
32 слов, `degenerate_score` = 0.0.

Проверка стоит после каждого финального прохода (компрессия и `query_*`):

1. из ответа извлекается `[FINAL_RESIDUE]` и проверяется на «заглушечность» —
   пустой ответ, только точки/тире, только маркеры (`[CHUNK_SUMMARY]`),
   только пустые заголовки секций (`Scope:`/`Facts:` без содержимого);
2. если вход финального прохода ≥ 150 токенов, а ответ короче 40 токенов —
   это тоже сбой (`too_short`);
3. при сбое — **одна повторная попытка** с эскалацией параметров
   (`temperature +0.15`, `repeat_penalty +0.05`), как в degeneration guard;
4. если и она негодна — вместо мусора возвращается **склейка chunk-residue**
   (join входных residue'ов) и метаданные `final_fallback: true` +
   `final_fallback_reason` (`empty` / `placeholder` / `too_short: …` /
   `context_overflow`).

`context_overflow` — отдельный случай: склейка residue не влезает в контекст
модели даже после группового сжатия (модель возвращает несжимаемые residue).
Финальный вызов не делается вовсе: oversized-промпт дал бы HTTP 400 и уронил
весь прогон — вместо него возвращается та же склейка с `final_fallback: true`.

Именно результат из шага 4 попадает в кэш, поэтому повторный вызов не вернёт
мусор снова. Поля `final_fallback` / `final_fallback_reason` есть и в
`compress_*`, и в `query_*`. Проверка «осмысленности» может сделать один
дополнительный вызов `/tokenize` (LRU-кэш счётчика его обычно гасит).

## Состояние и кэш

В каталоге `.compressor/` (настраивается `BCC_STATE_DIR`):

- `checkpoints/<doc_hash>.json` — residue по чанкам, обновляются после каждого
  чанка; повторный запуск переиспользует совпавшие чанки (`resume`).
  Для точечного поиска файл отдельный:
  `checkpoints/<doc_hash[:24]>-q<query_hash[:8]>.json`.
- `cache/<key>.json` — готовый результат прогона. Ключ = SHA-256(содержимое
  файла + версия компрессора + модель + параметры). Повторный прогон того же
  файла возвращает `cache_hit: true` без вызовов модели. Для `query_*` в ключ
  добавлен нормализованный запрос, поэтому результаты разных запросов по одному
  документу не путаются. Кэш-запись содержит в том числе `final_fallback`:
  если финальный проход схлопнулся и был отдан fallback, закэширован именно он
  (повторный вызов не вернёт мусор). Версия компрессора в ключе — механизм
  инвалидации: сейчас `1.2.0` (поднята после исправления схлопывания финального
  residue до `1.1.0` и после исправления дублирования контента в жёстком
  разбиении длинных строк до `1.2.0`), поэтому старые кэш и чекпоинты не
  переиспользуются.
- `runs.jsonl` — журнал всех запусков с метриками (tokens, chunks, скорости,
  wall time, ошибки, `final_fallback`/`final_fallback_reason`). Записи
  query-прогонов помечены `mode: "query"` и содержат `query`,
  `matched_chunks`, `chunk_relevance`, `not_found`,
  `redirected_to_compression`.
- `logs/llama-server-<ts>.log` — лог запущенного нами llama-server;
  `logs/llama-server-<ts>.launch.cmd` — лаунчер для «отдельного» запуска.
- `server_state.json` — запись о запущенном нами сервере (pid/mode/log/detached),
  по ней `server_status()` отличает свой сервер от внешнего.

## Тесты

```bash
# юнит-тесты (без сети и GPU)
python -X utf8 -m pytest tests/ -m "not live"

# живые тесты против запущенного llama-server
python -X utf8 -m pytest tests/ -m live

# живая проверка авто-старта (нужно предварительно остановить llama-server)
python -X utf8 scripts/check_autostart.py
```

`tests/test_live.py` помечен маркером `live` и пропускается, если сервер
недоступен. `tests/test_model_server.py` покрывает авто-запуск и все обработчики
нештатных ситуаций на моках (внешний мир подменяется через monkeypatch: health,
порт, `Popen`, WMI), включая скрытый запуск (`ShowWindow = 0` в WMI-скрипте,
`CREATE_NO_WINDOW` у обычного `Popen`) и отсутствие любых проб VRAM в
пути принятия решения.

`scripts/check_autostart.py` — живая проверка скрытого авто-старта: сервер
остановлен, MCP-клиент вызывает `compress_text`, сервер поднимается сам, затем
`server_status()`, повторный вызов (быстрый путь + кэш) и проверка окон
(`Get-Process cmd,llama-server | Where MainWindowHandle -ne 0` — пусто до, во
время и после работы MCP).

Точечный поиск покрыт `tests/test_query.py` (моки, без сети): редирект пустого
запроса, фильтрация нерелевантных чанков, отсутствие совпадений, изоляция
кэша/чекпоинтов по запросу, кэш-хит, схема MCP-инструментов и обработчики
`query_file`/`query_text` (с подменённым графом зависимостей). Живые прогоны
`query_file` — в `tests/test_live.py` (`test_live_query_*`).

Защита финального residue от схлопывания покрыта в `tests/test_compressor.py`
(`final_placeholder_reason`, fallback на склейку чанков, эскалация и восстановление
на второй попытке, `too_short`, запись в журнал) и `tests/test_query.py`
(то же для точечного поиска + кэш fallback-результата).

## Как добавить новый инструмент MCP

1. Напишите функцию-обработчик в `bonsai_compressor/server.py` (типизированная
   сигнатура + docstring):

   ```python
   def my_tool(path: str) -> dict:
       """Описание инструмента."""
       try:
           doc = read_document(path)
           return get_app().compressor.some_method(doc)
       except CompressorError as exc:
           return _error_response(exc)
   ```

2. Добавьте одну запись в `TOOL_REGISTRY`:

   ```python
   TOOL_REGISTRY = [
       …,
       {"name": "my_tool", "description": "…", "handler": my_tool},
   ]
   ```

Регистрация произойдёт автоматически в `build_server()`. Больше ничего менять
не нужно.

## Как добавить новый тип chunking

1. В `bonsai_compressor/document.py` добавьте расширения в нужный набор
   (`CODE_EXTENSIONS` и т. п.) либо новую категорию `CATEGORY_*`.
2. В `bonsai_compressor/chunking.py` добавьте регулярное выражение границ
   (порядок альтернатив = приоритет границ) и запись в `_PATTERNS`:

   ```python
   _NEWCAT_RE = re.compile(r"(?=^…|^\s*$)", re.MULTILINE)
   _PATTERNS[CATEGORY_NEWCAT] = [_NEWCAT_RE]
   ```

Общий пайплайн (сборка чанков, жёсткий split, overlap) используется как есть.

## Отклонения от исходной спецификации

- В окружении установлен `mcp` **2.2.0**, где класс `FastMCP` из v1 переименован
  в `MCPServer` (`from mcp.server.mcpserver import MCPServer`). В `server.py`
  используется `MCPServer`; API инструментов эквивалентен.
- Параметр `min_input_tokens` (порог «не сжимать маленькие документы») добавлен
  в конфиг — см. выше.
- Для режима точечного поиска в ТЗ был задан только системный промпт сборки
  (`QUERY_FINAL_SYSTEM_PROMPT`); пользовательский шаблон
  `QUERY_FINAL_USER_TEMPLATE` (источник + запрос + релевантные фрагменты) добавлен
  по аналогии с `FINAL_USER_TEMPLATE` — без него модель не получала данные.
- В query-режиме порог `min_input_tokens` не применяется: отбор по запросу
  осмыслен и для коротких документов, поэтому модель вызывается.
- Если релевантные фрагменты не влезают в контекст, добавлено групповое сжатие
  (`_reduce_relevant`), которого не было в ТЗ.
- Авто-запуск модели (`server_launch`, `model_server.py`, инструменты
  `server_status` / `start_server`) — аддитивная функциональность: существующие
  5 инструментов и их схемы не менялись.
- Порядок «кэш → авто-старт сервера → точная токенизация» в `compress()`: из-за
  запуска сервера *после* подсчёта токенов первый вызов при выключенной модели
  терял ~13 с на повторах `/tokenize` и получал неточные `input_tokens`
  (измерено: 20.7 с → 8.6 с, fallback → точный подсчёт).
- Проверки свободной VRAM (`nvidia-smi`, `vram_margin_mb`, `on_low_vram` со
  значениями `ask|ram|fail`) **удалены** вместе с юнит-тестами: в окружении
  разработки NVML не инициализируется (`Failed to initialize NVML: Unknown
  Error`, rc=255), проба всегда давала `null`, то есть проверка была мёртвой и
  только мешала. Осталась реакция по факту — авто-ретрай в RAM (обработчик 6) и
  явный `start_server(force_ram=true)`. Ключи `BCC_VRAM_MARGIN_MB` и
  `BCC_ON_LOW_VRAM` больше не читаются; `allow_ram_fallback` сохранён.
- Авто-старт больше не показывает консольных окон: WMI-запуск лаунчера идёт с
  `Win32_ProcessStartup.ShowWindow = 0` (SW_HIDE), обычный `Popen` — с
  `CREATE_NO_WINDOW`.
- Версия конфига (`cache_fingerprint`) поднята до `1.2.0`: `1.1.0` — после
  исправления схлопывания финального residue, `1.2.0` — после исправления
  дублирования контента в жёстком разбиении длинных строк (`chunking._hard_split`);
  старый кэш и чекпоинты с такими дефектами не переиспользуются. Версия
  публикуется и как версия MCP-сервера (`server.SERVER_VERSION` =
  `config.COMPRESSOR_VERSION` — единый источник).
