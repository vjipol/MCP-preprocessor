# Журнал тестирования и самотестирования (test ledger)

Все прогоны фиксируются с датой, окружением и результатом.

## Окружение

- Windows 10, Ryzen 7 7840HS, RTX 4060 Laptop 8 GB, 32 GB RAM
- Python 3.13.12, mcp 2.2.0, requests 2.34.2, PyYAML 6.0.3, pytest 9.1.1
- llama-server 0.2.0-dev (build 10683, commit d8f26eec7, Bonsai-demo fork, CUDA)
- Модель: Bonsai-8B-Q1_0.gguf (1.1 GB), контекст 32768, 1 слот
- Даты: 22.09.2026

## Реестр прогонов

| # | Дата | Что прогонялся | Результат |
|---|---|---|---|
| 1 | 22.09 09:40 | Smoke llama-server: /health, /tokenize, мини-чат | OK; gen ~85 tok/s; найден <think>-префикс |
| 2 | 22.09 09:48–10:26 | ZCode: реализация пакета (config/document/errors/llm_client + chunking/tokenization/prompts/state/compressor/server + scripts + tests) | Готово, 49 юнит-тестов зелёные |
| 3 | 22.09 10:5x | AutoCoder: юнит-тесты `-m "not live"` | 49 passed |
| 4 | 22.09 10:3x–10:5x | ZCode (2-й запуск): фикс {target_tokens}-плейсхолдера + live-верификация | 50 юнит + 4 live зелёные; книги прогнаны |
| 5 | 22.09 10:5x | Live: книги Gutenberg (t=0.0) | **ВЫРОЖДЕНИЕ**: все residues зациклились (P&P «- Miss Bingley» ×445, Alice «courtroom, council chambers…» ×278, Frankenstein «Victor's …» ×354), все упёрлись в 4200 токенов |
| 6 | 22.09 11:0x | Эксперимент 1 (чанк 12K, 5 вариантов сэмплирования) | t=0 базово чист на этом чанке; все варианты stop |
| 7 | 22.09 11:1x | Эксперимент 2 (финальный merge Alice, 5 вариантов) | t=0 и t=0+rp1.1 — цикл 4200; **t=0.3+rp1.15+top_p0.9 — STOP, 507 токенов, чисто**; dry/xtc игнорируются |
| 8 | 22.09 11:2x | Эксперимент 3 (чанк 2 Alice, вырожденный ранее) | t=0: «- Бутер» ×200, degen=8.5; **t=0.3: STOP 576 ток., degen=0.008** |
| 9 | 22.09 11:28–11:32 | ZCode (3-й запуск, упал по ошибке провайдера, но код успел примениться): сэмплирование в конфиг, degenerate_score+guard, fingerprint в чекпоинтах, 6 новых юнит-тестов, README | Код применён полностью |
| 10 | 22.09 11:5x | AutoCoder: юнит-тесты | **55 passed** |
| 11 | 22.09 11:5x | Live-тесты `-m live` (с новым сэмплированием) | **4 passed** (4:04); синтетика 147K: 10 чанков → residue **1006 ток., ratio 146**, 167с, exceeded=False (было: 4194 вырожденных, 557с) |
| 12 | 22.09 11:5x | Книги (fingerprint новых параметров; прогон ZCode) | P&P: 171787→**1601 ток., ratio 107.3**, degen 0.002; Alice: 36960→**847, ratio 43.6**, degen 0.003; Frankenstein: 98057→**1577, ratio 62.2**, degen 0.0021; все exceeded=False, retries=0 |
| 13 | 22.09 12:0x | Холодный прогон Alice (чистый BCC_STATE_DIR) | 36960→838 ток., ratio 44.1, 50.2с, degen 0.0041 — пайплайн с нуля работает |
| 14 | 22.09 12:1x | **Самотест (на себе)**: 18 собственных исходников проекта → один документ | 19772 ток., 2 чанка → residue 1430 ток., ratio 13.8, 48.8с, degen 0.0071; residue корректно описывает архитектуру, API, конфиг, факт t=0.3 (`.compressor/selftest_residue.md`) |
| 15 | 22.09 12:2x | **Живой MCP-клиент** (mcp SDK, stdio): initialize + list_tools + compress_text + inspect_chunks + compress_file | initialize OK, 3 инструмента; compress_text 7172→701 (ratio 10.2); inspect_chunks OK; compress_file cache_hit=True; **ALL OK** |

## Ключевые находки и исправления

1. **<think>-префикс**: Bonsai-8B всегда добавляет пустой `<think>\n\n</think>` даже при
   `--reasoning-format none`. Клиент срезает такие блоки (`strip_thinking`).
2. **Зацикливание при t=0.0** (критично): Q1_0-квантизация на длинной генерации входит
   в цикл повтора и упирается в max_tokens. Лечение — `temperature=0.3, top_p=0.9,
   repeat_penalty=1.15` (эксперименты 6–8) + degeneration guard с эскалацией.
   Метрика `degenerate_score` калибрована: вырожденное 1.7–8.5, норма ~0.008, порог 0.05.
3. **{target_tokens}-плейсхолдер** не подставлялся в системные промпты — исправлено,
   добавлена регрессионная проверка в FakeClient.
4. **Чекпоинты и параметры**: чекпоинт-записи теперь содержат fingerprint конфига;
   чужой fingerprint не переиспользуется (иначе вырожденные residues от t=0
   пережили бы смену параметров).
5. **Job Object клиента MCP (Windows)**: MCP SDK при stdio-транспорте помещает
   процесс сервера в Job Object с `KILL_ON_JOB_CLOSE` и при закрытии сессии
   завершает всё дерево — вместе с запущенным нами llama-server. Проверено
   экспериментом (pywin32): обычный дочерний процесс гибнет при
   `TerminateJobObject`, а `CREATE_BREAKAWAY_FROM_JOB` запрещён (`WinError 5`).
   Решение: `detach_from_job=auto` — отдельный запуск через WMI
   (`Win32_Process.Create` → `cmd.exe` → `llama-server.exe`), такой процесс не
   наследует job клиента и переживает закрытие сессии.
6. **Авто-старт до токенизации**: если поднимать сервер после подсчёта токенов,
   первый вызов при выключенной модели теряет ~13 с на ретраях `/tokenize`
   (3 попытки с backoff 2+4 с) и пишет `tokenization_fallback=true`
   (оценка 3762 против точных 4785 токенов). Порядок «кэш → ensure_server →
   точная токенизация» убрал эту потерю: 20.7 с → 8.6 с.
7. **NVML недоступна в окружении**: `nvidia-smi` отвечает
   `Failed to initialize NVML: Unknown Error` (rc=255) при работающем CUDA в
   llama-server. Поэтому `free_vram_mb=null`, проверка VRAM пропускается с
   пометкой в `detail`, а запуск идёт в GPU-режиме — фактическую нехватку VRAM
   ловит сам llama-server (обработчик 7 по логу).
   → **Итог (22.09, вечер)**: проба VRAM признана мёртвой и удалена вместе с
   политиками `on_low_vram`; осталась реакция по факту — авто-ретрай в RAM.
   См. раздел «Скрытый авто-старт, удаление VRAM-проверок, защита финального
   residue».

## Известные ограничения

- Резюме на русском/английском смешиваются (системный промпт русский, модель
  двуязычная) — на качество не влияет, для MVP принято.
- Residue художественных текстов выходит меньше целевых 2-4K токенов
  (Alice: 847) — это компромисс против зацикливания; для тех. документов
  residue ближе к цели.
- `mcp` 2.2.0: класс `MCPServer` вместо `FastMCP` (переименование в v2).

| 16 | 22.09 12:0x | **Живой ИИ-клиент (OpenClaw)**: сервер добавлен в MCP-реестр OpenClaw (`openclaw mcp add`, stdio, timeout 300s); `probe` — живое подключение, 3 инструмента (+prompts/resources утилиты); `doctor --probe --json` — `ok: true, issues: []`; `mcp status --verbose` — enabled: true; `mcp reload` — рантаймы пересоберут конфиг при следующем ходе агента | Подтверждено: OpenClaw видит bonsai-context-compressor и может вызывать его инструменты в обычных сессиях |


## Прогон возможностей Ternary-Bonsai-2-27B-PQ2_0 (22.09.2026 13:30-14:10)

Сервер: llama-server CUDA, 27B-PQ2_0 (6.7 GB), ctx 32768, -ngl 99, jinja;
сэмплирование t=0.3/top_p 0.95/top_k 20. Скорость генерации ~9.5 tok/s.

Итог: **7 из 8 задач PASS** (полные метрики в
tests/capability/bonsai_capability_results.json, только успешные — в
capability_results.md, каталог сценариев — scenario_catalog.md).

| Задача | Статус | Токены | Время |
|---|---|---|---|
| logic_word_problem | FAIL (арифметика: 1930 вместо 1860) | 67 | 12.3s |
| json_extraction | PASS | 116 | 15.1s |
| code_generation | PASS (6/6 тестов) | 305 | 34.2s |
| numeric_summary | PASS (recall 1.0) | 143 | 18.8s |
| strict_classification | PASS | 103 | 16.3s |
| multi_step_reasoning | PASS (14:30) | 321 | 36.5s |
| translation_preserve_numbers | PASS (recall 1.0) | 191 | 22.3s |
| table_extraction | PASS (4/4) | 255 | 30.5s |

Открытия прогона:
1. Bonsai-2-27B — reasoning-модель: думает в reasoning_content; при маленьком
   max_tokens content остаётся пустым (уходил весь бюджет). Фикс —
   enable_thinking=false для простых задач и max_tokens >= 900.
2. Чистая арифметика на 3+ операндах ненадёжна (ошибка вычитания) —
   вычисления делегировать инструментам.
3. Квантование PQ2_0 на рассуждениях/коде/форматах деградации не показало.

Переименование MCP: bonsai-context-compressor -> **bonsai-local-helper**
(SERVER_NAME в server.py, README, start_server.ps1; реестр OpenClaw —
openclaw mcp add/remove). Probe после переименования: те же 3 инструмента
+ 4 служебных (prompts/resources), схемы не изменились — снимок сверён.


## Повторный определяющий прогон 27B-PQ2_0 (22.09.2026 14:15) — ИСПРАВЛЕНИЕ

**Найдена и исправлена ошибка в собственной спецификации теста**: для задачи
logic_word_problem эталон был задан как 1860, тогда как корректный ответ
1250-340+1020 = **1930**. Модель в первом прогоне ответила 1930 — то есть была
права, а тест ошибочен. Это проверено отдельным арифметическим запросом.

Дополнительно добавлена задача arithmetic_percent_chain (граница процентных
операций): 4000 → -25% → +20% = 3600 (проверяет понимание, что +20% после -25%
не возвращает исходную цену).

Результат повторного прогона (9 задач, run_capability_tests.py):
**9/9 PASS**. Полные метрики: tests/capability/bonsai_capability_results.json
(первый прогон сохранён как bonsai_capability_results_initial.json).
Специальный файл характеристик: tests/capability/MODEL_PROFILE.json/.md.


## Верификация после исправления (22.09.2026 14:25)

- Повторный полный прогон 9 задач: **9/9 PASS**, статусы совпали с первым
  определяющим прогоном по всем 9 задачам (файл
  tests/capability/bonsai_capability_results_repeat.json).
- Снимок инструментов MCP: server_name `bonsai-context-compressor` ->
  `bonsai-local-helper`; набор (compress_file, compress_text, inspect_chunks),
  сигнатуры и описания не изменены (tests/capability/mcp_tools_snapshot_after_rename.json).
- Юнит-тесты после переименования: 55 passed.


## Решение по области применения и переименование (22.09.2026 15:20)

Решение: MCP используется **только для компрессии на Bonsai-8B-Q1_0**.

- Движок на 8080 возвращён на 8B-Q1_0 (27B-PQ2_0 остановлен). Замеры 27B:
  prompt eval ~59 tok/s, генерация ~9.9 tok/s → ~50 минут на документ 147K
  токенов против 167 секунд у 8B при одинаковом residue 2-4K. 18-кратная
  разница при нулевом выигрыше по объёму входа основной модели.
- MCP переименован: `bonsai-local-helper` → **Bonsai-compression**
  (SERVER_NAME в server.py = "Bonsai-compression"; реестр OpenClaw — ключ
  `bonsai-compression`; README и start_server.ps1 обновлены).
- Инструменты не изменены: сравнение снимков до/после — идентичный набор
  (compress_file, compress_text, inspect_chunks + служебные prompts/resources).
- Проверки: 55 юнит-тестов passed; `doctor --probe` ok; MCP initialize
  возвращает имя "Bonsai-compression"; живой прогон компрессии на 8B:
  ТЗ 7172 ток. → 701 (18.8 с, cache-hit), свежий текст 3360 ток. → 820
  (18.0 с, cache_hit=False, degenerate_retries=0).
- В README добавлен раздел «Область применения» с обоснованием выбора 8B.


## Точечный поиск по документу: query_file / query_text (22.09.2026)

Задача: агент задаёт запрос («что именно нужно из документа») и получает только
релевантные фрагменты, а не общий residue. Пустой запрос — редирект на обычную
компрессию. Изменения: `prompts.py` (SELECT/QUERY_FINAL промпты и маркеры
RELEVANT / NOT_RELEVANT / FINAL_RESIDUE), `compressor.py` (`QueryResult`,
`Compressor.query`), `state.py` (варианты чекпоинтов), `server.py` (два новых
инструмента в реестре). Существующие инструменты, сигнатуры и описания не
менялись.

### Прогоны

| # | Дата | Что прогонялось | Результат |
|---|---|---|---|
| 17 | 22.09 | Юнит-тесты `python -X utf8 -m pytest tests/ -m "not live" -q` | **70 passed** (55 прежних + 15 новых в `tests/test_query.py`), exit 0 |
| 18 | 22.09 | Live `query_file` по ТЗ, запрос «Какие параметры llama-server заданы и какой целевой размер финального residue?» | 7172 ток., 1 чанк, **matched=1**, residue **200 ток.** (ratio 35.9) против 701 ток. обычной компрессии, 10.83 с, retries=0 |
| 19 | 22.09 | Live `query_file` по Frankenstein (421 КБ), запрос «Кто такой Уильям и как он погиб?» | 98057 ток., 7 чанков, **matched=7**, residue **57 ток.** против **1570** у обычной компрессии — **в 27.5 раза меньше**, 59.8 с, retries=0 |
| 20 | 22.09 | Live `query_file` по Pride and Prejudice (738 КБ), запрос «Кто такой мистер Коллинз и что он предлагает?» | 171787 ток., 11 чанков, matched=11, residue **31 ток.** против **1601** (ratio 107.3, прогон из кэша) — **в 51.6 раза меньше**, 106.4 с, retries=0 |
| 21 | 22.09 | Live пустой запрос (`query_file(tz, "   ")`) | `redirected_to_compression=true`, content побайтово равен результату `compress_file`, residue 805 ток., ratio 8.91 |
| 22 | 22.09 | Live-набор целиком `pytest tests/ -m live` (7 тестов, включая 3 новых query) | **7 passed** за ~9.5 мин; прежние 4 живых теста не изменились |

### Полный текст точечного residue по ТЗ (прогон #18)

```
Параметры запуска `llama-server`:
- `-m` — путь к GGUF модели: models/Bonsai-8B/Bonsai-8B-Q1_0.gguf
- `-c` — рабочий размер контекста прототипа: 32768 токенов
- `-ngl` — попытка полного GPU offload: 99
- `-np` — один серверный слот для последовательной обработки чанков: 1
- `--no-cache-prompt` — включён
- `--host` — 127.0.0.1
- `--port` — 8080

Целевой размер финального residue: ~1200–~3142 токенов (в зависимости от режима).
```

Все перечисленные параметры совпадают с `scripts/start_server.ps1` и ТЗ; оговорка
«в зависимости от режима» относится к паре chunk (1200) / final (3000) целевых
объёмов — модель объединила два числа.

### Наблюдения и ограничения

1. **Экономия подтверждена**: на книгах точечный ответ в 27-52 раза меньше
   обычного residue при корректном извлечении факта.
2. **Отбор не строгий**: `matched_chunks` на книгах доходил до всех чанков
   (в тексте есть косвенные упоминания сущности), поэтому «отбрасывание»
   проявляется не на каждой книге. На юнит-тестах фильтрация проверена
   детерминированно (нерелевантные чанки помечаются `[NOT_RELEVANT]` и не
   попадают в сборку).
3. **Полнота ответа ограничена моделью**: по P&P ответ («Коллинз женится на
   мисс Лукас») верен, но неполон — пропущено его предложение Элизабет. Это
   следствие 8B Q1_0, а не логики отбора.
4. ТЗ-документ (7172 ток.) целиком попадает в один чанк, поэтому гранулярность
   `matched_chunks` на нём не показательная — механизм фильтрации проверяется
   на книгах и в юнит-тестах.
5. Порог `min_input_tokens` в query-режиме не применяется (отбор осмыслен и на
   коротких документах); пустой запрос, наоборот, идёт обычным путём с порогом
   и общим кэшем.


## Авто-запуск llama-server: ensure_server + обработчики сбоев (22.09.2026 16:40-17:35)

Задача: инструменты MCP сами обеспечивают работу модели (если llama-server не
запущен — MCP его поднимает), плюс набор обработчиков нештатных ситуаций с
понятными структурированными ответами и осознанным подтверждением агентом.

Изменения (аддитивно, существующие 5 инструментов и их схемы не менялись):
`bonsai_compressor/model_server.py` (новый модуль: `ensure_server`, `status`,
пробы `/health`, `/props`, порт/PID, VRAM, запуск через `Popen`/WMI, single-flight,
классификация ошибок), `config.py` + `config.yaml` (секция `server_launch` и
`BCC_*`), `compressor.py` (шлюз `_ensure_model_ready`, порядок «кэш → сервер →
токенизация»), `server.py` (`server_status`, `start_server`),
`tokenization.py` (`estimate()`), `tests/test_model_server.py` (46 тестов),
`scripts/check_autostart.py` (живая проверка), README/TEST_LEDGER.

### Прогоны

| # | Дата | Что прогонялось | Результат |
|---|---|---|---|
| 23 | 22.09 16:4x | Юнит-тесты `python -X utf8 -m pytest tests/ -m "not live" -q` (после добавления `model_server.py`) | **107 passed** (70 прежних + 37 новых), exit 0 |
| 24 | 22.09 17:02 | Live #1: llama-server (pid 15180) остановлен → MCP-клиент (stdio, mcp SDK) → `compress_text` | Сервер **поднялся сам**: pid 14724, `mode=started_gpu`, лог `.compressor/logs/llama-server-20260922-170248.log` (модель загружена за 5.2 с, 2 прохода генерации без ошибок). **НО** при закрытии MCP-сессии сервер погиб → обнаружен Job Object SDK (находка 5) |
| 25 | 22.09 17:0x | Эксперимент с Job Object (`win32job`, `KILL_ON_JOB_CLOSE`) | Обычный дочерний процесс убит при `TerminateJobObject`; `CREATE_BREAKAWAY_FROM_JOB` → `WinError 5` (job запрещает breakaway) |
| 26 | 22.09 17:0x | Прямой замер `ensure_server()` (Popen, вне job) | `ensure()` = **8.54 с** (модель 5.1 с + запуск/поллинг), `status(with_vram=True)` = 0.24 с, `ensure()` быстрый путь = 0.25 с |
| 27 | 22.09 17:1x | Live #2 (detached через WMI), `scripts/check_autostart.py` | Авто-старт `ready за 20.7 с`, `mode=started_gpu`, `pid=2112`, пометка «запущен отдельно от MCP»; но `tokenization_fallback=true` и `input_tokens=3762` (оценка) |
| 28 | 22.09 17:15 | Live #3 после reorder («кэш → ensure → токенизация») | Авто-старт `ready за **8.6 с**`; `input_tokens=4785` (`tokenization_fallback=false`), `chunks=1`, residue **461** ток., ratio **10.38**, wall 8.37 с, генерация 8.4 с; `pid=20780` |
| 29 | 22.09 17:15 | `server_status()` в той же MCP-сессии | `running=true`, `mode=started_gpu`, `started_by_us=true`, `model_matches=true`, `pid=20780`, `owner_process=llama-server.exe`, `free_vram_mb=null` (NVML, находка 7), `required_vram_mb=2641`, `uptime_sec=9.0`, `log_path=...171531.log`, `detail=«...; запущен отдельно от MCP (переживает закрытие клиента)»` |
| 30 | 22.09 17:15 | Повторный `compress_text` + финальная проверка | Повтор: **0.0 с**, `cache_hit=true` (быстрый путь `ensure_server`); после выхода MCP-клиента `GET /health` → `{"status":"ok"}` — сервер **остался работать** (pid 20780) |
| 31 | 22.09 17:2x | `pytest tests/ -m "not live" -q` (финальный) | **116 passed** (70 прежних + 46 новых), exit 0 |
| 32 | 22.09 17:2x-17:3x | `pytest tests/ -m live -q` (7 живых тестов) | **7 passed** за 607 с — реордер в `compress`/`query` ничего не сломал |

### Метрики живой проверки авто-старта (прогон #28-30)

- llama-server остановлен (порт 8080 свободен) → `compress_text` через MCP-клиент
- **время до готовности: 8.6 с** (из них загрузка модели ~5.1 с, поллинг `/health` 1 с)
- режим `started_gpu` (ngl=99), модель совпала с ожидаемой по `/props`
- `input_tokens=4785`, `final_residue_tokens=461`, ratio 10.38, wall 8.37 с
- повторный вызов: 0.0 с, `cache_hit=true`
- после закрытия MCP-сессии сервер жив (`/health` → ok), `uptime_sec` растёт

### Что возвращается агенту в нештатных ситуациях

Все обработчики возвращают структурированный словарь вместо «плохой ошибки»:
`error`, `code`, при необходимости `needs_confirmation`, `required_action`,
`hint`, `server` (полный статус) и `details` (pid/процесс/VRAM/лог). Полная
таблица обработчиков — в README, раздел «Авто-запуск модели и обработчики».

### Наблюдения и ограничения

1. **`kill` посторонних процессов запрещён**: занятый порт с молчащим `/health`
   даёт `port_busy` с pid и именем процесса; `force_restart` тоже не убивает
   чужой процесс (проверено юнит-тестом).
2. **Перезапуск чужого llama-server — только осознанно**: другая модель на порту
   даёт `needs_confirmation` + `required_action=start_server(force_restart=true)`;
   при подтверждении старый llama-server останавливается и поднимается настроенный.
3. **VRAM-политики не проверены на живом железе** (NVML недоступна): `ask`/`ram`/
   `fail`, авто-ретрай в RAM при падении по логу и таймаут старта покрыты
   юнит-тестами на моках (мок «VRAM», мок процесса с exit-кодом и логом).
4. **Detached-запуск стоит ~0.4 с на WMI** и оставляет в `.compressor/logs/`
   файл-лаунчер; управление идёт по pid владельца порта, поэтому `terminate()`
   заменён на `taskkill` (проверено юнит-тестами `force_restart`/`shutdown`).
5. **Поллинг `/health` 1 с** добавляет до 1 с к времени старта — при желании
   уменьшается `BCC_HEALTH_POLL_SEC`.
6. Живой набор тестов в этот раз занял 607 с против 247 с в прогоне #11: модель
   запускалась заново (холодный старт + первый прогон) и параллельно шла работа
   над кодом; на метрики компрессии это не влияло.

## Скрытый авто-старт, удаление VRAM-проверок, защита финального residue (22.09.2026 18:40-19:2x)

Три задачи: (1) авто-старт не должен открывать пустое окно `cmd.exe`;
(2) убрать мёртвые VRAM-проверки (`nvidia-smi` в окружении MCP не работает);
(3) не отдавать мусор, когда финальный проход схлопывает residue в заглушку.

Изменённые файлы: `bonsai_compressor/model_server.py`, `config.py`, `config.yaml`,
`errors.py`, `server.py`, `compressor.py`, `tests/test_model_server.py`,
`tests/test_compressor.py`, `tests/test_query.py`, `scripts/check_autostart.py`,
README.md, TEST_LEDGER.md.

### 1. Скрытый запуск

`_spawn_detached` пишет тот же `.cmd`-лаунчер, но создаёт его через WMI с
`Win32_ProcessStartup.ShowWindow = 0` (SW_HIDE):

```powershell
$startup = ([wmiclass]'Win32_ProcessStartup').CreateInstance()
$startup.ShowWindow = 0
$proc = ([wmiclass]'Win32_Process').Create('<cmdline>', '<workdir>', $startup)
```

`Invoke-CimMethod` для этого не подходит — встроенный экземпляр в параметре
`StartupInfo` он не принимает (`Недопустимый параметр "StartupInfo"`,
HRESULT 0x80041002), поэтому используется `[wmiclass]` (System.Management).
Эксперимент на живом железе (тот же `cmd.exe /c ping`):

| Запуск | MainWindowHandle у `cmd.exe` |
|---|---|
| WMI без `StartupInfo` (как было) | **1836146** (видимое окно) |
| WMI + `ShowWindow = 0` (как стало) | **0** |

### 2. Удаление VRAM-проверок

Убраны: `query_free_vram_mb()` (проба `nvidia-smi`), `model_file_size_mb()`,
`_decide_low_vram()`, `ServerStatus.free_vram_mb/required_vram_mb`, параметр
`status(with_vram=...)`, поля `vram_margin_mb`/`on_low_vram` и env
`BCC_VRAM_MARGIN_MB`/`BCC_ON_LOW_VRAM`. Сохранены: `allow_ram_fallback`
(обработчик 6 — ретрай в RAM по факту падения GPU-старта, по exit-коду/логу) и
`start_server(force_ram=true)`. Удалены юнит-тесты VRAM-политик
(`low_vram_ask/ram/fail`, `unknown_vram_*`, `force_ram_bypasses_vram_*`),
добавлен `test_no_vram_probe_in_decision_path`, проверяющий отсутствие пробы и
политик в исходнике.

### 3. Защита финального residue

Симптом (из `.compressor/runs.jsonl`, запись 22.09 18:13): `README.md`,
`input_tokens=8597`, `chunk_residue_sizes=[600]`,
`residue_tokens_before_final=600`, но `final_residue_tokens=1` — модель вернула
`...`, а degeneration guard не сработал (< 32 слов → `degenerate_score = 0.0`).

Реализовано в `compressor.py`: `final_placeholder_reason()` (пусто / только
точки-тире / только маркеры / только пустые заголовки секций; `[NOT_RELEVANT]` —
не заглушка), `_final_failure_reason()` (+ `too_short`: < 40 токенов при входе
≥ 150 токенов), `_final_pass()` — один ретрай с эскалацией (`t+0.15`,
`rp+0.05`), иначе fallback на склейку chunk-residue. Признаки `final_fallback` /
`final_fallback_reason` добавлены в `CompressResult`, `QueryResult`, журнал
`runs.jsonl` и кэш (в кэш уходит именно осмысленный результат).
`config.version` поднят `1.0.0 → 1.1.0` (входит в `cache_fingerprint`), поэтому
старый кэш и чекпоинты инвалидированы.

### Прогоны

| # | Дата | Что прогонялось | Результат |
|---|---|---|---|
| 33 | 22.09 18:5x | Юнит-тесты `python -X utf8 -m pytest tests/ -m "not live" -q` | **125 passed**, 7 deselected, exit 0 (было 116; −5 VRAM-тестов, +14 новых) |
| 34 | 22.09 18:54 | `scripts/check_autostart.py` (сервер остановлен, MCP-клиент stdio) | Авто-старт **ready за 7.0 с**, `mode=started_gpu`, `pid=3620`, `mode` detached (переживает выход MCP); `compress_text`: `input_tokens=4785`, `chunks=1`, `final_residue_tokens=410`, ratio 11.67, `final_fallback=false`, wall 6.0 с; повторный вызов 0.0 с `cache_hit=true`; после выхода MCP `/health` → ok |
| 35 | 22.09 18:54 | Проверка окон (`Get-Process cmd,llama-server \| Where MainWindowHandle -ne 0`) | **видимых окон: 0** до старта, **0** во время работы MCP, **0** после выхода; лаунчер `cmd.exe` (pid 19048) жив с `MainWindowHandle=0`, `llama-server` (pid 3620) — 0 |
| 36 | 22.09 19:0x | Живой `compress_file` по `README.md` (новый кэш v1.1.0) | `input_tokens=8597`, `chunks=1`, `chunk_residue_sizes=[800]`, `residue_tokens_before_final=800`, **`final_residue_tokens=802`** (было 1 — дефект не воспроизвёлся, результат валиден), ratio **10.72**, `final_fallback=false`, `final_residue_exceeded=false`, `degenerate_retries=0`, wall 22.6 с, `prompt_tps=2523.7`, `gen_tps=1401.7`; содержимое — осмысленный residue (Scope/Entities/APIs/Configuration) |
| 37 | 22.09 19:0x | Живая проверка fallback (реальный сервер + принудительная заглушка `[FINAL_RESIDUE]\n...\n`) | 2 финальных вызова (guard + эскалация), `final_fallback=true`, `final_fallback_reason=placeholder`, `degenerate_retries=1`; content = реальная склейка `===== PART 1 =====` из живого chunk-residue (667 ток.; `residue_tokens_before_final=661`), `final_residue_tokens=667`, ratio 12.89, wall 13.2 с; повторный вызов `cache_hit=true`, контент тот же, вызовов модели больше нет |
| 38 | 22.09 19:2x-19:3x | `python -X utf8 -m pytest tests/ -m live -q` | **7 passed** за 469.7 с (логи: `live_tests_v11.log`), exit 0 |
| 39 | 22.09 19:09 | `scripts/check_autostart.py` повторно (после `$ErrorActionPreference='Stop'` в WMI-скрипте) + юнит-тесты | `125 passed`; авто-старт **7.1 с**, `pid=18968`; `final_residue_tokens=759`, ratio 6.3, `final_fallback=false`; повтор 0.0 с `cache_hit=true`; **видимых окон 0** до/во время/после; `/health` → ok |

### Метрики живых проверок (прогоны #34-38)

- **видимых консольных окон: 0** (до / во время / после; и `cmd.exe`-лаунчер, и
  `llama-server.exe` имеют `MainWindowHandle = 0`);
- авто-старт: **7.0 с** до `/health=ok` (модель ~5 с + поллинг 1 с), режим
  `started_gpu` (ngl=99), пометка «запущен отдельно от MCP»;
- README.md: 8597 → **802** токена (ratio 10.72) против 8597 → 1 в дефектном
  прогоне; `final_fallback=false`;
- fallback-путь живой: `final_fallback=true`, причина `placeholder`, результат —
  склейка реальных chunk-residue (667 ток. при входе 661), закэширован;
- `pytest -m live`: **7 passed** за 469.7 с; после прогона `GET /health` → ok,
  видимых окон cmd/llama-server — 0 (llama-server pid 3620 остался работать).

### Наблюдения и ограничения

1. Исходный дефект стохастичен (t=0.3): на прогоне #36 он **не воспроизвёлся**,
   поэтому fallback проверен детерминированно (юнит-тесты) и полуживым способом
   (#37: реальные чанковые вызовы + реальный счётчик, заглушка форсирована на
   финальном вызове).
2. Порог «слишком короткого» финала (40 токенов при входе ≥ 150) подобран по
   наблюдениям; при радикально других промптах его стоит пересмотреть
   (`_FINAL_MIN_TOKENS` / `_FINAL_GUARD_INPUT_TOKENS` в `compressor.py`).
3. Проверка осмысленности добавляет один вызов `/tokenize` на финальный проход
   (LRU-кэш счётчика обычно его гасит).
4. `Invoke-CimMethod` не принимает `StartupInfo` — используется `[wmiclass]`
   (System.Management, Windows PowerShell 5.1). В скрипт добавлен
   `$ErrorActionPreference='Stop'`: при любой ошибке скрипт печатает пустой
   stdout → `_DetachError` → обычный `Popen` с `CREATE_NO_WINDOW` (окна тоже нет,
   но сервер вернётся в Job Object клиента — это штатный fallback).
5. Удаление VRAM-веток сократило `tests/test_model_server.py` на 5 тестов, но
   покрытие обработчиков сбоев сохранено (падение по логу/exit-коду, таймаут,
   breakaway/WMI, single-flight, shutdown).
6. Старый «мусорный» кэш (`README.md`, `final_residue_tokens=1`) физически
   остался в `.compressor/cache/`, но недостижим: его ключ содержал `v=1.0.0`,
   а текущий fingerprint — `v=1.1.0`. Чистка старых файлов не выполнялась
   (они безвредны и не переиспользуются).

## Восстановление после гибели диска (29.11.2026)

Диск с проектными файлами удалён. Проект восстановлен из слепков сессий
ZCode (I:/UNI/_restore: db.sqlite + manifest + снапшоты Write/Edit/Read;
для каждого файла взято последнее свидетельство — readFileState после
последней Edit-правки):

- код, тесты, ТЗ, TEST_LEDGER — финальные состояния на 06.10.2026 10:25
  (включая правки сессии-исправителя дефектов: chunking._hard_split,
  кэш-хит compress(), _kill_pid, model_mismatch, TokenCounter-кэш,
  requirements mcp>=2.0, start_server.ps1 из конфига);
- юнит-тесты: **141 passed, 7 deselected** (`pytest -m "not live"`);
- tests/data/service_logs.json — перегенерирован детерминированно
  (2013135 байт, 6441 запись — совпадает с оригиналом);
- книги Gutenberg — не восстановлены (gutenberg.org лежал на обслуживании);
  докачать: `python -X utf8 scripts/fetch_datasets.py` (pride 738046 байт,
  alice 151191, frankenstein 421633);
- модель Bonsai-8B-Q1_0.gguf (1158654496 байт) — заново с
  huggingface.co/prism-ml/Bonsai-8B-gguf; llama.cpp — официальный релиз
  b10683 (llama-b10683-bin-win-cuda-13.3-x64 + cudart 13.3, размер cudart
  совпал с API-листингом из сессии 04.10);
- смоук 29.11: ensure_server → started_gpu/health ok/model_matches=true,
  /tokenize 11 токенов, chat OK, shutdown OK (llama-server 0.3.0-dev
  build 10683 c9ca51c1f — официальный, вместо форка 0.2.0-dev d8f26ee);
- не восстановлено (артефакты прогонов): tests/capability/*_results*.json,
  summary.json, capability_results.md, mcp_tools_snapshot_after_rename.json,
  scenario_catalog.md, live_tests_fix.log, live_tests_v11.log —
  перегенерируются прогонами соответствующих скриптов.
