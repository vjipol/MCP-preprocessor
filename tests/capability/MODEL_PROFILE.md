# Профиль модели Ternary-Bonsai-2-27B-PQ2_0

> **Исторический артефакт.** Профиль снят с Ternary-Bonsai-2-27B-PQ2_0 — модели,
> которая НЕ входит в поставку этого репозитория и не используется приложением.
> Рабочая модель проекта — `models/Bonsai-8B/Bonsai-8B-Q1_0.gguf`. Профиль сохранён
> как обоснование выбора параметров сэмплирования. Пути ниже — относительные,
> от каталога моделей на вашей машине (`$MODELS_ROOT`).

Дата: 2026-09-22 14:14 · Файл: `$MODELS_ROOT/bonsai2-gguf/27B/Ternary-Bonsai-2-27B-PQ2_0.gguf`

## Характеристики

| Параметр | Значение |
|---|---|
| Семейство / квант | Bonsai-2 (ternary), PQ2_0, ~2 бит/вес |
| Размер файла | 6.71 GB |
| Движок | llama-server b10683-d8f26eec7 (CUDA fork) |
| Контекст | 32768 токенов, 1 слот |
| GPU / VRAM | RTX 4060 Laptop 8 GB, занято 7.9 GB (-ngl 99) |
| Генерация | ~9.5 tok/s |
| Prompt eval | ~36.6 tok/s |
| Загрузка | ~26 с |
| Режим | reasoning (reasoning_content) |

## Прошедшие задачи: 9 из 9

| Задача | Сценарий | Токены | Время, с | Thinking |
|---|---|---|---|---|
| logic_word_problem | Числовое рассуждение (3 операнда) | 162 | 19.0 | True |
| arithmetic_percent_chain | Последовательные процентные операции | 196 | 22.4 | True |
| json_extraction | Извлечение структурированных данных (JSON) | 116 | 12.1 | False |
| code_generation | Генерация изолированной функции по спецификации | 92 | 11.4 | False |
| numeric_summary | Суммаризация с сохранением фактов и чисел | 151 | 16.4 | False |
| strict_classification | Классификация в строгом формате (маршрутизация) | 2 | 1.6 | False |
| multi_step_reasoning | Многошаговое рассуждение с точным ответом | 232 | 26.4 | True |
| translation_preserve_numbers | Перевод с сохранением чисел | 44 | 6.2 | False |
| table_extraction | Извлечение табличных данных в фиксированный формат | 57 | 8.0 | False |

## Границы

- Сложная арифметика/вычисления — делегировать инструментам (LLM-ограничение, не дефект кванта); проверено: 3-операндные цепочки и проценты 27B решает верно.
- Reasoning при малом max_tokens: думание съедает бюджет -> пустой content; ставить max_tokens>=900 или enable_thinking=false.
- У 8B-Q1_0 при t=0.0 длинная генерация зацикливается (см. TEST_LEDGER); лечится сэмплированием.

## Воспроизведение (runbook)

```powershell
$LlamaBin = "vendor/llama.cpp/bin/cuda/llama-server.exe"   # из корня репозитория
$ModelRoot = "<каталог моделей на вашей машике>"            # модель в поставку не входит

# 1. Сервер модели (Ternary-Bonsai-2-27B-PQ2_0), порт 8080
& $LlamaBin `
  -m "$ModelRoot/bonsai2-gguf/27B/Ternary-Bonsai-2-27B-PQ2_0.gguf" `
  --mmproj "$ModelRoot/bonsai2-gguf/27B/Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf" `
  -c 32768 -ngl 99 -fit on -fa on -np 1 --jinja --host 127.0.0.1 --port 8080

# 2. Набор тестов (9 задач, критерии зашиты в скрипт)
python -X utf8 tests\capability\run_capability_tests.py

# 3. Артефакты:
#    tests\capability\bonsai_capability_results.json  — полные результаты (метрики+выводы)
#    tests\capability\bonsai_capability_results_repeat.json — повторный прогон (воспроизводимость)
#    tests\capability\capability_results.md           — человекочитаемая сводка
#    tests\capability\MODEL_PROFILE.json             — спецфайл характеристик (только PASS)
#    tests\capability\scenario_catalog.md            — каталог сценариев
#    tests\capability\mcp_tools_snapshot_after_rename.json — снимок инструментов MCP
```

Ожидаемый результат: 9/9 PASS (состав задач и критерии — в скрипте; при
нестабильности отдельных задач допустимо повторять прогон — модель
недетерминирована при temperature 0.3).

## Воспроизведение (кратко)

```powershell
# 1) сервер модели (см. also-launch в MODEL_PROFILE.json)
python -X utf8 tests/capability/run_capability_tests.py
```
Полные метрики: `tests/capability/bonsai_capability_results.json`;
человекочитаемо: `tests/capability/capability_results.md`;
каталог сценариев: `tests/capability/scenario_catalog.md`.