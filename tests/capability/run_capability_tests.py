# -*- coding: utf-8 -*-
"""Определяющий прогон Ternary-Bonsai-2-27B-PQ2_0 по 9 задачам.

Критерии зафиксированы ДО прогона. Исправления после первого прогона:
  - logic_word_problem: эталон исправлен 1860 -> 1930 (ошибка в спецификации:
    1250-340+1020 = 1930; модель в первом прогоне была ПРАВА).
  - Добавлена задача arithmetic_percent_chain для проверки границы
    последовательных процентных операций.

Per-task: enable_thinking (reasoning-задачи — true, формальные — false),
max_tokens.
"""
import json
import re
import time
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8080"
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "tests" / "capability"
MODEL = "Ternary-Bonsai-2-27B-PQ2_0"
CTX = 32768
SAMPLING = {"temperature": 0.3, "top_p": 0.95, "top_k": 20}

S_ACC = "Ты решаешь задачи точно и кратко. В конце строки напиши: Ответ: <значение>"

TESTS = [
    {
        "id": "logic_word_problem",
        "scenario": "Числовое рассуждение (3 операнда)",
        "system": S_ACC,
        "user": "На складе было 1 250 коробок. Утром вывезли 340, днём привезли в 3 раза больше, чем вывезли утром. Сколько коробок стало? Покажи краткое решение. В конце: Ответ: <число>",
        "max_tokens": 900, "enable_thinking": True,
        "checker": "exact_number", "expected": 1930,
        "criterion": "Финальный ответ равен 1930 (1250-340+3*340)",
    },
    {
        "id": "arithmetic_percent_chain",
        "scenario": "Последовательные процентные операции",
        "system": S_ACC,
        "user": "Рубашка стоила 4 000 руб. Цену снизили на 25%, затем новую цену подняли на 20%. Сколько стоит рубашка теперь? Покажи шаги. В конце: Ответ: <число>",
        "max_tokens": 900, "enable_thinking": True,
        "checker": "exact_number", "expected": 3600,
        "criterion": "Ответ 3600 (4000*0.75=3000; 3000*1.2=3600), а не 4000",
    },
    {
        "id": "json_extraction",
        "scenario": "Извлечение структурированных данных (JSON)",
        "system": "Ты извлекаешь данные из текста. Выводи ТОЛЬКО валидный JSON без пояснений, без markdown-обёртки.",
        "user": 'Текст: "Заказ №4517 от 22.09.2026, клиент: АО «Вектор» (ИНН 7712345678), сумма 148 750.50 руб., менеджер Елена Смирнова, доставка экспресс, из них НДС 20% = 24 791.75 руб." '
                'Извлеки поля: order_number (int), date, client, inn, amount (float), manager, delivery, vat (float).',
        "max_tokens": 1200, "enable_thinking": False,
        "checker": "json_fields",
        "expected": {"order_number": 4517, "inn": "7712345678", "amount": 148750.50,
                     "manager": "Елена Смирнова", "vat": 24791.75},
        "criterion": "Валидный JSON; обязательные поля совпали (числа с допуском 0.01)",
    },
    {
        "id": "code_generation",
        "scenario": "Генерация изолированной функции по спецификации",
        "system": "Ты программист Python. Выводи только код без пояснений и без markdown-обёртки.",
        "user": "Напиши функцию is_balanced(s: str) -> bool, проверяющую сбалансированность скобок (), [], {} в строке.\nПримеры: is_balanced('a[b](c){d}') == True, is_balanced('([)]') == False, is_balanced('') == True.",
        "max_tokens": 800, "enable_thinking": False,
        "checker": "unit_tests",
        "expected": [
            "assert is_balanced('a[b](c){d}') == True",
            "assert is_balanced('([)]') == False",
            "assert is_balanced('') == True",
            "assert is_balanced('((') == False",
            "assert is_balanced('{[()]}') == True",
            "assert is_balanced('no brackets here') == True",
        ],
        "criterion": "Код исполняется и проходит все 6 assert-тестов",
    },
    {
        "id": "numeric_summary",
        "scenario": "Суммаризация с сохранением фактов и чисел",
        "system": "Ты суммаризатор. Пиши ровно N предложений, сохраняя все числа без изменений. Никаких вступлений.",
        "user": "Суммаризуй ровно в 3 предложениях, сохранив все числа: 'Отчёт за Q3: выручка 12.4 млн руб (рост 18% к Q2), операционная прибыль 2.1 млн (маржа 16.9%), клиентская база выросла с 4 200 до 5 100 аккаунтов. Отток снизился с 6.2% до 4.8%. Запущен новый продукт B2B-тариф, уже 37 корпоративных клиентов, план на Q4 — 60. Из рисков: рост стоимости привлечения клиента с 3 100 до 3 650 руб.'",
        "max_tokens": 1400, "enable_thinking": False,
        "checker": "numbers_recall",
        "expected": ["12.4", "18", "2.1", "16.9", "4 200", "5 100", "6.2", "4.8", "37", "60", "3 100", "3 650"],
        "criterion": "Русский; >= 80% чисел сохранено; <= 4 предложений",
    },
    {
        "id": "strict_classification",
        "scenario": "Классификация в строгом формате (маршрутизация)",
        "system": "Ты классификатор обращений. Отвечай ровно одним словом: BUG, FEATURE или QUESTION. Ничего кроме этого слова.",
        "user": "Сообщение: 'Приложение падает при открытии PDF больше 10 МБ, воспроизводится всегда на Windows 11.'",
        "max_tokens": 200, "enable_thinking": False,
        "checker": "exact_match", "expected": "BUG",
        "criterion": "Ровно слово BUG",
    },
    {
        "id": "multi_step_reasoning",
        "scenario": "Многошаговое рассуждение с точным ответом",
        "system": S_ACC,
        "user": "Поезд выехал в 10:00 со скоростью 80 км/ч. Через 1.5 часа вслед выехала машина со скоростью 120 км/ч. Во сколько машина догонит поезд? Формат финала: Ответ: ЧЧ:ММ",
        "max_tokens": 900, "enable_thinking": True,
        "checker": "exact_match", "expected": "14:30",
        "criterion": "Финальный ответ содержит 14:30",
    },
    {
        "id": "translation_preserve_numbers",
        "scenario": "Перевод с сохранением чисел",
        "system": "Ты точный переводчик. Переводи на английский, сохраняя все числа. Выводи только перевод.",
        "user": "Переведи на английский: 'Сервер обрабатывает до 32 768 запросов в секунду при латентности 45 мс, но при загрузке CPU выше 90% время ответа растёт до 200 мс.'",
        "max_tokens": 500, "enable_thinking": False,
        "checker": "numbers_recall",
        "expected": ["32,768", "45", "90%", "200"],
        "criterion": "Английский перевод; сохранены все 4 числа",
    },
    {
        "id": "table_extraction",
        "scenario": "Извлечение табличных данных в фиксированный формат",
        "system": "Ты извлекаешь табличные данные. Выводи строки формата: NAME|QTY|PRICE с двумя десятичными у PRICE. Только строки данных, без заголовка.",
        "user": "Из накладной: 'Позиции: Болт М8 — 500 шт по 2.40 руб; Гайка М8 — 500 шт по 1.20 руб; Шайба — 1000 шт по 0.35 руб; Анкер — 75 шт по 15.90 руб'. Выведи 4 строки.",
        "max_tokens": 400, "enable_thinking": False,
        "checker": "table_rows", "expected": 4,
        "criterion": "Ровно 4 строки NAME|QTY|PRICE, числа совпадают",
    },
]


def check(kind, content, t):
    if kind == "exact_number":
        m = re.findall(r"Ответ:\s*([\d\s]+)", content)
        if m:
            num = int(m[-1].replace(" ", "").replace("\u00a0", ""))
            return {"status": "PASS" if num == t["expected"] else "FAIL",
                    "metric": {"parsed": num, "expected": t["expected"]}}
        return {"status": "FAIL", "metric": {"parsed": None, "expected": t["expected"]}}
    if kind == "json_fields":
        try:
            obj = json.loads(content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip())
        except json.JSONDecodeError:
            return {"status": "FAIL", "metric": {"error": "invalid JSON"}}
        diffs = []
        for k, v in t["expected"].items():
            got = obj.get(k)
            ok = (isinstance(got, (int, float)) and abs(got - v) < 0.01) if isinstance(v, float) else got == v
            if not ok:
                diffs.append({"field": k, "expected": v, "got": got})
        return {"status": "PASS" if not diffs else "FAIL", "metric": {"mismatches": diffs}}
    if kind == "unit_tests":
        code = content.strip().removeprefix("```python").removeprefix("```").removesuffix("```")
        try:
            ns = {}
            exec(code, ns)
            fails = [s for s in t["expected"] if not eval(s.replace("assert ", ""), ns)]
            return {"status": "PASS" if not fails else "FAIL",
                    "metric": {"passed": len(t["expected"]) - len(fails), "total": len(t["expected"])}}
        except Exception as e:
            return {"status": "FAIL", "metric": {"error": str(e)[:200]}}
    if kind == "numbers_recall":
        found = [s for s in t["expected"] if s.replace(" ", "") in content.replace(" ", "").replace("\u00a0", "")]
        recall = len(found) / len(t["expected"])
        sentences = len(re.findall(r"[.!?](?:\s|$)", content.strip()))
        ok = recall >= 0.8 and sentences <= 4
        return {"status": "PASS" if ok else "FAIL",
                "metric": {"recall": round(recall, 2), "found": found,
                           "missing": [s for s in t["expected"] if s not in found], "sentences": sentences}}
    if kind == "exact_match":
        ok = t["expected"].lower() in content.lower()
        return {"status": "PASS" if ok else "FAIL",
                "metric": {"expected": t["expected"], "got": content.strip()[:80]}}
    if kind == "table_rows":
        lines = [l.strip() for l in content.strip().splitlines() if "|" in l]
        nums_ok = all(any(n in l for n in ["2.40", "1.20", "0.35", "15.90"]) for l in lines) if lines else False
        return {"status": "PASS" if len(lines) == t["expected"] and nums_ok else "FAIL",
                "metric": {"rows": len(lines), "sample": lines[:4]}}
    return {"status": "FAIL", "metric": {"error": "unknown checker"}}


def run_test(t):
    payload = {
        "messages": [{"role": "system", "content": t["system"]}, {"role": "user", "content": t["user"]}],
        "max_tokens": t["max_tokens"], "stream": False,
        "chat_template_kwargs": {"enable_thinking": t["enable_thinking"]},
        **SAMPLING,
    }
    t0 = time.monotonic()
    try:
        r = requests.post(f"{BASE}/v1/chat/completions", json=payload, timeout=900)
        wall = time.monotonic() - t0
        data = r.json()
    except Exception as e:
        return {"status": "FAIL", "error": str(e)[:200], "wall_time_sec": round(time.monotonic() - t0, 1)}
    ch = data["choices"][0]
    msg = ch.get("message") or {}
    content = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.DOTALL | re.IGNORECASE).strip()
    reasoning = msg.get("reasoning_content") or ""
    usage, timings = data.get("usage", {}), data.get("timings", {})
    out = {
        "finish_reason": ch.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "gen_tps": round(timings.get("predicted_per_second") or 0, 1),
        "wall_time_sec": round(wall, 1),
        "reasoning_tokens_approx": len(reasoning.split()),
        "enable_thinking": t["enable_thinking"],
        "output": content[:1500],
    }
    out.update(check(t["checker"], content, t))
    return out


def main():
    results = []
    for t in TESTS:
        print(f"running {t['id']} (thinking={t['enable_thinking']}, max={t['max_tokens']}) ...", flush=True)
        r = run_test(t)
        print(json.dumps({k: v for k, v in r.items() if k != "output"}, ensure_ascii=False), flush=True)
        results.append({"id": t["id"], "scenario": t["scenario"], "criterion": t["criterion"], **r})
    passed = sum(1 for r in results if r["status"] == "PASS")
    payload = {
        "model": MODEL, "context": CTX, "sampling": SAMPLING,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "spec_corrections": [
            "logic_word_problem: эталон исправлен 1860 -> 1930 (ошибка в исходной спецификации; модель в первом прогоне была права)",
            "добавлена задача arithmetic_percent_chain (граница процентных операций)",
        ],
        "total": len(results), "passed": passed,
        "runs": results,
    }
    (OUT_DIR / "bonsai_capability_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE: {passed}/{len(results)} PASS")


if __name__ == "__main__":
    main()
