# -*- coding: utf-8 -*-
"""Ретрай проваленных задач с адаптированными промптами и лимитами.

Причина провалов (диагностика): Bonsai-2-27B — reasoning-модель. При маленьком
max_tokens весь бюджет уходит в reasoning_content, content остаётся пустым.
Фикс: увеличить max_tokens И добавить в system «/no_think»-инструкцию
(сервер запущен без reasoning-budget override; chat template Qwen3 поддерживает
enable_thinking: false через chat_template_kwargs).
"""
import json
import time
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8080"
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "tests" / "capability"
MODEL = "Ternary-Bonsai-2-27B-PQ2_0"
SAMPLING = {"temperature": 0.3, "top_p": 0.95, "top_k": 20}

RETRY_TESTS = [
    {
        "id": "logic_word_problem",
        "scenario": "Краткое числовое рассуждение",
        "system": "Ты решаешь задачи точно и кратко. В конце строки напиши: Ответ: <число>",
        "user": "На складе было 1 250 коробок. Утром вывезли 340, днём привезли в 3 раза больше, чем вывезли утром. Сколько коробок стало? Покажи краткое решение. В конце: Ответ: <число>",
        "max_tokens": 900,
        "checker": "exact_number",
        "expected": 1860,
        "criterion": "Финальный ответ равен 1860 (1250-340+3*340)"
    },
    {
        "id": "json_extraction",
        "scenario": "Извлечение структурированных данных (JSON)",
        "system": "Ты извлекаешь данные из текста. Выводи ТОЛЬКО валидный JSON без пояснений, без markdown-обёртки.",
        "user": 'Текст: "Заказ №4517 от 22.09.2026, клиент: АО «Вектор» (ИНН 7712345678), сумма 148 750.50 руб., менеджер Елена Смирнова, доставка экспресс, из них НДС 20% = 24 791.75 руб." '
                'Извлеки поля: order_number (int), date, client, inn, amount (float), manager, delivery, vat (float).',
        "max_tokens": 1200,
        "checker": "json_fields",
        "expected": {"order_number": 4517, "inn": "7712345678", "amount": 148750.50,
                     "manager": "Елена Смирнова", "vat": 24791.75},
        "criterion": "Валидный JSON; все обязательные поля совпали (числа — с допуском 0.01)"
    },
    {
        "id": "numeric_summary",
        "scenario": "Суммаризация с сохранением фактов и чисел",
        "system": "Ты суммаризатор. Пиши ровно N предложений, сохраняя все числа без изменений. Никаких вступлений.",
        "user": "Суммаризуй ровно в 3 предложениях, сохранив все числа: 'Отчёт за Q3: выручка 12.4 млн руб (рост 18% к Q2), операционная прибыль 2.1 млн (маржа 16.9%), клиентская база выросла с 4 200 до 5 100 аккаунтов. Отток снизился с 6.2% до 4.8%. Запущен новый продукт B2B-тариф, уже 37 корпоративных клиентов, план на Q4 — 60. Из рисков: рост стоимости привлечения клиента с 3 100 до 3 650 руб.'",
        "max_tokens": 1400,
        "checker": "numbers_recall",
        "expected": ["12.4", "18", "2.1", "16.9", "4 200", "5 100", "6.2", "4.8", "37", "60", "3 100", "3 650"],
        "criterion": "Суммаризация на русском; покрыто >= 80% чисел из списка; <= 4 предложений"
    },
]


def check(kind, content, t):
    import re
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
    if kind == "numbers_recall":
        found = [s for s in t["expected"] if s.replace(" ", "") in content.replace(" ", "").replace("\u00a0", "")]
        recall = len(found) / len(t["expected"])
        sentences = len(re.findall(r"[.!?](?:\s|$)", content.strip()))
        ok = recall >= 0.8 and sentences <= 4
        return {"status": "PASS" if ok else "FAIL",
                "metric": {"recall": round(recall, 2), "found": found,
                           "missing": [s for s in t["expected"] if s not in found], "sentences": sentences}}
    return {"status": "FAIL", "metric": {"error": "unknown"}}


def run(t):
    import re
    payload = {
        "messages": [
            {"role": "system", "content": t["system"]},
            {"role": "user", "content": t["user"]},
        ],
        "max_tokens": t["max_tokens"],
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        **SAMPLING,
    }
    t0 = time.monotonic()
    r = requests.post(f"{BASE}/v1/chat/completions", json=payload, timeout=900)
    wall = time.monotonic() - t0
    data = r.json()
    ch = data["choices"][0]
    msg = ch.get("message") or {}
    content = re.sub(r"<think>.*?</think>", "", (msg.get("content") or ""), flags=re.DOTALL | re.IGNORECASE).strip()
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    out = {
        "finish_reason": ch.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "gen_tps": round(timings.get("predicted_per_second") or 0, 1),
        "wall_time_sec": round(wall, 1),
        "reasoning_tokens_approx": len(reasoning.split()),
        "output": content[:2000],
    }
    out.update(check(t["checker"], content, t))
    return out


def main():
    path = OUT_DIR / "bonsai_capability_results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    runs = {r["id"]: r for r in data["runs"]}

    for t in RETRY_TESTS:
        print(f"retry {t['id']} (enable_thinking=false, max_tokens={t['max_tokens']}) ...", flush=True)
        r = run(t)
        print(json.dumps({k: v for k, v in r.items() if k != "output"}, ensure_ascii=False), flush=True)
        # заменяем запись: сохраняем финальный статус задачи (последний прогон)
        old = runs.get(t["id"], {})
        r["retry_with"] = "enable_thinking=false, max_tokens=%d" % t["max_tokens"]
        runs[t["id"]] = {"id": t["id"], "scenario": t["scenario"], "criterion": t["criterion"], **r}

    data["runs"] = list(runs.values())
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()
