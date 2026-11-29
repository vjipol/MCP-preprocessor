# Запуск локального llama-server (Bonsai-8B) для MCP-сервера bonsai-compression.
# Запускается из корня репозитория:
#   powershell -ExecutionPolicy Bypass -File scripts/start_server.ps1
#
# ВСЕ параметры запуска (пути, порт, контекст, -ngl и сэмплинг-флаги extra_args)
# берутся из bonsai_compressor.config — то есть из config.yaml с учётом
# переменных окружения BCC_* — ровно как при авто-старте MCP. Так ручной запуск
# не расходится с авто-стартом при изменении конфига (разные параметры сэмплинга
# давали бы разные результаты компрессии). Потребуется python из окружения
# проекта (он нужен и самому MCP).
#
# ПРИМЕЧАНИЕ: если сервер уже запущен на 127.0.0.1:8080 — не запускайте второй
# экземпляр. Этот скрипт служит для первого запуска после остановки.

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot

# Эффективные параметры запуска (config.yaml + env BCC_*) как в model_server.
Push-Location $RepoRoot
try {
    $py = 'import json; from bonsai_compressor.config import load_config; l = load_config().server_launch; print(json.dumps({"bin": l.llama_bin, "model": l.model_path, "port": l.port, "ctx": l.ctx, "ngl": l.gpu_layers, "extra": l.extra_args}))'
    $LaunchJson = & python -X utf8 -c $py
} finally {
    Pop-Location
}
if (-not $LaunchJson) {
    Write-Error "Не удалось получить параметры запуска из bonsai_compressor.config (python доступен?)."
    exit 1
}
$Launch = $LaunchJson | ConvertFrom-Json

$LlamaBin  = $Launch.bin
$ModelPath = $Launch.model
$Port      = [int]$Launch.port
$Context   = [int]$Launch.ctx

if (-not (Test-Path $LlamaBin)) {
    Write-Error "llama-server.exe не найден: $LlamaBin`nЗадайте BCC_LLAMA_BIN."
    exit 1
}
if (-not (Test-Path $ModelPath)) {
    Write-Error "Модель не найдена: $ModelPath`nЗадайте BCC_MODEL_PATH."
    exit 1
}

Write-Host "llama-server: $LlamaBin"
Write-Host "model:         $ModelPath"
Write-Host "context:       $Context"
Write-Host "ngl:           $($Launch.ngl)"
Write-Host "extra_args:    $($Launch.extra -join ' ')"
Write-Host "endpoint:      http://127.0.0.1:$Port"

& $LlamaBin `
    -m $ModelPath `
    -c $Context `
    -ngl ([int]$Launch.ngl) `
    -np 1 `
    --host 127.0.0.1 `
    --port $Port `
    @Launch.extra
