<# 
.SYNOPSIS
    Setup Models for Bonsai-compression (MCP)
    Скачивает GGUF модель Bonsai-8B-Q1_0 и llama.cpp b10683 CUDA 13.3
    
.DESCRIPTION
    Скачивает:
      - Bonsai-8B-Q1_0.gguf (1.1 GB) с huggingface.co/prism-ml/Bonsai-8B-gguf
      - llama.cpp b10683 CUDA 13.3 (llama-b10683-bin-win-cuda-13.3-x64.zip)
      - cudart 13.3 (cudart-llama-bin-win-cuda-13.3-x64.zip)
    Распаковывает в правильные пути проекта:
      - models/Bonsai-8B/Bonsai-8B-Q1_0.gguf
      - vendor/llama.cpp/bin/cuda/llama-server.exe + DLL
    
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup_models.ps1
#>

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ModelDir   = Join-Path $RepoRoot "models\Bonsai-8B"
$LlamaDir   = Join-Path $RepoRoot "vendor\llama.cpp\bin\cuda"
$TmpDir     = Join-Path $RepoRoot "_tmp_dl"

$ModelUrl   = "https://huggingface.co/prism-ml/Bonsai-8B-gguf/resolve/main/Bonsai-8B-Q1_0.gguf"
$LlamaUrl   = "https://github.com/ggml-org/llama.cpp/releases/download/b10683/llama-b10683-bin-win-cuda-13.3-x64.zip"
$CudartUrl  = "https://github.com/ggml-org/llama.cpp/releases/download/b10683/cudart-llama-bin-win-cuda-13.3-x64.zip"

function Write-Step($msg) { Write-Host "`n[$(Get-Date -Format 'HH:mm:ss')] $msg" -ForegroundColor Cyan }
function Write-Ok($msg)   { Write-Host "  [OK] $msg" -ForegroundColor Green }
function Write-Err($msg)  { Write-Host "  [ERR] $msg" -ForegroundColor Red; exit 1 }

New-Item -ItemType Directory -Force -Path $ModelDir, $LlamaDir, $TmpDir | Out-Null

Write-Step "[1/4] Скачивание модели Bonsai-8B-Q1_0.gguf (~1.1 GB)..."
$ModelPath = Join-Path $TmpDir "Bonsai-8B-Q1_0.gguf"
try {
    Invoke-WebRequest -Uri $ModelUrl -OutFile $ModelPath -TimeoutSec 7200 -MaximumRetryCount 3
} catch { Write-Err "Не удалось скачать модель: $_" }
Move-Item -Force $ModelPath (Join-Path $ModelDir "Bonsai-8B-Q1_0.gguf")
Write-Ok "Модель -> $ModelDir\Bonsai-8B-Q1_0.gguf"

Write-Step "[2/4] Скачивание llama.cpp b10683 CUDA 13.3 (~146 MB)..."
$LlamaZip = Join-Path $TmpDir "llama-cuda.zip"
try {
    Invoke-WebRequest -Uri $LlamaUrl -OutFile $LlamaZip -TimeoutSec 3600 -MaximumRetryCount 3
} catch { Write-Err "Не удалось скачать llama.cpp CUDA: $_" }

Write-Step "[3/4] Скачивание cudart 13.3 (~391 MB)..."
$CudartZip = Join-Path $TmpDir "cudart.zip"
try {
    Invoke-WebRequest -Uri $CudartUrl -OutFile $CudartZip -TimeoutSec 3600 -MaximumRetryCount 3
} catch { Write-Err "Не удалось скачать cudart: $_" }

Write-Step "[4/4] Распаковка llama.cpp и cudart в $LlamaDir..."
Expand-Archive -Force -LiteralPath $LlamaZip -DestinationPath $LlamaDir -ErrorAction Stop
Expand-Archive -Force -LiteralPath $CudartZip -DestinationPath $LlamaDir -ErrorAction Stop
Write-Ok "Распаковано в $LlamaDir"

# Проверка
$LlamaServer = Join-Path $LlamaDir "llama-server.exe"
if (-not (Test-Path $LlamaServer)) { Write-Err "llama-server.exe не найден после распаковки" }
Write-Ok "llama-server.exe найден"

# Очистка
Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue

Write-Host "`n======================================================================"
Write-Host "ГОТОВО. Проверка версии llama-server:" -ForegroundColor Green
& $LlamaServer --version
Write-Host ""
Write-Host "Модель:  $ModelDir\Bonsai-8B-Q1_0.gguf" -ForegroundColor Green
Write-Host "Runtime: $LlamaDir" -ForegroundColor Green
Write-Host ""
Write-Host "Теперь можно запустить:" -ForegroundColor Cyan
Write-Host "  scripts\start_server.ps1"
Write-Host ""
Write-Host "Или MCP-сервер поднимет модель автоматически при первом вызове."
Write-Host "======================================================================"
Pause
