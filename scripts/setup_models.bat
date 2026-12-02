@echo off
chcp 65001 >nul
REM =====================================================================
REM Setup Models for Bonsai-compression (MCP)
REM Скачивает GGUF модель Bonsai-8B-Q1_0 и llama.cpp b10683 CUDA 13.3
REM Запуск: scripts\setup_models.bat
REM =====================================================================

set "REPO_ROOT=%~dp0.."
set "MODEL_DIR=%REPO_ROOT%models\Bonsai-8B"
set "LLAMA_DIR=%REPO_ROOT%vendor\llama.cpp\bin\cuda"
set "TMP_DIR=%REPO_ROOT%_tmp_dl"

mkdir "%MODEL_DIR%" 2>nul
mkdir "%LLAMA_DIR%" 2>nul
mkdir "%TMP_DIR%" 2>nul

echo [1/4] Скачивание модели Bonsai-8B-Q1_0.gguf (1.1 GB)...
curl -L --retry 3 --fail --max-time 3600 ^
     -o "%TMP_DIR%\Bonsai-8B-Q1_0.gguf" ^
     "https://huggingface.co/prism-ml/Bonsai-8B-gguf/resolve/main/Bonsai-8B-Q1_0.gguf"
if errorlevel 1 (
    echo ОШИБКА: не удалось скачать модель
    exit /b 1
)
move /y "%TMP_DIR%\Bonsai-8B-Q1_0.gguf" "%MODEL_DIR%\Bonsai-8B-Q1_0.gguf"
echo OK: модель -> %MODEL_DIR%\Bonsai-8B-Q1_0.gguf

echo.
echo [2/4] Скачивание llama.cpp b10683 CUDA 13.3 (146 MB)...
curl -L --retry 3 --fail --max-time 1800 ^
     -o "%TMP_DIR%\llama-cuda.zip" ^
     "https://github.com/ggml-org/llama.cpp/releases/download/b10683/llama-b10683-bin-win-cuda-13.3-x64.zip"
if errorlevel 1 (
    echo ОШИБКА: не удалось скачать llama.cpp CUDA
    exit /b 1
)

echo [3/4] Скачивание cudart 13.3 (391 MB)...
curl -L --retry 3 --fail --max-time 1800 ^
     -o "%TMP_DIR%\cudart.zip" ^
     "https://github.com/ggml-org/llama.cpp/releases/download/b10683/cudart-llama-bin-win-cuda-13.3-x64.zip"
if errorlevel 1 (
    echo ОШИБКА: не удалось скачать cudart
    exit /b 1
)

echo [4/4] Распаковка llama.cpp и cudart в %LLAMA_DIR%...
powershell -NoProfile -Command ^
    "Expand-Archive -Force -LiteralPath '%TMP_DIR%\llama-cuda.zip' -DestinationPath '%LLAMA_DIR%'" ^
    2>&1 | findstr /v "Expand-Archive"
if errorlevel 1 (
    echo ОШИБКА: распаковка llama-cuda.zip
    exit /b 1
)
powershell -NoProfile -Command ^
    "Expand-Archive -Force -LiteralPath '%TMP_DIR%\cudart.zip' -DestinationPath '%LLAMA_DIR%'" ^
    2>&1 | findstr /v "Expand-Archive"
if errorlevel 1 (
    echo ОШИБКА: распаковка cudart.zip
    exit /b 1
)

REM Проверка: llama-server.exe должен быть в %LLAMA_DIR%
if not exist "%LLAMA_DIR%\llama-server.exe" (
    echo ОШИБКА: llama-server.exe не найден после распаковки
    exit /b 1
)

REM Очистка временных файлов
rmdir /s /q "%TMP_DIR%" 2>nul

echo.
echo =====================================================================
echo ГОТОВО. Проверка:
"%LLAMA_DIR%\llama-server.exe" --version
echo.
echo Модель:        %MODEL_DIR%\Bonsai-8B-Q1_0.gguf
echo Runtime:       %LLAMA_DIR%
echo.
echo Теперь можно запустить:  scripts\start_server.ps1
echo Или MCP-сервер поднимет модель автоматически при первом вызове.
pause
