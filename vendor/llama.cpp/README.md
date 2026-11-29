# vendor/llama.cpp

Собранный runtime `llama-server`, которым компрессор поднимает модель
(см. `bonsai_compressor/model_server.py`). Путь относительный:

```yaml
server_launch:
  llama_bin: "vendor/llama.cpp/bin/cuda/llama-server.exe"
```

## Почему файлов нет в репозитории

Сборка CUDA весит около 0.6 ГБ, а один только `cublasLt64_13.dll` — порядка
460 МБ. GitHub не принимает файлы больше 100 МБ, поэтому `*.dll` и `*.exe`
перечислены в `.gitignore`.

## Как восстановить

Вариант 1 — скопировать готовую сборку:

```bash
python -X utf8 scripts/fetch_models.py --llama-src /path/to/llama.cpp/bin/cuda
```

Вариант 2 — собрать самому (нужна CUDA):

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j --target llama-server
# затем положить содержимое build/bin/Release в vendor/llama.cpp/bin/cuda/
```

Вариант 3 — не копировать вовсе, а указать путь через окружение:

```bash
export BCC_LLAMA_BIN=/path/to/llama-server.exe
```

## Проверка

```bash
python -X utf8 scripts/fetch_models.py
```

Если сборка без CUDA, поднимите модель в режиме RAM: MCP сам повторит запуск
с `-ngl 0` при нехватке VRAM (см. `server_launch.allow_ram_fallback`).