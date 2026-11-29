#!/usr/bin/env python
"""Точка входа MCP-сервера.

Запуск (Windows):  python -X utf8 scripts/run_mcp_server.py
Транспорт — stdio, как и требует MCP-протокол.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from bonsai_compressor.server import main  # noqa: E402

if __name__ == "__main__":
    main()
