"""Общие настройки pytest.

Корень проекта добавляется в ``sys.path``, чтобы тесты могли импортировать
пакет ``service`` независимо от того, откуда запущен pytest. Здесь же задаются
безопасные значения переменных окружения для тестов.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Тестовый токен: используется, только если APP_TOKEN не задан окружением.
os.environ.setdefault("APP_TOKEN", "test-token")
