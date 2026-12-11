"""Конфигурация сервиса.

Значения читаются из двух файлов в корне проекта:
  * ``.env.example`` — значения по умолчанию, которые лежат в репозитории;
  * ``.env`` — локальные переопределения (в git не попадает).

Такой порядок повторяет подход курса: репозиторий остаётся самодостаточным,
а секреты и локальные адреса живут только на машине разработчика.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict[str, str]:
    """Загружает переменные окружения из .env.example и .env и возвращает их снимок."""
    load_dotenv(PROJECT_ROOT / ".env.example")
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    return dict(os.environ)


CONFIG = load_config()


def get(name: str, default: str | None = None) -> str | None:
    """Возвращает значение настройки или ``default``."""
    value = CONFIG.get(name)
    return value if value not in (None, "") else default


def project_path(relative: str) -> Path:
    """Путь относительно корня проекта (не зависит от текущего каталога)."""
    path = Path(relative)
    return path if path.is_absolute() else PROJECT_ROOT / path


def export_to_environ(*names: str) -> None:
    """Пробрасывает настройки в ``os.environ`` для модулей, читающих окружение напрямую."""
    for name in names:
        value = get(name)
        if value is not None:
            os.environ[name] = value
