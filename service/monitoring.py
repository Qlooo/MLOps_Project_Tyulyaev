"""Мониторинг сервиса: задержки, ошибки, дрейф данных и журнал прогнозов.

Модуль не зависит от Flask и легко тестируется:

* :class:`MetricsRegistry` — счётчики запросов/ошибок и перцентили задержки;
* :class:`DriftDetector` — PSI по эталонному распределению из
  ``reports/reference_stats.json`` (его сохраняет ``train.py``);
* функции журнала прогнозов в SQLite — основа дашборда;
* :func:`prometheus_text` — экспозиция метрик в текстовом формате Prometheus.
"""
from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from collections import deque
from contextlib import closing
from pathlib import Path

import numpy as np

from service.config import project_path

#: Пороги интерпретации PSI, принятые в индустрии.
PSI_WARNING = 0.1
PSI_CRITICAL = 0.25

#: Сколько последних запросов учитывается в перцентилях задержки.
LATENCY_WINDOW = 1000

#: Сколько последних векторов признаков хранится для расчёта дрейфа.
DRIFT_WINDOW = 500


# ---------------------------------------------------------------------------
# Счётчики и перцентили
# ---------------------------------------------------------------------------

def percentile(values: list[float], q: float) -> float:
    """Линейная интерполяция перцентиля (как numpy.percentile, без зависимостей)."""
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


class MetricsRegistry:
    """Потокобезопасные счётчики HTTP-запросов и задержек."""

    def __init__(self, window: int = LATENCY_WINDOW) -> None:
        self._lock = threading.Lock()
        self._latencies: deque[float] = deque(maxlen=window)
        self._requests = 0
        self._errors = 0
        self._window = window
        self._started_at = time.time()

    def observe(self, duration_ms: float, status_code: int) -> None:
        """Учитывает один запрос: длительность в мс и HTTP-статус ответа."""
        with self._lock:
            self._requests += 1
            self._latencies.append(float(duration_ms))
            if status_code >= 500:
                self._errors += 1

    def snapshot(self) -> dict:
        """Снимок метрик: объём, доля ошибок, перцентили задержки, uptime."""
        with self._lock:
            latencies = list(self._latencies)
            requests = self._requests
            errors = self._errors
        return {
            "requests_total": requests,
            "errors_total": errors,
            "error_rate": (errors / requests) if requests else 0.0,
            "latency_ms": {
                "p50": round(percentile(latencies, 0.50), 2),
                "p95": round(percentile(latencies, 0.95), 2),
                "p99": round(percentile(latencies, 0.99), 2),
                "avg": round(float(np.mean(latencies)) if latencies else 0.0, 2),
                "max": round(max(latencies, default=0.0), 2),
            },
            "window": self._window,
            "samples_in_window": len(latencies),
            "uptime_seconds": round(time.time() - self._started_at, 1),
        }

    def reset(self) -> None:
        with self._lock:
            self._latencies.clear()
            self._requests = 0
            self._errors = 0
            self._started_at = time.time()


# ---------------------------------------------------------------------------
# Дрейф данных (PSI)
# ---------------------------------------------------------------------------

def psi(expected: list[float], actual: list[float]) -> float:
    """Population Stability Index между двумя наборами долей корзин.

    PSI < 0.1 — распределение стабильно, 0.1–0.25 — умеренный сдвиг,
    > 0.25 — значимый сдвиг, модель стоит переобучить.
    """
    eps = 1e-4
    expected_arr = np.clip(np.asarray(expected, dtype=float), eps, None)
    actual_arr = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((actual_arr - expected_arr) * np.log(actual_arr / expected_arr)))


def drift_status(value: float) -> str:
    """Словесная интерпретация PSI: stable / warning / critical."""
    if value >= PSI_CRITICAL:
        return "critical"
    if value >= PSI_WARNING:
        return "warning"
    return "stable"


class DriftDetector:
    """Считает PSI признаков запросов относительно эталона обучения."""

    def __init__(self, reference: dict | None = None, window: int = DRIFT_WINDOW) -> None:
        self._lock = threading.Lock()
        self._reference = reference or {}
        self._samples: deque[dict] = deque(maxlen=window)
        self._window = window

    @classmethod
    def from_file(cls, path: str | Path, window: int = DRIFT_WINDOW) -> DriftDetector:
        """Загружает эталон из JSON; при отсутствии файла детектор неактивен."""
        file_path = Path(path)
        if not file_path.exists():
            return cls(reference=None, window=window)
        try:
            reference = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls(reference=None, window=window)
        return cls(reference=reference, window=window)

    @property
    def active(self) -> bool:
        return bool(self._reference.get("features"))

    def add(self, features: dict) -> None:
        """Добавляет вектор признаков из запроса в окно наблюдения."""
        with self._lock:
            self._samples.append(dict(features))

    def compute(self) -> dict:
        """PSI по каждому признаку и итоговый статус по максимальному PSI."""
        with self._lock:
            samples = list(self._samples)
        reference_features = self._reference.get("features", {})
        if not reference_features:
            return {"available": False, "reason": "reference_stats.json не найден — обучите модель"}
        if not samples:
            return {
                "available": True,
                "samples": 0,
                "status": "stable",
                "max_psi": 0.0,
                "features": {},
            }

        per_feature: dict[str, dict] = {}
        for name, ref in reference_features.items():
            values = [sample.get(name) for sample in samples if sample.get(name) is not None]
            if not values:
                continue
            if ref.get("type") == "binary":
                actual_share = float(np.mean([float(value) for value in values]))
                value = psi([1 - ref["share"], ref["share"]], [1 - actual_share, actual_share])
            else:
                edges = np.asarray(ref["edges"], dtype=float)
                counts, _ = np.histogram(np.asarray(values, dtype=float), bins=edges)
                total = counts.sum()
                if total == 0:
                    continue
                value = psi(ref["proportions"], (counts / total).tolist())
            per_feature[name] = {"psi": round(value, 4), "status": drift_status(value)}

        max_psi = max((item["psi"] for item in per_feature.values()), default=0.0)
        return {
            "available": True,
            "samples": len(samples),
            "status": drift_status(max_psi),
            "max_psi": round(max_psi, 4),
            "features": per_feature,
            "thresholds": {"warning": PSI_WARNING, "critical": PSI_CRITICAL},
        }


# ---------------------------------------------------------------------------
# Журнал прогнозов (SQLite)
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS prediction_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    area REAL NOT NULL,
    rooms INTEGER NOT NULL,
    floor INTEGER NOT NULL,
    total_floors INTEGER NOT NULL,
    price INTEGER NOT NULL,
    duration_ms REAL,
    model TEXT
);
CREATE INDEX IF NOT EXISTS idx_prediction_logs_created_at ON prediction_logs(created_at);
"""


def init_prediction_log(path: str | Path) -> Path:
    """Создаёт файл журнала прогнозов и таблицу, если их ещё нет."""
    db_path = project_path(str(path))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as connection:
        connection.executescript(SCHEMA)
        connection.commit()
    return db_path


def log_prediction(
    path: str | Path,
    *,
    area: float,
    rooms: int,
    floor: int,
    total_floors: int,
    price: int,
    duration_ms: float | None = None,
    model: str | None = None,
) -> None:
    """Пишет одну строку журнала прогнозов."""
    db_path = project_path(str(path))
    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute(
            "INSERT INTO prediction_logs (area, rooms, floor, total_floors, price, duration_ms, model) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (area, rooms, floor, total_floors, price, duration_ms, model),
        )
        connection.commit()


def recent_predictions(path: str | Path, limit: int = 20) -> list[dict]:
    """Последние прогнозы — для таблицы на дашборде."""
    db_path = project_path(str(path))
    if not db_path.exists():
        return []
    with closing(sqlite3.connect(db_path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT created_at, area, rooms, floor, total_floors, price, duration_ms, model "
            "FROM prediction_logs ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(row) for row in rows]


def prediction_totals(path: str | Path) -> dict:
    """Агрегаты по журналу: число прогнозов, средняя цена, активность за сутки."""
    db_path = project_path(str(path))
    if not db_path.exists():
        return {"count": 0, "avg_price": None, "last_24h": 0}
    with closing(sqlite3.connect(db_path)) as connection:
        count, avg_price = connection.execute(
            "SELECT COUNT(*), AVG(price) FROM prediction_logs"
        ).fetchone()
        last_24h = connection.execute(
            "SELECT COUNT(*) FROM prediction_logs "
            "WHERE created_at >= datetime('now', '-1 day')"
        ).fetchone()[0]
    return {
        "count": int(count or 0),
        "avg_price": round(avg_price) if avg_price is not None else None,
        "last_24h": int(last_24h or 0),
    }


# ---------------------------------------------------------------------------
# Экспозиция для Prometheus
# ---------------------------------------------------------------------------

def prometheus_text(metrics: dict, drift: dict) -> str:
    """Формат Prometheus text/plain версии 0.0.4."""
    latency = metrics["latency_ms"]
    lines = [
        "# HELP ml_service_requests_total Всего HTTP-запросов к сервису",
        "# TYPE ml_service_requests_total counter",
        f"ml_service_requests_total {metrics['requests_total']}",
        "# HELP ml_service_errors_total Ответы с кодом 5xx",
        "# TYPE ml_service_errors_total counter",
        f"ml_service_errors_total {metrics['errors_total']}",
        "# HELP ml_service_error_rate Доля 5xx среди всех запросов",
        "# TYPE ml_service_error_rate gauge",
        f"ml_service_error_rate {metrics['error_rate']:.4f}",
        "# HELP ml_service_uptime_seconds Время работы процесса",
        "# TYPE ml_service_uptime_seconds gauge",
        f"ml_service_uptime_seconds {metrics['uptime_seconds']}",
        "# HELP ml_service_latency_ms Задержка обработки запросов, мс",
        "# TYPE ml_service_latency_ms gauge",
    ]
    for quantile, value in (("0.5", latency["p50"]), ("0.95", latency["p95"]), ("0.99", latency["p99"])):
        lines.append(f'ml_service_latency_ms{{quantile="{quantile}"}} {value}')
    lines += [
        "# HELP ml_service_drift_psi PSI признака относительно обучающего распределения",
        "# TYPE ml_service_drift_psi gauge",
    ]
    for name, item in drift.get("features", {}).items():
        lines.append(f'ml_service_drift_psi{{feature="{name}"}} {item["psi"]}')
    lines += [
        "# HELP ml_service_drift_samples Наблюдений в окне расчёта дрейфа",
        "# TYPE ml_service_drift_samples gauge",
        f"ml_service_drift_samples {drift.get('samples', 0)}",
    ]
    return "\n".join(lines) + "\n"
