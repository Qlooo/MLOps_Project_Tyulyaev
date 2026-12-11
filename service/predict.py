"""Модели предсказания стоимости квартиры.

Каждая модель — функция, принимающая матрицу признаков ``X`` (список строк
в порядке :data:`FEATURES`) и возвращающая последовательность цен в рублях.

Чтобы добавить модель, достаточно объявить функцию и зарегистрировать её
в :data:`MODELS` — она сразу станет доступна через ``--model`` и ``MODEL_NAME``.

Поддерживается загрузка обученной модели:
  * из MLflow Model Registry по алиасу ``champion`` (``MLFLOW_TRACKING_URI``
    и ``MLFLOW_MODEL_NAME``);
  * из локального pickle-файла (``CHAMPION_PATH``, ``models/champion.pkl``,
    ``models/lin_reg.pkl``), который сохраняет ``train.py``.
"""
from __future__ import annotations

import logging
import os

import joblib
import pandas as pd

from service.config import get, project_path

logger = logging.getLogger(__name__)

FEATURES = (
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
)

#: Цена-заглушка: медиана рынка Москвы на момент сбора данных (в рублях).
BASELINE_PRICE = 10_000_000


def _as_frame(X) -> pd.DataFrame:
    """Приводит вход модели к DataFrame с типами, на которых она обучалась."""
    df = pd.DataFrame(X, columns=FEATURES)
    df["total_meters"] = df["total_meters"].astype("float64")
    df["floors_count"] = df["floors_count"].astype("int64")
    for column in ("rooms_1", "rooms_2", "rooms_3"):
        df[column] = df[column].astype("int64")
    for column in ("first_floor", "last_floor"):
        df[column] = df[column].astype(bool)
    return df


def baseline_const():
    """Константный baseline: предсказывает одну и ту же цену для всех квартир."""

    def predict(X):
        return [float(BASELINE_PRICE) for _ in X]

    return predict


# ---------------------------------------------------------------------------
# Загрузка обученной модели
# ---------------------------------------------------------------------------

CHAMPION_TAG = get("CHAMPION_TAG", "champion")
MLFLOW_TRACKING_URI = get("MLFLOW_TRACKING_URI")
MLFLOW_MODEL_NAME = get("MLFLOW_MODEL_NAME")
CHAMPION_PATH = get("CHAMPION_PATH")


def _wrap_sklearn_model(model):
    """Оборачивает sklearn-модель в предиктор с приведением типов признаков."""

    def predict(X):
        return model.predict(_as_frame(X))

    return predict


def _load_from_file():
    """Ищет обученную модель в локальных pickle-файлах."""
    candidates = [
        CHAMPION_PATH,
        os.path.join("models", f"{CHAMPION_TAG}.pkl"),
        os.path.join("models", "lin_reg.pkl"),
        os.path.join("service", "models", f"{CHAMPION_TAG}.pkl"),
    ]
    for path in candidates:
        if not path:
            continue
        resolved = project_path(path)
        if resolved.is_file():
            logger.info("Загружаем модель из файла: %s", resolved)
            return _wrap_sklearn_model(joblib.load(resolved))
    return None


def _load_from_mlflow():
    """Загружает champion-модель из MLflow Model Registry (алиас, затем тег)."""
    if not MLFLOW_TRACKING_URI or not MLFLOW_MODEL_NAME:
        return None
    try:
        import mlflow
        from mlflow.exceptions import MlflowException
        from mlflow.tracking import MlflowClient
    except ImportError:
        logger.warning("mlflow не установлен, пропускаем загрузку модели из реестра")
        return None

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    model_uri = None

    try:
        version = client.get_model_version_by_alias(MLFLOW_MODEL_NAME, CHAMPION_TAG).version
        model_uri = f"models:/{MLFLOW_MODEL_NAME}@{CHAMPION_TAG}"
        logger.info("Найдена модель %s по алиасу @%s (v%s)", MLFLOW_MODEL_NAME, CHAMPION_TAG, version)
    except MlflowException:
        pass

    if model_uri is None:
        versions = client.search_model_versions(f"name='{MLFLOW_MODEL_NAME}'")
        tagged = [v for v in versions if str(v.tags.get("stage", "")).lower() == CHAMPION_TAG.lower()]
        if not tagged:
            logger.warning("Модель '%s' с алиасом/тегом '%s' не найдена", MLFLOW_MODEL_NAME, CHAMPION_TAG)
            return None
        best = max(tagged, key=lambda v: int(v.version))
        model_uri = f"models:/{MLFLOW_MODEL_NAME}/{best.version}"

    logger.info("Загружаем champion-модель из MLflow: %s", model_uri)
    loaded = mlflow.sklearn.load_model(model_uri)
    return _wrap_sklearn_model(loaded)


def mlflow_champion():
    """Модель из MLflow Registry с откатом на локальный файл."""
    predictor = _load_from_mlflow() or _load_from_file()
    if predictor is None:
        raise RuntimeError(
            "Не удалось загрузить champion-модель: в MLflow Registry и в локальных файлах её нет. "
            "Обучите модель командой `python train.py` или соберите артефакт из MLflow."
        )
    return predictor


def lin_reg():
    """Обученная линейная/Ridge-модель: локальный файл, затем MLflow Registry."""
    predictor = _load_from_file() or _load_from_mlflow()
    if predictor is None:
        raise RuntimeError(
            "Модель ещё не обучена. Запустите `python train.py` (он сохранит models/champion.pkl) "
            "или используйте baseline: `python service/app.py -m baseline_const`."
        )
    return predictor


# ---------------------------------------------------------------------------
# Публичный API
# ---------------------------------------------------------------------------

MODELS = {
    "baseline_const": baseline_const,
    "lin_reg": lin_reg,
    "mlflow_champion": mlflow_champion,
}


def get_predictor(name: str):
    """Возвращает предиктор по имени модели из :data:`MODELS`."""
    if name not in MODELS:
        raise RuntimeError(
            f"Неизвестная модель '{name}'. Доступны: {', '.join(sorted(MODELS))} или путь к .pkl"
        )
    return MODELS[name]()
