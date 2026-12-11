"""Обучение модели с трекингом в MLflow и регистрацией чемпиона.

Скрипт делает полный цикл:

1. читает признаки из ``features/train_features.csv`` (готовит ``preprocess.py``);
2. валидирует модель по holdout и по K-Fold кросс-валидации;
3. логирует параметры, метрики и артефакты в MLflow;
4. регистрирует модель в Model Registry и назначает алиас ``champion``;
5. сохраняет ``models/champion.pkl`` — его подхватывает сервис без MLflow;
6. пишет ``reports/metrics.json`` (метрики DVC) и
   ``reports/reference_stats.json`` — эталонное распределение признаков для
   мониторинга дрейфа.

Запуск::

    python train.py                       # параметры из params.yaml
    python train.py --params params.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from service.config import PROJECT_ROOT, get

logger = logging.getLogger("train")

FEATURE_COLUMNS = [
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
]
TARGET_COLUMN = "price"
BINARY_FEATURES = ["rooms_1", "rooms_2", "rooms_3", "first_floor", "last_floor"]

DATA_PATH = PROJECT_ROOT / "features" / "train_features.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "champion.pkl"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"
PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "predictions.csv"
REFERENCE_STATS_PATH = PROJECT_ROOT / "reports" / "reference_stats.json"


# ---------------------------------------------------------------------------
# Параметры и данные
# ---------------------------------------------------------------------------

def configure_logging() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)


def load_params(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return (yaml.safe_load(file) or {}).get("train", {})


def load_data(path: Path, trim_quantiles: tuple[float, float] = (0.01, 0.99)) -> pd.DataFrame:
    """Читает признаки, чистит пропуски, выбросы и приводит типы к сервисным."""
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден файл с признаками: {path}. Сначала выполните `python preprocess.py`."
        )

    df = pd.read_csv(path)
    logger.info("Загружено строк: %d", len(df))

    missing = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns)
    if missing:
        raise ValueError(f"В CSV отсутствуют колонки: {sorted(missing)}")

    df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy().dropna()
    df = df[(df[TARGET_COLUMN] > 0) & (df["total_meters"] > 0) & (df["floors_count"] >= 1)]

    low, high = df[TARGET_COLUMN].quantile(trim_quantiles)
    df = df[df[TARGET_COLUMN].between(low, high)]

    df["total_meters"] = df["total_meters"].astype("float64")
    df["floors_count"] = df["floors_count"].astype("int64")
    for column in ("rooms_1", "rooms_2", "rooms_3"):
        df[column] = df[column].astype("int64")
    for column in ("first_floor", "last_floor"):
        df[column] = df[column].astype(bool)

    if len(df) < 50:
        raise ValueError("Слишком мало данных для обучения (< 50 строк).")
    logger.info("После очистки: %d строк", len(df))
    return df.reset_index(drop=True)


def build_model(params: dict):
    """Ridge/Linear в Pipeline со StandardScaler; цель — log1p(price)."""
    if params.get("model", "ridge") == "ridge":
        regressor = Ridge(alpha=float(params.get("alpha", 100)), random_state=params.get("random_state", 42))
    else:
        regressor = LinearRegression()

    pipeline = Pipeline([("scaler", StandardScaler()), ("regressor", regressor)])
    if params.get("log_target", True):
        return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)
    return pipeline


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------

def evaluate(y_true, y_pred) -> dict:
    """Считает MAE, MAPE, RMSE и R² в рублях."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def cross_validate_model(model, X, y, folds: int, random_state: int) -> dict:
    """K-Fold кросс-валидация на обучающей части: устойчивость метрик."""
    if folds < 2 or folds > len(X):
        return {}
    scores = cross_validate(
        model,
        X,
        y,
        cv=KFold(n_splits=folds, shuffle=True, random_state=random_state),
        scoring=("neg_mean_absolute_error", "r2"),
    )
    return {
        "cv_folds": folds,
        "cv_mae_mean": float(-scores["test_neg_mean_absolute_error"].mean()),
        "cv_mae_std": float(scores["test_neg_mean_absolute_error"].std()),
        "cv_r2_mean": float(scores["test_r2"].mean()),
        "cv_r2_std": float(scores["test_r2"].std()),
    }


def baseline_metrics(y_true, y_pred_baseline) -> dict:
    """Метрики константного baseline — точка отсчёта для сравнения."""
    return {
        "baseline_mae": float(mean_absolute_error(y_true, y_pred_baseline)),
        "baseline_mape": float(mean_absolute_percentage_error(y_true, y_pred_baseline)),
    }


# ---------------------------------------------------------------------------
# Эталонное распределение для мониторинга дрейфа
# ---------------------------------------------------------------------------

def reference_stats(df: pd.DataFrame, bins: int = 10) -> dict:
    """Сохраняет распределение признаков обучения — базу для расчёта PSI.

    Для числовых признаков хранятся границы корзин по квантилям и доли
    наблюдений в каждой корзине; для бинарных — долю единиц.
    """
    stats: dict[str, dict] = {}
    for column in FEATURE_COLUMNS:
        values = df[column].astype(float)
        if column in BINARY_FEATURES:
            stats[column] = {"type": "binary", "share": float(values.mean())}
            continue
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
        edges = np.unique(np.concatenate([[-np.inf], edges, [np.inf]]))
        proportions, _ = np.histogram(values, bins=edges)
        stats[column] = {
            "type": "numeric",
            "edges": [float(edge) for edge in edges],
            "proportions": (proportions / max(proportions.sum(), 1)).tolist(),
            "mean": float(values.mean()),
            "p50": float(values.median()),
        }
    return {"n_samples": int(len(df)), "features": stats}


# ---------------------------------------------------------------------------
# Метаданные версии
# ---------------------------------------------------------------------------

def git_commit() -> str:
    """Хеш текущего коммита — связывает модель с кодом (если git доступен)."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=PROJECT_ROOT,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def data_version() -> str:
    """MD5 версии датасета из data.dvc — связывает модель с данными DVC."""
    dvc_file = PROJECT_ROOT / "data.dvc"
    if not dvc_file.exists():
        return "unknown"
    content = yaml.safe_load(dvc_file.read_text(encoding="utf-8")) or {}
    for entry in content.get("outs", []):
        if entry.get("md5"):
            return str(entry["md5"])
    return "unknown"


# ---------------------------------------------------------------------------
# Основной сценарий
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение модели цены квартиры")
    parser.add_argument("--params", default=str(PROJECT_ROOT / "params.yaml"))
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--register", action="store_true", default=True, help="Регистрировать модель")
    parser.add_argument("--no-register", dest="register", action="store_false")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)
    params = load_params(Path(args.params))

    random_state = int(params.get("random_state", 42))
    df = load_data(Path(args.data))
    X, y = df[FEATURE_COLUMNS], df[TARGET_COLUMN].astype("float64")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(params.get("test_size", 0.2)), random_state=random_state
    )

    tracking_uri = get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(params.get("experiment_name", "domclick_price_regression"))
    model_name = params.get("registered_model_name", "HousePriceRidge")
    alias = params.get("champion_alias", "champion")

    model = build_model(params)
    run_name = f"{params.get('model', 'ridge')}_alpha={params.get('alpha', 100)}"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "git_commit": git_commit(),
                "data_version": data_version(),
                "pipeline": "dvc repro train",
            }
        )
        mlflow.log_params(
            {
                "model": params.get("model", "ridge"),
                "alpha": params.get("alpha", 100),
                "test_size": params.get("test_size", 0.2),
                "random_state": random_state,
                "log_target": params.get("log_target", True),
                "n_samples": len(df),
                "n_train": len(X_train),
                "n_test": len(X_test),
                "features": ",".join(FEATURE_COLUMNS),
            }
        )

        model.fit(X_train, y_train)
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        train_metrics = evaluate(y_train, y_pred_train)
        test_metrics = evaluate(y_test, y_pred_test)
        cv_metrics = cross_validate_model(
            build_model(params), X_train, y_train, int(params.get("cv_folds", 5)), random_state
        )
        baseline = baseline_metrics(y_test, np.full(len(y_test), float(y.median())))

        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metrics(cv_metrics)
        mlflow.log_metrics(baseline)
        mlflow.log_metric("mae_improvement_vs_baseline", 1 - test_metrics["mae"] / baseline["baseline_mae"])

        logger.info("Метрики на train: %s", {k: round(v, 4) for k, v in train_metrics.items()})
        logger.info("Метрики на test:  %s", {k: round(v, 4) for k, v in test_metrics.items()})
        logger.info("K-Fold: %s", {k: round(v, 4) for k, v in cv_metrics.items()})
        logger.info("Baseline MAE: %.0f ₽, улучшение: %.1f%%", baseline["baseline_mae"],
                    100 * (1 - test_metrics["mae"] / baseline["baseline_mae"]))

        # Коэффициенты на стандартизованных признаках — для интерпретации.
        fitted = model.regressor_ if params.get("log_target", True) else model
        coefficients = fitted.named_steps["regressor"]
        if hasattr(coefficients, "coef_"):
            coefs = dict(zip(FEATURE_COLUMNS, map(float, coefficients.coef_), strict=False))
            mlflow.log_dict(coefs, "coefficients.json")
            logger.info("Коэффициенты: %s", {k: round(v, 3) for k, v in coefs.items()})

        # Артефакты: пакет модели для Model Registry.
        signature = infer_signature(X_test.head(5), y_pred_test[:5])
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=X_test.head(3),
            signature=signature,
            registered_model_name=model_name if args.register else None,
        )

        if args.register and model_info.registered_model_version:
            client = MlflowClient()
            version = str(model_info.registered_model_version)
            description = (
                f"Ridge(alpha={params.get('alpha', 100)}) на 7 признаках, цель log1p(price). "
                f"test MAE = {test_metrics['mae']:.0f} ₽, MAPE = {test_metrics['mape']:.1%}"
            )
            client.update_model_version(model_name, version, description=description)
            client.set_registered_model_alias(model_name, alias, version)
            client.set_model_version_tag(model_name, version, "stage", alias)
            client.set_model_version_tag(model_name, version, "git_commit", git_commit())
            logger.info("Модель %s v%s зарегистрирована с алиасом @%s", model_name, version, alias)

        # Предсказания для анализа ошибок и DVC-графиков.
        predictions = pd.DataFrame(
            {
                **{column: X_test[column].values for column in FEATURE_COLUMNS},
                "y_true": y_test.values,
                "y_pred": y_pred_test,
                "abs_error": np.abs(y_test.values - y_pred_test),
            }
        )
        PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(PREDICTIONS_PATH, index=False)
        mlflow.log_artifact(str(PREDICTIONS_PATH), artifact_path="predictions")

        metrics_payload = {
            "model": params.get("model", "ridge"),
            "alpha": params.get("alpha", 100),
            "n_samples": len(df),
            "train": train_metrics,
            "test": test_metrics,
            **{key: value for key, value in cv_metrics.items() if key != "cv_folds"},
            **baseline,
        }
        METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        mlflow.log_artifact(str(METRICS_PATH))

        stats = reference_stats(df)
        REFERENCE_STATS_PATH.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        mlflow.log_artifact(str(REFERENCE_STATS_PATH), artifact_path="monitoring")

        # Локальная копия чемпиона: сервис работает без MLflow-сервера.
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        mlflow.log_artifact(str(MODEL_PATH), artifact_path="model_pickle")
        logger.info("Чемпион сохранён: %s", MODEL_PATH)
        logger.info("MLflow run_id: %s", run.info.run_id)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
