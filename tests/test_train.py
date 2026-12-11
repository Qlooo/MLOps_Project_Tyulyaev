"""Тесты подготовки данных к обучению и метрик модели."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from train import FEATURE_COLUMNS, build_model, cross_validate_model, evaluate, load_data, reference_stats


def make_dataset(rows: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    area = rng.uniform(30, 100, rows).round(1)
    floors = rng.integers(5, 25, rows)
    rooms = rng.integers(0, 4, rows)
    data = pd.DataFrame(
        {
            "total_meters": area,
            "floors_count": floors,
            "rooms_1": (rooms == 1).astype(int),
            "rooms_2": (rooms == 2).astype(int),
            "rooms_3": (rooms >= 3).astype(int),
            "first_floor": rng.integers(0, 2, rows).astype(bool),
            "last_floor": rng.integers(0, 2, rows).astype(bool),
            "price": area * 250_000 + rng.normal(0, 1_000_000, rows),
        }
    )
    return data[FEATURE_COLUMNS + ["price"]]


@pytest.fixture()
def dataset_file(tmp_path):
    path = tmp_path / "train_features.csv"
    make_dataset().to_csv(path, index=False)
    return path


def test_load_data_sets_service_dtypes(dataset_file):
    df = load_data(dataset_file)

    assert len(df) > 50
    assert df["total_meters"].dtype == "float64"
    assert df["floors_count"].dtype == "int64"
    assert df["first_floor"].dtype == bool
    assert set(FEATURE_COLUMNS + ["price"]) == set(df.columns)


def test_load_data_rejects_tiny_dataset(tmp_path):
    path = tmp_path / "tiny.csv"
    make_dataset(rows=10).to_csv(path, index=False)

    with pytest.raises(ValueError, match="мало данных"):
        load_data(path)


def test_load_data_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "absent.csv")


def test_model_predicts_prices_in_rubles(dataset_file):
    df = load_data(dataset_file)
    model = build_model({"model": "ridge", "alpha": 100, "log_target": True})
    model.fit(df[FEATURE_COLUMNS], df["price"])

    predictions = model.predict(df[FEATURE_COLUMNS].head(5))

    assert len(predictions) == 5
    assert (predictions > 0).all()
    assert predictions.dtype == "float64"


def test_linear_model_without_log_target(dataset_file):
    df = load_data(dataset_file)
    model = build_model({"model": "linear", "log_target": False})
    model.fit(df[FEATURE_COLUMNS], df["price"])

    assert model.predict(df[FEATURE_COLUMNS].head(3)).shape == (3,)


def test_evaluate_returns_expected_metrics():
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 33.0])

    metrics = evaluate(y_true, y_pred)

    assert metrics["mae"] == pytest.approx(7 / 3)
    assert metrics["rmse"] == pytest.approx(np.sqrt(17 / 3))
    assert metrics["r2"] == pytest.approx(0.915)
    assert set(metrics) == {"mae", "mape", "rmse", "r2"}


def test_evaluate_mape_is_fraction():
    metrics = evaluate(np.array([100.0]), np.array([90.0]))

    assert metrics["mape"] == pytest.approx(0.1)


def test_cross_validation_returns_stability_metrics(dataset_file):
    df = load_data(dataset_file)
    model = build_model({"model": "ridge", "alpha": 100})

    metrics = cross_validate_model(model, df[FEATURE_COLUMNS], df["price"], folds=5, random_state=42)

    assert metrics["cv_folds"] == 5
    assert metrics["cv_mae_mean"] > 0
    assert metrics["cv_mae_std"] >= 0
    assert -1 <= metrics["cv_r2_mean"] <= 1


def test_reference_stats_describes_features(dataset_file):
    df = load_data(dataset_file)
    stats = reference_stats(df)

    assert stats["n_samples"] == len(df)
    numeric = stats["features"]["total_meters"]
    assert numeric["type"] == "numeric"
    assert len(numeric["edges"]) == len(numeric["proportions"]) + 1
    assert sum(numeric["proportions"]) == pytest.approx(1.0)
    assert stats["features"]["rooms_3"]["type"] == "binary"
    assert 0 <= stats["features"]["rooms_3"]["share"] <= 1
