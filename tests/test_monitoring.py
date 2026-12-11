"""Тесты мониторинга: перцентили, PSI, журнал прогнозов и экспозиция метрик."""
from __future__ import annotations

import pytest

from service import app as app_module
from service import monitoring

# ---------------------------------------------------------------------------
# Перцентили и счётчики
# ---------------------------------------------------------------------------

def test_percentile_of_empty_list_is_zero():
    assert monitoring.percentile([], 0.95) == 0.0


def test_percentile_interpolates():
    values = [10.0, 20.0, 30.0, 40.0, 50.0]

    assert monitoring.percentile(values, 0.5) == pytest.approx(30.0)
    assert monitoring.percentile(values, 0.95) == pytest.approx(48.0)


def test_registry_snapshot_counts_errors_and_latency():
    registry = monitoring.MetricsRegistry(window=100)
    registry.observe(10, 200)
    registry.observe(20, 500)
    registry.observe(30, 404)

    snapshot = registry.snapshot()

    assert snapshot["requests_total"] == 3
    assert snapshot["errors_total"] == 1
    assert snapshot["error_rate"] == pytest.approx(1 / 3)
    assert snapshot["latency_ms"]["p50"] == pytest.approx(20.0)
    assert snapshot["latency_ms"]["max"] == 30.0
    assert snapshot["samples_in_window"] == 3


def test_registry_window_keeps_last_samples():
    registry = monitoring.MetricsRegistry(window=2)
    for value in (10, 20, 30):
        registry.observe(value, 200)

    snapshot = registry.snapshot()

    assert snapshot["requests_total"] == 3
    assert snapshot["samples_in_window"] == 2
    assert snapshot["latency_ms"]["p50"] == pytest.approx(25.0)


# ---------------------------------------------------------------------------
# PSI и дрейф
# ---------------------------------------------------------------------------

def test_psi_of_identical_distributions_is_zero():
    shares = [0.2, 0.3, 0.5]

    assert monitoring.psi(shares, shares) == pytest.approx(0.0, abs=1e-9)


def test_psi_grows_with_shift():
    base = [0.5, 0.3, 0.2]
    slight = [0.45, 0.32, 0.23]
    strong = [0.9, 0.05, 0.05]

    assert monitoring.psi(base, slight) < monitoring.psi(base, strong)
    assert monitoring.psi(base, strong) > monitoring.PSI_CRITICAL


def test_drift_status_thresholds():
    assert monitoring.drift_status(0.05) == "stable"
    assert monitoring.drift_status(0.15) == "warning"
    assert monitoring.drift_status(0.4) == "critical"


def make_reference() -> dict:
    return {
        "n_samples": 100,
        "features": {
            "total_meters": {
                "type": "numeric",
                "edges": [float("-inf"), 40.0, 60.0, float("inf")],
                "proportions": [0.33, 0.34, 0.33],
                "mean": 55.0,
                "p50": 55.0,
            },
            "rooms_3": {"type": "binary", "share": 0.4},
        },
    }


def test_drift_detector_without_reference_is_inactive():
    detector = monitoring.DriftDetector(reference=None)

    result = detector.compute()

    assert result["available"] is False
    assert "обучите модель" in result["reason"]


def test_drift_detector_needs_samples():
    detector = monitoring.DriftDetector(reference=make_reference())

    result = detector.compute()

    assert result["available"] is True
    assert result["samples"] == 0
    assert result["status"] == "stable"


def test_drift_detector_detects_shift():
    detector = monitoring.DriftDetector(reference=make_reference())
    for _ in range(50):
        detector.add({"total_meters": 120.0, "rooms_3": 1})

    result = detector.compute()

    assert result["samples"] == 50
    assert result["status"] == "critical"
    assert result["features"]["total_meters"]["psi"] > monitoring.PSI_CRITICAL


def test_drift_detector_from_missing_file(tmp_path):
    detector = monitoring.DriftDetector.from_file(tmp_path / "absent.json")

    assert detector.active is False


# ---------------------------------------------------------------------------
# Журнал прогнозов
# ---------------------------------------------------------------------------

def test_prediction_log_roundtrip(tmp_path):
    db_path = tmp_path / "logs.db"
    monitoring.init_prediction_log(db_path)

    monitoring.log_prediction(
        db_path, area=56.0, rooms=2, floor=5, total_floors=9, price=15_000_000,
        duration_ms=12.5, model="baseline_const",
    )
    monitoring.log_prediction(
        db_path, area=30.0, rooms=1, floor=2, total_floors=5, price=9_000_000,
        duration_ms=8.0, model="lin_reg",
    )

    recent = monitoring.recent_predictions(db_path, limit=10)
    totals = monitoring.prediction_totals(db_path)

    assert [row["price"] for row in recent] == [9_000_000, 15_000_000]
    assert totals == {"count": 2, "avg_price": 12_000_000, "last_24h": 2}


def test_prediction_log_totals_for_missing_db(tmp_path):
    assert monitoring.prediction_totals(tmp_path / "none.db") == {
        "count": 0,
        "avg_price": None,
        "last_24h": 0,
    }


# ---------------------------------------------------------------------------
# Prometheus
# ---------------------------------------------------------------------------

def test_prometheus_text_contains_all_metric_families():
    registry = monitoring.MetricsRegistry()
    registry.observe(25.0, 200)
    drift = {
        "available": True,
        "samples": 10,
        "status": "stable",
        "max_psi": 0.02,
        "features": {"total_meters": {"psi": 0.02, "status": "stable"}},
    }

    text = monitoring.prometheus_text(registry.snapshot(), drift)

    assert "# TYPE ml_service_requests_total counter" in text
    assert "ml_service_requests_total 1" in text
    assert 'ml_service_latency_ms{quantile="0.95"} 25.0' in text
    assert 'ml_service_drift_psi{feature="total_meters"} 0.02' in text
    assert "ml_service_drift_samples 10" in text


# ---------------------------------------------------------------------------
# HTTP-интеграция
# ---------------------------------------------------------------------------

@pytest.fixture()
def client(monkeypatch, tmp_path):
    log_path = tmp_path / "prediction_logs.db"
    monitoring.init_prediction_log(log_path)
    monkeypatch.setattr(app_module, "PREDICTION_LOG_PATH", log_path)
    app_module.metrics.reset()
    monkeypatch.setattr(
        app_module, "drift_detector", monitoring.DriftDetector(reference=make_reference())
    )
    app_module.app.config.update(TESTING=True, model_name="baseline_const", predictor=None)
    with app_module.app.test_client() as test_client:
        yield test_client


@pytest.fixture()
def auth_headers():
    return {"Authorization": f"Bearer {app_module.AUTH_TOKEN}"}


def valid_payload():
    return {"area": 56, "rooms": 2, "floor": 5, "total_floors": 9}


def test_dashboard_page_renders(client):
    response = client.get("/dashboard")

    assert response.status_code == 200
    assert "Мониторинг сервиса" in response.get_data(as_text=True)


def test_monitoring_api_returns_sections(client, auth_headers):
    client.post("/api/numbers", json=valid_payload(), headers=auth_headers)

    body = client.get("/api/monitoring").get_json()

    # Запрос за метриками ещё не завершился, поэтому он сам в снимок не попал.
    assert body["service"]["requests_total"] == 1
    assert body["predictions"]["count"] == 1
    assert body["drift"]["available"] is True
    assert body["recent"][0]["price"] == 10_000_000


def test_prediction_is_written_to_log(client, auth_headers):
    response = client.post("/api/numbers", json=valid_payload(), headers=auth_headers)

    assert response.status_code == 200
    body = client.get("/api/monitoring").get_json()
    assert body["predictions"]["count"] == 1


def test_validation_errors_are_not_5xx(client, auth_headers):
    client.post("/api/numbers", json={"area": 0}, headers=auth_headers)

    body = client.get("/api/monitoring").get_json()
    assert body["service"]["errors_total"] == 0
    assert body["predictions"]["count"] == 0


def test_model_failure_increments_error_counter(client, auth_headers, monkeypatch):
    def broken_predictor(_row):
        raise RuntimeError("модель недоступна")

    app_module.app.config["predictor"] = broken_predictor

    response = client.post("/api/numbers", json=valid_payload(), headers=auth_headers)

    assert response.status_code == 503
    assert app_module.metrics.snapshot()["errors_total"] == 1


def test_metrics_endpoint_is_prometheus_text(client):
    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.mimetype == "text/plain"
    assert "ml_service_latency_ms" in response.get_data(as_text=True)
