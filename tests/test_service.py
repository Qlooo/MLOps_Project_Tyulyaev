"""Тесты Flask-сервиса: авторизация, валидация и инференс baseline-модели."""
from __future__ import annotations

import pytest

from service import app as app_module
from service import predict as predict_module


@pytest.fixture()
def client():
    app_module.app.config.update(TESTING=True, model_name="baseline_const", predictor=None)
    with app_module.app.test_client() as test_client:
        yield test_client


@pytest.fixture()
def auth_headers():
    return {"Authorization": f"Bearer {app_module.AUTH_TOKEN}"}


def valid_payload(**overrides):
    payload = {"area": 56, "rooms": 2, "floor": 5, "total_floors": 9}
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Страницы и здоровье сервиса
# ---------------------------------------------------------------------------

def test_index_page_renders_form(client):
    response = client.get("/")

    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert "Прогноз стоимости квартиры" in page
    assert "/api/numbers" in page


def test_health_reports_model(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok", "model": "baseline_const"}


# ---------------------------------------------------------------------------
# Авторизация
# ---------------------------------------------------------------------------

def test_prediction_requires_token(client):
    response = client.post("/api/numbers", json=valid_payload())

    assert response.status_code == 401


def test_prediction_rejects_wrong_token(client):
    response = client.post(
        "/api/numbers", json=valid_payload(), headers={"Authorization": "Bearer wrong"}
    )

    assert response.status_code == 401


# ---------------------------------------------------------------------------
# Инференс
# ---------------------------------------------------------------------------

def test_baseline_prediction(client, auth_headers):
    response = client.post("/api/numbers", json=valid_payload(), headers=auth_headers)

    assert response.status_code == 200
    assert response.get_json() == {
        "status": "success",
        "data": predict_module.BASELINE_PRICE,
    }


# ---------------------------------------------------------------------------
# Валидация
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"area": 0}, "Площадь"),
        ({"area": 5000}, "Площадь"),
        ({"area": "пять"}, "числами"),
        ({"rooms": 42}, "комнат"),
        ({"floor": 0}, "Этаж"),
        ({"floor": 10, "total_floors": 9}, "Этаж"),
        ({"total_floors": 0}, "Этажей"),
    ],
)
def test_validation_errors(client, auth_headers, overrides, message):
    response = client.post("/api/numbers", json=valid_payload(**overrides), headers=auth_headers)

    assert response.status_code == 400
    body = response.get_json()
    assert body["status"] == "error"
    assert message in body["data"]


def test_missing_field_is_reported(client, auth_headers):
    payload = valid_payload()
    del payload["rooms"]

    response = client.post("/api/numbers", json=payload, headers=auth_headers)

    assert response.status_code == 400
    assert "rooms" in response.get_json()["data"]


def test_non_json_body_is_rejected(client, auth_headers):
    response = client.post(
        "/api/numbers", data="area=56", headers={**auth_headers, "Content-Type": "text/plain"}
    )

    assert response.status_code == 400


# ---------------------------------------------------------------------------
# Признаки
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("rooms", "expected"),
    [(0, (0, 0, 0)), (1, (1, 0, 0)), (2, (0, 1, 0)), (3, (0, 0, 1)), (5, (0, 0, 1))],
)
def test_rooms_indicators_match_preprocessing(rooms, expected):
    features = app_module.parse_listing(valid_payload(rooms=rooms))

    assert (features["rooms_1"], features["rooms_2"], features["rooms_3"]) == expected


def test_floor_flags():
    assert app_module.parse_listing(valid_payload(floor=1))["first_floor"] is True
    assert app_module.parse_listing(valid_payload(floor=5))["first_floor"] is False
    assert app_module.parse_listing(valid_payload(floor=9))["last_floor"] is True


def test_feature_order_is_stable():
    features = app_module.parse_listing(valid_payload())
    row = [features[name] for name in predict_module.FEATURES]

    assert len(row) == len(predict_module.FEATURES) == 7


# ---------------------------------------------------------------------------
# Реестр моделей
# ---------------------------------------------------------------------------

def test_unknown_model_is_reported():
    with pytest.raises(RuntimeError, match="Неизвестная модель"):
        predict_module.get_predictor("no_such_model")


def test_baseline_model_returns_constant():
    predictor = predict_module.get_predictor("baseline_const")

    assert list(predictor([[56, 9, 0, 1, 0, False, False]])) == [float(predict_module.BASELINE_PRICE)]
