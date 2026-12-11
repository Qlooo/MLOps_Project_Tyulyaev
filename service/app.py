"""Flask-сервис прогнозирования стоимости квартиры.

Маршруты:
  * ``GET /``              — форма ввода параметров квартиры;
  * ``POST /api/numbers``  — инференс модели (требует Bearer-токен);
  * ``GET /health``        — проверка живости сервиса.
"""
from __future__ import annotations

import argparse
from logging.config import dictConfig

from flask import Flask, render_template, request
from flask_cors import CORS
from flask_httpauth import HTTPTokenAuth

try:  # импорт как пакета: `python -m service.app`, pytest, WSGI
    from . import predict as prediction_models
    from .config import PROJECT_ROOT, get
except ImportError:  # запуск как скрипта: `python service/app.py`
    import predict as prediction_models
    from config import PROJECT_ROOT, get

dictConfig(
    {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "default": {"format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s"}
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": str(PROJECT_ROOT / "service" / "flask.log"),
                "encoding": "utf-8",
                "formatter": "default",
            },
        },
        "root": {"level": "INFO", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": get("ORIGIN", "http://localhost:5500")}})

AUTH_TOKEN = get("APP_TOKEN")
if not AUTH_TOKEN:
    raise RuntimeError(
        "APP_TOKEN не задан. Скопируйте .env.example в .env и укажите токен доступа к API."
    )

auth = HTTPTokenAuth(scheme="Bearer")
tokens = {AUTH_TOKEN: "api-user"}


@auth.verify_token
def verify_token(token: str) -> str | None:
    """Проверяет Bearer-токен из заголовка Authorization."""
    return tokens.get(token)


MODEL_NAME = get("MODEL_NAME", "baseline_const")
PORT = int(get("PORT", "5500"))

app.config["model_name"] = MODEL_NAME
app.config["predictor"] = None


# ---------------------------------------------------------------------------
# Валидация входа
# ---------------------------------------------------------------------------

def parse_listing(payload: dict) -> dict:
    """Проверяет входной JSON и превращает его в словарь признаков модели.

    Raises:
        ValueError: если поле отсутствует или значение выходит за разумные границы.
    """
    if not isinstance(payload, dict):
        raise ValueError("Ожидается JSON-объект с полями area, rooms, floor, total_floors")

    try:
        area = float(payload["area"])
        rooms = int(payload["rooms"])
        floor = int(payload["floor"])
        total_floors = int(payload["total_floors"])
    except KeyError as exc:
        raise ValueError(f"Не хватает обязательного поля: {exc.args[0]}") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError("Поля area, rooms, floor, total_floors должны быть числами") from exc

    if not 1 <= area <= 1000:
        raise ValueError("Площадь должна быть в диапазоне от 1 до 1000 м²")
    if not 0 <= rooms <= 10:
        raise ValueError("Количество комнат должно быть в диапазоне от 0 (студия) до 10")
    if not 1 <= total_floors <= 200:
        raise ValueError("Этажей в доме должно быть от 1 до 200")
    if not 1 <= floor <= total_floors:
        raise ValueError("Этаж квартиры не может быть больше этажности дома или меньше 1")

    return {
        "total_meters": area,
        "floors_count": total_floors,
        # Признаки согласованы с preprocess.py: rooms_3 — «три и больше комнат».
        "rooms_1": int(rooms == 1),
        "rooms_2": int(rooms == 2),
        "rooms_3": int(rooms >= 3),
        "first_floor": floor == 1,
        "last_floor": floor == total_floors,
    }


def get_active_predictor():
    """Лениво загружает модель, выбранную при старте сервиса."""
    if app.config["predictor"] is None:
        app.config["predictor"] = prediction_models.get_predictor(app.config["model_name"])
    return app.config["predictor"]


# ---------------------------------------------------------------------------
# Маршруты
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    """Liveness-проверка: сервис поднят и знает, какую модель использует."""
    return {"status": "ok", "model": app.config["model_name"]}


@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    data = request.get_json(silent=True)
    if data is None:
        return {"status": "error", "data": "Тело запроса должно быть JSON-объектом"}, 400

    app.logger.info("Request data: %s", data)
    try:
        features = parse_listing(data)
    except ValueError as exc:
        app.logger.warning("Validation error: %s", exc)
        return {"status": "error", "data": str(exc)}, 400

    row = [features[name] for name in prediction_models.FEATURES]
    try:
        price = int(get_active_predictor()([row])[0])
    except NotImplementedError as exc:
        app.logger.error("Model is not trained: %s", exc)
        return {"status": "error", "data": str(exc)}, 501
    except RuntimeError as exc:
        app.logger.error("Model is unavailable: %s", exc)
        return {"status": "error", "data": str(exc)}, 503

    app.logger.info("Prediction: %s | Features: %s", price, features)
    return {"status": "success", "data": price}


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Сервис прогнозирования цен на жилье")
    parser.add_argument(
        "-m",
        "--model",
        default=MODEL_NAME,
        help="Имя модели из service/predict.py или путь к сохранённой .pkl модели",
    )
    parser.add_argument("--port", type=int, default=PORT, help="Порт HTTP-сервера")
    parser.add_argument("--debug", action="store_true", help="Режим отладки Flask")
    args = parser.parse_args()

    app.config["model_name"] = args.model
    try:
        app.config["predictor"] = prediction_models.get_predictor(args.model)
        app.logger.info("Use model: %s", args.model)
    except RuntimeError as exc:
        # Сервис стартует, но /api/numbers будет отвечать 503 с понятной причиной.
        app.logger.error("Модель '%s' недоступна: %s", args.model, exc)

    app.run(host="127.0.0.1", port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
