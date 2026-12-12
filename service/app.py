"""Flask-сервис прогнозирования стоимости квартиры.

Маршруты:
  * ``GET /``                — форма ввода параметров квартиры;
  * ``POST /api/numbers``    — инференс модели (требует Bearer-токен);
  * ``POST /api/chat``       — RAG-чат по описаниям объявлений (Bearer-токен);
  * ``GET /dashboard``       — дашборд мониторинга;
  * ``GET /api/monitoring``  — метрики сервиса и дрейфа в JSON;
  * ``GET /metrics``         — экспозиция метрик для Prometheus;
  * ``GET /health``          — проверка живости сервиса.
"""
from __future__ import annotations

import argparse
import sqlite3
import time
from logging.config import dictConfig

if __package__ in (None, ""):  # запуск как скрипта: `python service/app.py`
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask, Response, g, render_template, request  # noqa: E402
from flask_cors import CORS  # noqa: E402
from flask_httpauth import HTTPTokenAuth  # noqa: E402

try:  # импорт как пакета: `python -m service.app`, pytest, WSGI
    from . import monitoring
    from . import predict as prediction_models
    from .config import PROJECT_ROOT, get
except ImportError:  # запуск как скрипта: `python service/app.py`
    from service import monitoring
    from service import predict as prediction_models
    from service.config import PROJECT_ROOT, get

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
PREDICTION_LOG_PATH = get("PREDICTION_LOG_PATH", "features/prediction_logs.db")
REFERENCE_STATS_PATH = get("REFERENCE_STATS_PATH", "reports/reference_stats.json")

app.config["model_name"] = MODEL_NAME
app.config["predictor"] = None

#: Счётчики запросов и перцентили задержки; живут в памяти процесса.
metrics = monitoring.MetricsRegistry()
#: PSI относительно эталонного распределения, которое сохранил train.py.
drift_detector = monitoring.DriftDetector.from_file(REFERENCE_STATS_PATH)

try:  # таблица журнала прогнозов создаётся один раз при старте
    monitoring.init_prediction_log(PREDICTION_LOG_PATH)
except sqlite3.Error:  # сервис должен подняться даже при проблемах с диском
    app.logger.exception("Не удалось инициализировать журнал прогнозов")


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
# Метрики HTTP-запросов
# ---------------------------------------------------------------------------

@app.before_request
def start_request_timer():
    g.request_started = time.perf_counter()


@app.after_request
def record_request_metrics(response: Response) -> Response:
    """Учитывает длительность и статус каждого ответа (включая 404 и 500)."""
    started = g.get("request_started")
    if started is not None:
        metrics.observe((time.perf_counter() - started) * 1000, response.status_code)
    return response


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

    started = g.get("request_started")
    duration_ms = round((time.perf_counter() - started) * 1000, 1) if started else None
    drift_detector.add(features)
    try:
        monitoring.log_prediction(
            PREDICTION_LOG_PATH,
            area=features["total_meters"],
            rooms=int(data["rooms"]),
            floor=int(data["floor"]),
            total_floors=features["floors_count"],
            price=price,
            duration_ms=duration_ms,
            model=app.config["model_name"],
        )
    except sqlite3.Error:
        app.logger.exception("Не удалось записать прогноз в журнал")

    app.logger.info("Prediction: %s | Features: %s", price, features)
    return {"status": "success", "data": price}


@app.route("/api/chat", methods=["POST"])
@auth.login_required
def chat():
    """RAG-чат: ищет подходящие объявления и отвечает по их описаниям.

    Haystack импортируется лениво: сервис прогноза цен работает и без Ollama,
    а внятная ошибка про недоступный чат возвращается только при обращении.
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return {"status": "error", "data": "Тело запроса должно быть JSON-объектом"}, 400

    question = str(data.get("question", "")).strip()
    if not question:
        return {"status": "error", "data": "Поле question обязательно"}, 400

    try:
        try:  # импорт как пакета: `python -m service.app`
            from . import llm_chat
        except ImportError:  # запуск как скрипта: `python service/app.py`
            from service import llm_chat
    except ImportError as exc:
        app.logger.error("RAG-чат недоступен, нет зависимостей: %s", exc)
        return {
            "status": "error",
            "data": "RAG-чат недоступен: установите зависимости из requirements.txt "
                    "(haystack-ai, ollama-haystack)",
        }, 503

    app.logger.info("Chat question: %s", question)
    try:
        result = llm_chat.ask(question)
    except llm_chat.ChatError as exc:
        app.logger.warning("Chat error: %s", exc)
        return {"status": "error", "data": str(exc)}, 503

    app.logger.info("Chat answer: %d символов, фрагментов: %d",
                    len(result["answer"]), len(result["documents"]))
    return {"status": "success", "data": result}


@app.route("/dashboard")
def dashboard():
    """Дашборд мониторинга: метрики сервиса, дрейф и последние прогнозы."""
    return render_template("dashboard.html")


@app.route("/api/monitoring")
def monitoring_data():
    """Снимок всех метрик — источник данных для дашборда."""
    return {
        "service": metrics.snapshot(),
        "drift": drift_detector.compute(),
        "predictions": monitoring.prediction_totals(PREDICTION_LOG_PATH),
        "recent": monitoring.recent_predictions(PREDICTION_LOG_PATH, limit=20),
        "model": app.config["model_name"],
    }


@app.route("/metrics")
def prometheus_metrics():
    """Метрики в текстовом формате Prometheus для скрейпинга."""
    body = monitoring.prometheus_text(metrics.snapshot(), drift_detector.compute())
    return Response(body, mimetype="text/plain; version=0.0.4; charset=utf-8")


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
