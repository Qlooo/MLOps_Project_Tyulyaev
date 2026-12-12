"""RAG-чат по описаниям объявлений: Haystack + локальная модель Ollama.

Документы и их эмбеддинги готовит ``extract_descriptions.py``: тексты лежат
в таблице ``listing_descriptions``, векторы — в векторной базе sqlite-vec
(:mod:`service.vector_store`) той же SQLite-базы ``features/listings.db``.

На каждый вопрос Haystack-пайплайн поиска считает эмбеддинг запроса
(``OllamaTextEmbedder``, модель ``nomic-embed-text``), а компонент
:class:`SqliteVecRetriever` находит top-K ближайших объявлений KNN-запросом.
Ответ по найденным фрагментам формулирует ``OllamaChatGenerator``
(``qwen3:8b`` по умолчанию, модель задаёт ``OLLAMA_LLM_MODEL``).

Индекс в памяти не строится: сервис открывает уже наполненную базу, поэтому
первый вопрос не ждёт векторизации всех объявлений. Всё общение с Ollama
инкапсулировано здесь, Flask-слой вызывает :func:`ask`.
"""
# Без `from __future__ import annotations`: Haystack читает аннотации метода
# run() компонента, чтобы построить входы и выходы пайплайна.
import logging
import threading
import time
from typing import Any

from haystack import Document, Pipeline, component

from service import vector_store
from service.config import get

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = "features/listings.db"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_LLM_MODEL = "qwen3:8b"
DEFAULT_TOP_K = 5
MAX_TOP_K = 20
#: Сколько секунд ждать ответа Ollama. На компьютере без видеокарты модель
#: отвечает заметно дольше, поэтому значение больше стандартных 120 с Haystack.
DEFAULT_TIMEOUT = 300
#: Сколько Ollama держит модель в памяти после запроса: без этого первый вопрос
#: после паузы снова ждёт загрузку модели с диска.
DEFAULT_KEEP_ALIVE = "30m"

SYSTEM_PROMPT = (
    "Ты — ассистент по подбору квартир. Отвечай по-русски, кратко и по делу, "
    "опираясь ТОЛЬКО на фрагменты объявлений из контекста. "
    "Если подходящих квартир в контексте нет — честно скажи об этом, не выдумывай. "
    "Указывай адрес, площадь, число комнат, этаж и цену найденных вариантов."
)

USER_PROMPT = """Контекст (объявления domclick):
{context}

Запрос пользователя: {question}
Ответ:"""


class ChatError(RuntimeError):
    """Ошибка RAG-чата, текст которой можно показать пользователю."""


# ---------------------------------------------------------------------------
# Настройки и документы
# ---------------------------------------------------------------------------

def settings() -> dict[str, Any]:
    """Настройки чата из .env.example/.env с безопасными умолчаниями."""
    try:
        top_k = int(get("RAG_TOP_K", str(DEFAULT_TOP_K)))
    except (TypeError, ValueError):
        top_k = DEFAULT_TOP_K
    try:
        timeout = float(get("OLLAMA_TIMEOUT", str(DEFAULT_TIMEOUT)))
    except (TypeError, ValueError):
        timeout = DEFAULT_TIMEOUT
    return {
        "db_path": get("LISTINGS_DB_PATH", DEFAULT_DB_PATH),
        "ollama_url": get("OLLAMA_URL", DEFAULT_OLLAMA_URL),
        "embed_model": get("OLLAMA_EMBED_MODEL", DEFAULT_EMBED_MODEL),
        "llm_model": get("OLLAMA_LLM_MODEL", DEFAULT_LLM_MODEL),
        "top_k": max(1, min(top_k, MAX_TOP_K)),
        "timeout": timeout if timeout > 0 else DEFAULT_TIMEOUT,
        "keep_alive": get("OLLAMA_KEEP_ALIVE", DEFAULT_KEEP_ALIVE),
    }


META_FIELDS = (
    "id", "url", "description", "rooms", "area", "floor",
    "total_floors", "price", "address", "metro", "source_file",
)


def row_to_document(row: dict) -> Document:
    """Строка результата KNN-поиска → документ Haystack с оценкой близости."""
    distance = row.get("distance")
    return Document(
        content=vector_store.document_text(row),
        meta={field: row.get(field) for field in META_FIELDS},
        # Косинусное расстояние 0 — полное совпадение, поэтому близость = 1 - расстояние.
        score=1.0 - float(distance) if distance is not None else None,
    )


def serialize_document(document: Document) -> dict[str, Any]:
    """Документ Haystack → JSON-совместимый фрагмент для ответа API."""
    meta = document.meta or {}
    return {
        "id": meta.get("id"),
        "url": meta.get("url"),
        "address": meta.get("address"),
        "metro": meta.get("metro"),
        "rooms": meta.get("rooms"),
        "area": meta.get("area"),
        "floor": meta.get("floor"),
        "total_floors": meta.get("total_floors"),
        "price": meta.get("price"),
        "description": (meta.get("description") or "").strip(),
        "score": round(float(document.score), 4) if document.score is not None else None,
    }


def build_context(documents: list[Document]) -> str:
    """Склеивает найденные объявления в текст для промпта."""
    if not documents:
        return "Подходящих объявлений не найдено."
    return "\n---\n".join(document.content for document in documents)


def index_info(db_path: str) -> dict[str, Any]:
    """Состояние векторной базы; понятная ошибка, если её ещё нет."""
    try:
        connection = vector_store.connect(db_path)
    except vector_store.VectorStoreError as exc:
        raise ChatError(str(exc)) from exc
    try:
        return vector_store.stats(connection)
    finally:
        connection.close()


# ---------------------------------------------------------------------------
# Компонент Haystack: поиск по sqlite-vec
# ---------------------------------------------------------------------------

@component
class SqliteVecRetriever:
    """Ретривер Haystack поверх векторной базы sqlite-vec.

    Принимает эмбеддинг запроса и возвращает ``top_k`` ближайших объявлений.
    Соединение открывается на каждый запрос: SQLite это дёшево, а сервис
    всегда видит индекс, обновлённый ``extract_descriptions.py``.
    """

    def __init__(self, db_path: str, top_k: int = DEFAULT_TOP_K):
        self.db_path = str(db_path)
        self.top_k = top_k

    @component.output_types(documents=list[Document])
    def run(self, query_embedding: list[float], top_k: int | None = None) -> dict[str, list[Document]]:
        connection = vector_store.connect(self.db_path)
        try:
            rows = vector_store.search(connection, query_embedding, top_k or self.top_k)
        finally:
            connection.close()
        return {"documents": [row_to_document(row) for row in rows]}


def _find_cause(exc: BaseException, kind: type[BaseException]) -> BaseException | None:
    """Ищет исключение нужного типа в цепочке: Pipeline оборачивает ошибки компонентов."""
    current: BaseException | None = exc
    while current is not None:
        if isinstance(current, kind):
            return current
        current = current.__cause__ or current.__context__
    return None


# ---------------------------------------------------------------------------
# Движок
# ---------------------------------------------------------------------------

class RagEngine:
    """Пайплайн поиска (эмбеддинг запроса → sqlite-vec) и генератор ответов."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._search_pipeline: Pipeline | None = None
        self._generator = None
        self._top_k = DEFAULT_TOP_K
        self._documents_count = 0

    # -- построение ---------------------------------------------------------

    def _build(self) -> None:
        from haystack_integrations.components.embedders.ollama import OllamaTextEmbedder
        from haystack_integrations.components.generators.ollama import OllamaChatGenerator

        cfg = settings()
        info = index_info(cfg["db_path"])
        if info["documents"] == 0:
            raise ChatError(
                f"В векторной базе '{cfg['db_path']}' нет эмбеддингов описаний. "
                "Запустите Ollama и выполните: python extract_descriptions.py"
            )
        if info["model"] and info["model"] != cfg["embed_model"]:
            raise ChatError(
                f"Индекс построен моделью эмбеддингов '{info['model']}', а в настройках "
                f"указана '{cfg['embed_model']}'. Пересоберите индекс: python extract_descriptions.py"
            )

        pipeline = Pipeline()
        pipeline.add_component(
            "embedder",
            OllamaTextEmbedder(
                model=cfg["embed_model"],
                url=cfg["ollama_url"],
                timeout=cfg["timeout"],
                keep_alive=cfg["keep_alive"],
            ),
        )
        pipeline.add_component("retriever", SqliteVecRetriever(cfg["db_path"], cfg["top_k"]))
        pipeline.connect("embedder.embedding", "retriever.query_embedding")

        self._search_pipeline = pipeline
        self._generator = OllamaChatGenerator(
            model=cfg["llm_model"],
            url=cfg["ollama_url"],
            generation_kwargs={"temperature": 0.2},
            timeout=cfg["timeout"],
            keep_alive=cfg["keep_alive"],
        )
        self._top_k = cfg["top_k"]
        self._documents_count = info["documents"]
        logger.info(
            "RAG: векторная база %s, объявлений %d, эмбеддинги %s (размерность %s), top_k=%d",
            cfg["db_path"], info["documents"], info["model"], info["dim"], self._top_k,
        )

    def _ensure_ready(self) -> None:
        with self._lock:
            if self._search_pipeline is not None:
                return
            try:
                self._build()
            except ChatError:
                raise
            except Exception as exc:  # отсутствующие пакеты, повреждённая база
                raise ChatError(f"Не удалось подготовить RAG-чат: {exc}") from exc

    # -- поиск и ответ ------------------------------------------------------

    def search(self, question: str, top_k: int | None = None) -> list[Document]:
        """Векторный поиск объявлений без генерации ответа (используется и в оценке)."""
        question = (question or "").strip()
        if not question:
            raise ChatError("Пустой запрос.")
        self._ensure_ready()
        try:
            result = self._search_pipeline.run(
                {"embedder": {"text": question}, "retriever": {"top_k": top_k or self._top_k}}
            )
        except Exception as exc:
            store_error = _find_cause(exc, vector_store.VectorStoreError)
            if store_error is not None:
                raise ChatError(str(store_error)) from exc
            raise ChatError(
                f"Ошибка обращения к Ollama: {exc}. Проверьте, что сервер доступен и модель "
                f"'{settings()['embed_model']}' загружена."
            ) from exc
        return list(result["retriever"]["documents"])

    def ask(self, question: str) -> dict[str, Any]:
        """Полный RAG-цикл: поиск фрагментов, генерация ответа, метрики времени."""
        question = (question or "").strip()
        if not question:
            raise ChatError("Пустой запрос.")
        if len(question) > 1000:
            raise ChatError("Слишком длинный вопрос: сократите его до 1000 символов.")

        started = time.perf_counter()
        documents = self.search(question)
        context = build_context(documents)

        try:
            from haystack.dataclasses import ChatMessage

            messages = [
                ChatMessage.from_system(SYSTEM_PROMPT),
                ChatMessage.from_user(USER_PROMPT.format(context=context, question=question)),
            ]
            result = self._generator.run(messages=messages)
        except Exception as exc:
            raise ChatError(
                f"Ошибка генерации ответа в Ollama: {exc}. Проверьте, что модель "
                f"'{settings()['llm_model']}' загружена."
            ) from exc

        replies = result.get("replies", [])
        answer = replies[0].text if replies else ""
        return {
            "answer": answer,
            "documents": [serialize_document(document) for document in documents],
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "model": settings()["llm_model"],
        }

    def refresh(self) -> int:
        """Перечитывает состояние векторной базы (после extract_descriptions.py)."""
        with self._lock:
            self._search_pipeline = None
            self._generator = None
        self._ensure_ready()
        return self._documents_count

    @property
    def documents_count(self) -> int:
        return self._documents_count


_engine = RagEngine()


def ask(question: str) -> dict[str, Any]:
    """Задаёт вопрос RAG-ассистенту и возвращает ответ со ссылками на объявления."""
    return _engine.ask(question)


def search(question: str, top_k: int | None = None) -> list[Document]:
    """Возвращает объявления, релевантные вопросу (без генерации ответа LLM)."""
    return _engine.search(question, top_k=top_k)


def refresh_index() -> int:
    """Перечитывает векторную базу, возвращает число объявлений в индексе."""
    return _engine.refresh()
