"""RAG-чат по описаниям объявлений: Haystack + локальная модель Ollama.

Документы берутся из SQLite-базы ``features/listings.db`` (её наполняет
``extract_descriptions.py``): каждое объявление — текстовый документ
с метаданными. Эмбеддинги считает Ollama (``nomic-embed-text``), ответ
генерирует чат-модель (``qwen3:8b`` по умолчанию). Всё общение с Ollama
инкапсулировано здесь, Flask-слой вызывает :func:`ask` и :func:`search`.

Индекс строится лениво при первом запросе и переиспользуется до
:func:`refresh_index`.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from haystack import Document, Pipeline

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


def _document_content(row: sqlite3.Row) -> str:
    return (
        f"Адрес: {row['address'] or 'не указан'}. "
        f"Метро: {row['metro'] or 'не указано'}. "
        f"Комнат: {row['rooms'] if row['rooms'] is not None else '?'}. "
        f"Площадь: {row['area'] if row['area'] is not None else '?'} м². "
        f"Этаж: {row['floor'] or '?'}/{row['total_floors'] or '?'}. "
        f"Цена: {row['price'] or '?'} руб.\n"
        f"{row['description']}"
    )


def load_documents(db_path: str | Path | None = None) -> list[Document]:
    """Читает описания объявлений из SQLite и превращает их в документы Haystack."""
    path = Path(db_path or settings()["db_path"])
    if not path.exists():
        raise ChatError(
            f"База с описаниями '{path}' не найдена. Сначала выполните: python extract_descriptions.py"
        )

    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT id, url, description, rooms, area, floor, total_floors,
                   price, address, metro, source_file
            FROM listing_descriptions
            """
        ).fetchall()

    documents = [
        Document(
            content=_document_content(row),
            meta={
                "id": row["id"],
                "url": row["url"],
                "description": row["description"],
                "rooms": row["rooms"],
                "area": row["area"],
                "floor": row["floor"],
                "total_floors": row["total_floors"],
                "price": row["price"],
                "address": row["address"],
                "metro": row["metro"],
                "source_file": row["source_file"],
            },
        )
        for row in rows
    ]
    if not documents:
        raise ChatError("В базе нет описаний. Запустите python extract_descriptions.py")
    return documents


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


# ---------------------------------------------------------------------------
# Движок
# ---------------------------------------------------------------------------

class RagEngine:
    """Ленивая инициализация эмбеддингов, индекса и генератора ответов."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._documents: list[Document] = []
        self._store = None
        self._text_embedder = None
        self._retriever = None
        self._generator = None
        self._top_k = DEFAULT_TOP_K

    # -- построение ---------------------------------------------------------

    def _build(self) -> None:
        from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
        from haystack.components.writers import DocumentWriter
        from haystack.document_stores.in_memory import InMemoryDocumentStore
        from haystack.document_stores.types import DuplicatePolicy
        from haystack_integrations.components.embedders.ollama import (
            OllamaDocumentEmbedder,
            OllamaTextEmbedder,
        )
        from haystack_integrations.components.generators.ollama import OllamaChatGenerator

        cfg = settings()
        self._top_k = cfg["top_k"]
        documents = load_documents(cfg["db_path"])

        store = InMemoryDocumentStore(embedding_similarity_function="cosine")
        document_embedder = OllamaDocumentEmbedder(
            model=cfg["embed_model"],
            url=cfg["ollama_url"],
            timeout=cfg["timeout"],
            keep_alive=cfg["keep_alive"],
            progress_bar=False,
        )
        writer = DocumentWriter(document_store=store, policy=DuplicatePolicy.OVERWRITE)
        index = Pipeline()
        index.add_component("embedder", document_embedder)
        index.add_component("writer", writer)
        index.connect("embedder.documents", "writer.documents")
        index.run({"embedder": {"documents": documents}})

        self._store = store
        self._documents = documents
        self._text_embedder = OllamaTextEmbedder(
            model=cfg["embed_model"],
            url=cfg["ollama_url"],
            timeout=cfg["timeout"],
            keep_alive=cfg["keep_alive"],
        )
        self._text_embedder.warm_up()
        self._retriever = InMemoryEmbeddingRetriever(document_store=store, top_k=self._top_k)
        self._generator = OllamaChatGenerator(
            model=cfg["llm_model"],
            url=cfg["ollama_url"],
            generation_kwargs={"temperature": 0.2},
            timeout=cfg["timeout"],
            keep_alive=cfg["keep_alive"],
        )
        logger.info("RAG-индекс построен: %d описаний, top_k=%d", len(documents), self._top_k)

    def _ensure_ready(self) -> None:
        with self._lock:
            if self._retriever is not None:
                return
            try:
                self._build()
            except ChatError:
                raise
            except Exception as exc:  # сеть, Ollama, отсутствующие модели
                raise ChatError(
                    f"Не удалось построить индекс описаний: {exc}. "
                    "Проверьте, что Ollama запущена (`ollama serve`) и загружены модели "
                    f"'{settings()['embed_model']}' и '{settings()['llm_model']}'."
                ) from exc

    # -- поиск и ответ ------------------------------------------------------

    def search(self, question: str, top_k: int | None = None) -> list[Document]:
        """Векторный поиск объявлений без генерации ответа (используется и в оценке)."""
        question = (question or "").strip()
        if not question:
            raise ChatError("Пустой запрос.")
        self._ensure_ready()
        try:
            embedding = self._text_embedder.run(text=question)["embedding"]
            result = self._retriever.run(
                query_embedding=embedding, top_k=top_k or self._top_k
            )
        except Exception as exc:
            raise ChatError(
                f"Ошибка обращения к Ollama: {exc}. Проверьте, что сервер доступен и модели загружены."
            ) from exc
        return list(result["documents"])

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
        """Перечитывает SQLite и пересобирает индекс (после новых выгрузок)."""
        with self._lock:
            self._retriever = None
            self._store = None
        self._ensure_ready()
        return len(self._documents)

    @property
    def documents_count(self) -> int:
        return len(self._documents)


_engine = RagEngine()


def ask(question: str) -> dict[str, Any]:
    """Задаёт вопрос RAG-ассистенту и возвращает ответ со ссылками на объявления."""
    return _engine.ask(question)


def search(question: str, top_k: int | None = None) -> list[Document]:
    """Возвращает объявления, релевантные вопросу (без генерации ответа LLM)."""
    return _engine.search(question, top_k=top_k)


def refresh_index() -> int:
    """Пересобирает индекс из актуальной базы, возвращает число документов."""
    return _engine.refresh()
