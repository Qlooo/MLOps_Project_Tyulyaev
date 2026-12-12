"""Векторная база описаний объявлений: SQLite + расширение sqlite-vec.

Эмбеддинги считаются заранее — при запуске ``extract_descriptions.py`` — и
лежат в той же базе ``features/listings.db``, что и тексты объявлений:

* ``listing_descriptions`` — тексты и метаданные объявлений;
* ``listing_embeddings`` — виртуальная таблица ``vec0`` с векторами
  (косинусное расстояние);
* ``listing_embedding_state`` — хеш текста, по которому посчитан вектор:
  повторный запуск векторизует только новые и изменённые объявления;
* ``vector_index_meta`` — модель эмбеддингов и размерность индекса.

Сервис на каждый вопрос считает эмбеддинг запроса и находит top-K ближайших
объявлений одним KNN-запросом — индекс в памяти не строится.
"""
from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import sqlite_vec

EMBEDDINGS_TABLE = "listing_embeddings"
STATE_TABLE = "listing_embedding_state"
META_TABLE = "vector_index_meta"

#: Функция-эмбеддер: список текстов -> список векторов той же длины.
Embedder = Callable[[list[str]], list[list[float]]]


class VectorStoreError(RuntimeError):
    """Ошибка векторной базы, текст которой можно показать пользователю."""


# ---------------------------------------------------------------------------
# Текст документа
# ---------------------------------------------------------------------------

def document_text(row: Mapping[str, Any]) -> str:
    """Текст объявления: по нему считается эмбеддинг, он же идёт в контекст LLM."""

    def value(key: str, empty: str = "?") -> Any:
        item = row[key]
        return empty if item is None or item == "" else item

    return (
        f"Адрес: {value('address', 'не указан')}. "
        f"Метро: {value('metro', 'не указано')}. "
        f"Комнат: {value('rooms')}. "
        f"Площадь: {value('area')} м². "
        f"Этаж: {value('floor')}/{value('total_floors')}. "
        f"Цена: {value('price')} руб.\n"
        f"{row['description']}"
    )


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Подключение
# ---------------------------------------------------------------------------

def load_extension(connection: sqlite3.Connection) -> None:
    """Подключает sqlite-vec к соединению SQLite."""
    try:
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        connection.enable_load_extension(False)
    except (AttributeError, sqlite3.OperationalError) as exc:
        raise VectorStoreError(
            "Не удалось загрузить расширение sqlite-vec: нужен пакет sqlite-vec "
            "(pip install -r requirements.txt) и Python с поддержкой расширений SQLite."
        ) from exc


def extension_supported() -> bool:
    """Можно ли в этом Python подключить sqlite-vec (используется в тестах)."""
    connection = sqlite3.connect(":memory:")
    try:
        load_extension(connection)
        return True
    except VectorStoreError:
        return False
    finally:
        connection.close()


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Открывает базу объявлений с подключённым sqlite-vec."""
    path = Path(db_path)
    if not path.exists():
        raise VectorStoreError(
            f"База с описаниями '{path}' не найдена. Сначала выполните: python extract_descriptions.py"
        )
    connection = sqlite3.connect(path, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    try:
        load_extension(connection)
    except VectorStoreError:
        connection.close()
        raise
    return connection


# ---------------------------------------------------------------------------
# Индексация
# ---------------------------------------------------------------------------

def index_documents(
    connection: sqlite3.Connection,
    documents: Sequence[tuple[str, str]],
    embed: Embedder,
    model: str,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Досчитывает эмбеддинги новых и изменённых документов, удаляет устаревшие.

    ``documents`` — пары (id объявления, текст). Неизменённые документы
    повторно не векторизуются; при смене модели эмбеддингов индекс
    пересоздаётся целиком. Возвращает статистику обновления.
    """
    if not documents:
        raise VectorStoreError("Нет документов для индексации: база описаний пуста.")

    _ensure_service_tables(connection)
    meta = read_meta(connection)
    same_model = meta.get("embed_model") == model and _table_exists(connection, EMBEDDINGS_TABLE)
    states = _read_states(connection) if same_model else {}

    hashes = {doc_id: content_hash(text) for doc_id, text in documents}
    pending = [(doc_id, text) for doc_id, text in documents if states.get(doc_id) != hashes[doc_id]]
    stale = [doc_id for doc_id in states if doc_id not in hashes]

    vectors: list[list[float]] = []
    for start in range(0, len(pending), batch_size):
        batch = [text for _, text in pending[start:start + batch_size]]
        vectors.extend([float(x) for x in vector] for vector in embed(batch))
    if len(vectors) != len(pending):
        raise VectorStoreError(f"Эмбеддер вернул {len(vectors)} векторов вместо {len(pending)}.")

    dim = int(meta["embed_dim"]) if same_model and meta.get("embed_dim") else None
    if vectors:
        dims = {len(vector) for vector in vectors}
        if len(dims) != 1 or 0 in dims:
            raise VectorStoreError(f"Эмбеддинги разной или нулевой размерности: {sorted(dims)}.")
        new_dim = dims.pop()
        if dim is not None and new_dim != dim:
            raise VectorStoreError(
                f"Размерность эмбеддингов ({new_dim}) не совпадает с индексом ({dim})."
            )
        dim = new_dim
    if not same_model:
        _reset_index(connection, model, dim)

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with connection:
        _delete_ids(connection, stale + [doc_id for doc_id, _ in pending])
        connection.executemany(
            f"INSERT INTO {EMBEDDINGS_TABLE} (listing_id, embedding) VALUES (?, ?)",
            [
                (doc_id, sqlite_vec.serialize_float32(vector))
                for (doc_id, _), vector in zip(pending, vectors, strict=True)
            ],
        )
        connection.executemany(
            f"INSERT INTO {STATE_TABLE} (listing_id, content_hash, updated_at) VALUES (?, ?, ?)",
            [(doc_id, hashes[doc_id], now) for doc_id, _ in pending],
        )

    return {
        "indexed": len(pending),
        "skipped": len(documents) - len(pending),
        "removed": len(stale),
        "total": stats(connection)["documents"],
        "model": model,
        "dim": dim,
    }


# ---------------------------------------------------------------------------
# Поиск
# ---------------------------------------------------------------------------

def search(connection: sqlite3.Connection, query_vector: Sequence[float], top_k: int) -> list[dict]:
    """Находит ``top_k`` ближайших объявлений KNN-запросом sqlite-vec."""
    meta = read_meta(connection)
    if not _table_exists(connection, EMBEDDINGS_TABLE) or not meta.get("embed_dim"):
        raise VectorStoreError(
            "Векторный индекс не построен. Выполните: python extract_descriptions.py"
        )
    expected = int(meta["embed_dim"])
    if len(query_vector) != expected:
        raise VectorStoreError(
            f"Размерность запроса ({len(query_vector)}) не совпадает с индексом ({expected}): "
            "проверьте OLLAMA_EMBED_MODEL и пересоберите индекс (python extract_descriptions.py)."
        )

    rows = connection.execute(
        f"""
        SELECT d.id, d.url, d.description, d.rooms, d.area, d.floor, d.total_floors,
               d.price, d.address, d.metro, d.source_file, hits.distance
        FROM (
            SELECT listing_id, distance
            FROM {EMBEDDINGS_TABLE}
            WHERE embedding MATCH ? AND k = ?
        ) AS hits
        JOIN listing_descriptions AS d ON d.id = hits.listing_id
        ORDER BY hits.distance
        """,
        (sqlite_vec.serialize_float32([float(x) for x in query_vector]), int(top_k)),
    ).fetchall()
    return [dict(row) for row in rows]


def stats(connection: sqlite3.Connection) -> dict[str, Any]:
    """Состояние индекса: число векторов, модель и размерность."""
    meta = read_meta(connection)
    count = 0
    if _table_exists(connection, STATE_TABLE):
        count = int(connection.execute(f"SELECT COUNT(*) FROM {STATE_TABLE}").fetchone()[0])
    dim = meta.get("embed_dim")
    return {"documents": count, "model": meta.get("embed_model"), "dim": int(dim) if dim else None}


def read_meta(connection: sqlite3.Connection) -> dict[str, str]:
    if not _table_exists(connection, META_TABLE):
        return {}
    return dict(connection.execute(f"SELECT key, value FROM {META_TABLE}").fetchall())


# ---------------------------------------------------------------------------
# Служебное
# ---------------------------------------------------------------------------

def _table_exists(connection: sqlite3.Connection, name: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def _ensure_service_tables(connection: sqlite3.Connection) -> None:
    with connection:
        connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {STATE_TABLE} (
                listing_id TEXT PRIMARY KEY,
                content_hash TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            f"CREATE TABLE IF NOT EXISTS {META_TABLE} (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )


def _read_states(connection: sqlite3.Connection) -> dict[str, str]:
    return dict(connection.execute(f"SELECT listing_id, content_hash FROM {STATE_TABLE}").fetchall())


def _reset_index(connection: sqlite3.Connection, model: str, dim: int | None) -> None:
    if dim is None:
        raise VectorStoreError("Не удалось определить размерность эмбеддингов.")
    with connection:
        connection.execute(f"DROP TABLE IF EXISTS {EMBEDDINGS_TABLE}")
        connection.execute(
            f"CREATE VIRTUAL TABLE {EMBEDDINGS_TABLE} USING vec0("
            f"listing_id TEXT PRIMARY KEY, embedding float[{dim}] distance_metric=cosine)"
        )
        connection.execute(f"DELETE FROM {STATE_TABLE}")
        connection.executemany(
            f"INSERT OR REPLACE INTO {META_TABLE} (key, value) VALUES (?, ?)",
            [("embed_model", model), ("embed_dim", str(dim))],
        )


def _delete_ids(connection: sqlite3.Connection, ids: Sequence[str]) -> None:
    for start in range(0, len(ids), 500):
        chunk = list(ids[start:start + 500])
        marks = ",".join("?" for _ in chunk)
        connection.execute(f"DELETE FROM {EMBEDDINGS_TABLE} WHERE listing_id IN ({marks})", chunk)
        connection.execute(f"DELETE FROM {STATE_TABLE} WHERE listing_id IN ({marks})", chunk)
