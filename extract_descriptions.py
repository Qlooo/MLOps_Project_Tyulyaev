"""Извлечение описаний объявлений domclick и их векторизация для RAG-чата.

Скрипт делает два шага:

1. Читает Excel-выгрузки из ``data/`` и сохраняет каждое объявление (текст
   описания плюс id, ссылка, адрес, метро, комнаты, площадь, этаж, цена)
   в таблицу ``listing_descriptions`` базы ``features/listings.db``.
2. Векторизует каждое объявление моделью эмбеддингов Ollama
   (``nomic-embed-text``, Haystack ``OllamaDocumentEmbedder``) и сохраняет
   векторы в векторную базу sqlite-vec в том же файле
   (:mod:`service.vector_store`). Повторный запуск досчитывает только новые
   и изменённые объявления.

RAG-чат сервиса (``service/llm_chat.py``) при вопросе ищет top-K похожих
объявлений в этой базе.

Запуск::

    python extract_descriptions.py
    python extract_descriptions.py --data-dir data --db features/listings.db
    python extract_descriptions.py --no-embed      # только тексты, без Ollama
"""
from __future__ import annotations

import argparse
import logging
import re
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

from service import vector_store

logger = logging.getLogger("extract_descriptions")

# Заголовки колонок Instant Data Scraper в выгрузках domclick.
ID_HEADER = "sNO6x href"
DESCRIPTION_HEADER = "s7NDB"
ROOMS_HEADER = "s6KKu"
AREA_HEADER = "s6KKu 2"
FLOOR_HEADER = "s6KKu 3"
ADDRESS_HEADER = "sS4xs"
METRO_HEADER = "sgzUn"
PRICE_HEADER = "s5oAg"

DEFAULT_DB_PATH = "features/listings.db"
MIN_DESCRIPTION_LENGTH = 40

SCHEMA = """
CREATE TABLE IF NOT EXISTS listing_descriptions (
    id TEXT PRIMARY KEY,
    url TEXT,
    description TEXT NOT NULL,
    rooms INTEGER,
    area REAL,
    floor INTEGER,
    total_floors INTEGER,
    price INTEGER,
    address TEXT,
    metro TEXT,
    source_file TEXT,
    updated_at TEXT NOT NULL
);
"""

CARD_PATTERN = re.compile(r"/card/[a-z_]+__(\d+)")
#: Тот же шаблон без группы захвата — для поиска колонки через pandas.
CARD_SEARCH = re.compile(r"/card/[a-z_]+__\d+")
ROOMS_PATTERN = re.compile(r"(\d+)\s*-\s*комн", re.IGNORECASE)
STUDIO_PATTERN = re.compile(r"студи", re.IGNORECASE)
AREA_PATTERN = re.compile(r"(\d+(?:[.,]\d+)?)\s*м")
FLOOR_PATTERN = re.compile(r"(\d+)\s*/\s*(\d+)")


# ---------------------------------------------------------------------------
# Разбор ячеек
# ---------------------------------------------------------------------------

def clean_description(text) -> str:
    """Убирает литералы ``\\n`` из ячеек Excel и схлопывает лишние пробелы."""
    text = str(text).replace("\\n", "\n").replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_id(url: str) -> str | None:
    match = CARD_PATTERN.search(str(url))
    return match.group(1) if match else None


def parse_rooms(text: str) -> int | None:
    match = ROOMS_PATTERN.search(str(text))
    if match:
        return int(match.group(1))
    return 0 if STUDIO_PATTERN.search(str(text)) else None


def parse_area(text: str) -> float | None:
    match = AREA_PATTERN.search(str(text))
    return float(match.group(1).replace(",", ".")) if match else None


def parse_floor(text: str) -> tuple[int | None, int | None]:
    match = FLOOR_PATTERN.search(str(text))
    return (int(match.group(1)), int(match.group(2))) if match else (None, None)


def parse_price(text: str) -> int | None:
    digits = re.sub(r"[^\d]", "", str(text))
    return int(digits) if digits else None


# ---------------------------------------------------------------------------
# Колонки листа
# ---------------------------------------------------------------------------

def find_column_by_header(df: pd.DataFrame, header: str) -> int | None:
    """Ищет колонку по имени в первых строках листа (шапка может быть не первой)."""
    for row_idx in range(min(3, len(df))):
        for col_idx in df.columns:
            if str(df.iat[row_idx, col_idx]).strip().lower() == header.lower():
                return col_idx
    return None


def find_id_column(df: pd.DataFrame) -> int | None:
    """Запасной поиск колонки со ссылками, если заголовок не распознан."""
    for col_idx in df.columns:
        values = df.iloc[1:, col_idx].dropna().astype(str)
        if not values.empty and values.str.contains(CARD_SEARCH).any():
            return col_idx
    return None


def find_description_column(df: pd.DataFrame) -> int | None:
    """Колонка с самыми длинными текстами — описание объявления."""
    best_idx, best_len = None, 0.0
    for col_idx in df.columns:
        values = df.iloc[1:, col_idx].dropna().astype(str)
        if values.empty:
            continue
        mean_len = float(values.str.len().mean())
        if mean_len > best_len and mean_len >= 100:
            best_idx, best_len = col_idx, mean_len
    return best_idx


# ---------------------------------------------------------------------------
# Чтение выгрузки
# ---------------------------------------------------------------------------

def extract_listings_from_file(path: Path) -> list[dict]:
    """Возвращает объявления с описаниями из одного Excel-файла."""
    df = pd.read_excel(path, header=None, dtype=str).fillna("")
    if df.empty:
        return []

    id_col = find_column_by_header(df, ID_HEADER) or find_id_column(df)
    desc_col = find_column_by_header(df, DESCRIPTION_HEADER)
    if desc_col is None:
        desc_col = find_description_column(df)
    if id_col is None or desc_col is None:
        logger.warning("  ⚠ в %s не найдены колонки id/описания", path.name)
        return []

    meta_columns = {
        "rooms": find_column_by_header(df, ROOMS_HEADER),
        "area": find_column_by_header(df, AREA_HEADER),
        "floor": find_column_by_header(df, FLOOR_HEADER),
        "address": find_column_by_header(df, ADDRESS_HEADER),
        "metro": find_column_by_header(df, METRO_HEADER),
        "price": find_column_by_header(df, PRICE_HEADER),
    }

    def cell(row, name: str) -> str:
        index = meta_columns[name]
        return str(row.iloc[index]).strip() if index is not None else ""

    listings: list[dict] = []
    for _, row in df.iloc[1:].iterrows():
        url = str(row.iloc[id_col]).strip()
        listing_id = extract_id(url)
        description = clean_description(row.iloc[desc_col])
        if listing_id is None or len(description) < MIN_DESCRIPTION_LENGTH:
            continue

        floor, total_floors = parse_floor(cell(row, "floor"))
        listings.append(
            {
                "id": listing_id,
                "url": url,
                "description": description,
                "rooms": parse_rooms(cell(row, "rooms")),
                "area": parse_area(cell(row, "area")),
                "floor": floor,
                "total_floors": total_floors,
                "price": parse_price(cell(row, "price")),
                "address": cell(row, "address"),
                "metro": cell(row, "metro"),
                "source_file": path.name,
            }
        )
    return listings


def collect_listings(data_dir: Path) -> list[dict]:
    """Читает все выгрузки каталога и схлопывает дубли по id."""
    files = sorted(data_dir.glob("*.xls*"))
    if not files:
        raise FileNotFoundError(f"В каталоге '{data_dir}' нет Excel-файлов")

    unique: dict[str, dict] = {}
    for path in files:
        logger.info("Обработка: %s", path.name)
        listings = extract_listings_from_file(path)
        logger.info("  → найдено описаний: %d", len(listings))
        for item in listings:
            current = unique.get(item["id"])
            # Оставляем самое полное описание — в выгрузках бывают повторные карточки.
            if current is None or len(item["description"]) > len(current["description"]):
                unique[item["id"]] = item
    return list(unique.values())


# ---------------------------------------------------------------------------
# SQLite
# ---------------------------------------------------------------------------

def save_listings(listings: list[dict], db_path: str | Path) -> int:
    """Сохраняет объявления с upsert по id — повторный запуск обновляет данные."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(SCHEMA)
        connection.executemany(
            """
            INSERT INTO listing_descriptions
                (id, url, description, rooms, area, floor, total_floors, price,
                 address, metro, source_file, updated_at)
            VALUES
                (:id, :url, :description, :rooms, :area, :floor, :total_floors, :price,
                 :address, :metro, :source_file, :updated_at)
            ON CONFLICT(id) DO UPDATE SET
                url = excluded.url,
                description = excluded.description,
                rooms = excluded.rooms,
                area = excluded.area,
                floor = excluded.floor,
                total_floors = excluded.total_floors,
                price = excluded.price,
                address = excluded.address,
                metro = excluded.metro,
                source_file = excluded.source_file,
                updated_at = excluded.updated_at
            """,
            [{**item, "updated_at": now} for item in listings],
        )
        connection.commit()
    return len(listings)


def load_descriptions(db_path: str | Path) -> int:
    """Сколько описаний сейчас в базе (для проверки после запуска)."""
    path = Path(db_path)
    if not path.exists():
        return 0
    with closing(sqlite3.connect(path)) as connection:
        return int(connection.execute("SELECT COUNT(*) FROM listing_descriptions").fetchone()[0])


# ---------------------------------------------------------------------------
# Векторизация
# ---------------------------------------------------------------------------

def read_documents(db_path: str | Path) -> list[tuple[str, str]]:
    """Пары (id, текст документа) для всех объявлений базы."""
    with closing(sqlite3.connect(Path(db_path))) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("SELECT * FROM listing_descriptions ORDER BY id").fetchall()
    return [(row["id"], vector_store.document_text(row)) for row in rows]


def make_embedder(model: str, url: str, timeout: float, keep_alive: str | None) -> vector_store.Embedder:
    """Эмбеддер на Haystack ``OllamaDocumentEmbedder``: тексты → векторы."""
    from haystack import Document
    from haystack_integrations.components.embedders.ollama import OllamaDocumentEmbedder

    embedder = OllamaDocumentEmbedder(
        model=model,
        url=url,
        timeout=timeout,
        keep_alive=keep_alive,
        progress_bar=False,
    )

    def embed(texts: list[str]) -> list[list[float]]:
        result = embedder.run(documents=[Document(content=text) for text in texts])
        return [document.embedding for document in result["documents"]]

    return embed


def build_vector_index(db_path: str | Path, embed: vector_store.Embedder, model: str) -> dict:
    """Досчитывает эмбеддинги объявлений и сохраняет их в sqlite-vec."""
    documents = read_documents(db_path)
    done = 0

    def embed_with_progress(texts: list[str]) -> list[list[float]]:
        nonlocal done
        vectors = embed(texts)
        done += len(texts)
        logger.info("  → векторизовано: %d", done)
        return vectors

    connection = vector_store.connect(db_path)
    try:
        return vector_store.index_documents(connection, documents, embed_with_progress, model)
    finally:
        connection.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Извлечение описаний объявлений в SQLite и их векторизация")
    parser.add_argument("--data-dir", default="data", help="Каталог с Excel-выгрузками")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Путь к SQLite-базе")
    parser.add_argument(
        "--no-embed",
        action="store_true",
        help="Только тексты, без эмбеддингов: Ollama не нужна, чат заработает после запуска без флага",
    )
    parser.add_argument("--embed-model", help="Модель эмбеддингов Ollama (по умолчанию OLLAMA_EMBED_MODEL)")
    parser.add_argument("--ollama-url", help="Адрес сервера Ollama (по умолчанию OLLAMA_URL)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    # Клиент Ollama пишет в лог каждый HTTP-запрос: прогресс векторизации и так виден.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    args = parse_args(argv)
    listings = collect_listings(Path(args.data_dir))
    if not listings:
        logger.error("Не удалось извлечь ни одного описания")
        return 1

    saved = save_listings(listings, args.db)
    total = load_descriptions(args.db)
    logger.info("Сохранено уникальных описаний: %d (всего в базе: %d) → %s", saved, total, args.db)

    if args.no_embed:
        logger.info("Векторизация пропущена (--no-embed): RAG-чат заработает после запуска без этого флага.")
        return 0

    from service.llm_chat import settings

    cfg = settings()
    model = args.embed_model or cfg["embed_model"]
    url = args.ollama_url or cfg["ollama_url"]
    logger.info("Векторизация описаний: модель %s, Ollama %s", model, url)
    embed = make_embedder(model, url, cfg["timeout"], cfg["keep_alive"])
    try:
        result = build_vector_index(args.db, embed, model)
    except vector_store.VectorStoreError as exc:
        logger.error("Ошибка векторной базы: %s", exc)
        return 2
    except Exception as exc:  # Ollama не запущена, модель не загружена, таймаут
        logger.error(
            "Не удалось получить эмбеддинги от Ollama (%s): %s\n"
            "Запустите Ollama и загрузите модель: ollama pull %s",
            url, exc, model,
        )
        return 2

    logger.info(
        "Векторная база sqlite-vec: новых и изменённых %d, без изменений %d, удалено %d, "
        "всего векторов %d (модель %s, размерность %s)",
        result["indexed"], result["skipped"], result["removed"],
        result["total"], result["model"], result["dim"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
