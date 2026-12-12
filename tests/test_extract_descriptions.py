"""Тесты извлечения описаний объявлений из выгрузок в SQLite и их векторизации."""
from __future__ import annotations

import pandas as pd
import pytest

import extract_descriptions
from extract_descriptions import (
    ADDRESS_HEADER,
    AREA_HEADER,
    DESCRIPTION_HEADER,
    FLOOR_HEADER,
    ID_HEADER,
    METRO_HEADER,
    PRICE_HEADER,
    ROOMS_HEADER,
    clean_description,
    collect_listings,
    extract_id,
    extract_listings_from_file,
    load_descriptions,
    parse_area,
    parse_floor,
    parse_price,
    parse_rooms,
    save_listings,
)
from service import vector_store

needs_vec = pytest.mark.skipif(
    not vector_store.extension_supported(),
    reason="Python собран без поддержки расширений SQLite: sqlite-vec не подключить",
)

LONG_DESCRIPTION = (
    "Просторная квартира с видом на парк, свежий ремонт, "
    "вся мебель остаётся, рядом школа и метро."
)


def make_workbook(path, rows):
    """Собирает выгрузку с шапкой Instant Data Scraper, как в исходных файлах."""
    frame = pd.DataFrame(rows)
    frame.to_excel(path, index=False)
    return path


def listing_row(
    url="https://www.domclick.ru/card/sale__flat__123456789",
    description=LONG_DESCRIPTION,
    rooms="2-комн.",
    area="56 м²",
    floor="5/9",
    address="ул. Льва Толстого, 10",
    metro="Парк культуры",
    price="25 000 000 ₽",
):
    return {
        ID_HEADER: url,
        DESCRIPTION_HEADER: description,
        ROOMS_HEADER: rooms,
        AREA_HEADER: area,
        FLOOR_HEADER: floor,
        ADDRESS_HEADER: address,
        METRO_HEADER: metro,
        PRICE_HEADER: price,
    }


# ---------------------------------------------------------------------------
# Разбор ячеек
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("text", "expected"),
    [("2-комн.", 2), ("1-комн. квартира", 1), ("Студия", 0), ("", None), ("апартаменты", None)],
)
def test_parse_rooms(text, expected):
    assert parse_rooms(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("56 м²", 56.0), ("56,5 м²", 56.5), ("42.3м", 42.3), ("", None), ("без площади", None)],
)
def test_parse_area(text, expected):
    assert parse_area(text) == expected


def test_parse_floor_extracts_both_numbers():
    assert parse_floor("5/9") == (5, 9)
    assert parse_floor("") == (None, None)
    assert parse_floor("последний") == (None, None)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("25 000 000 ₽", 25_000_000), ("9 900 000", 9_900_000), ("", None), ("цена", None)],
)
def test_parse_price(text, expected):
    assert parse_price(text) == expected


def test_clean_description_turns_escaped_newlines_into_breaks():
    assert clean_description("Первая строка\\nВторая   строка") == "Первая строка\nВторая строка"


def test_extract_id_from_card_url():
    assert extract_id("https://www.domclick.ru/card/sale__flat__123456789") == "123456789"
    assert extract_id("https://www.domclick.ru/search") is None


# ---------------------------------------------------------------------------
# Чтение выгрузки
# ---------------------------------------------------------------------------

def test_extract_listings_from_file(tmp_path):
    path = make_workbook(tmp_path / "part1.xlsx", [listing_row()])

    listings = extract_listings_from_file(path)

    assert len(listings) == 1
    item = listings[0]
    assert item["id"] == "123456789"
    assert item["rooms"] == 2
    assert item["area"] == 56.0
    assert (item["floor"], item["total_floors"]) == (5, 9)
    assert item["price"] == 25_000_000
    assert item["metro"] == "Парк культуры"
    assert item["source_file"] == "part1.xlsx"


def test_extract_listings_skips_short_descriptions(tmp_path):
    rows = [listing_row(description="коротко"), listing_row(url="https://www.domclick.ru/card/sale__flat__2")]
    path = make_workbook(tmp_path / "short.xlsx", rows)

    listings = extract_listings_from_file(path)

    assert [item["id"] for item in listings] == ["2"]


def test_collect_listings_keeps_longest_description(tmp_path):
    first = make_workbook(tmp_path / "a.xlsx", [listing_row(description=LONG_DESCRIPTION)])
    second = make_workbook(
        tmp_path / "b.xlsx",
        [listing_row(description=LONG_DESCRIPTION + " Также есть кладовая и балкон.")],
    )
    assert first.exists() and second.exists()

    listings = collect_listings(tmp_path)

    assert len(listings) == 1
    assert listings[0]["description"].endswith("балкон.")


def test_collect_listings_reports_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="Excel"):
        collect_listings(tmp_path)


# ---------------------------------------------------------------------------
# SQLite
# ---------------------------------------------------------------------------

def test_save_listings_upserts_by_id(tmp_path):
    db_path = tmp_path / "listings.db"
    item = {
        "id": "1",
        "url": "https://www.domclick.ru/card/sale__flat__1",
        "description": LONG_DESCRIPTION,
        "rooms": 2,
        "area": 56.0,
        "floor": 5,
        "total_floors": 9,
        "price": 25_000_000,
        "address": "ул. Льва Толстого, 10",
        "metro": "Парк культуры",
        "source_file": "a.xlsx",
    }

    assert save_listings([item], db_path) == 1
    assert save_listings([{**item, "price": 24_000_000}], db_path) == 1

    assert load_descriptions(db_path) == 1
    import sqlite3

    with sqlite3.connect(db_path) as connection:
        price = connection.execute("SELECT price FROM listing_descriptions").fetchone()[0]
    assert price == 24_000_000


def test_load_descriptions_for_missing_db(tmp_path):
    assert load_descriptions(tmp_path / "absent.db") == 0


# ---------------------------------------------------------------------------
# Запуск скрипта: тексты и векторная база
# ---------------------------------------------------------------------------

def fake_embed(texts):
    """Фейковые эмбеддинги вместо Ollama: размерность 3."""
    return [[text.count("парк") + 0.01, text.count("школ") + 0.01, 1.0] for text in texts]


@pytest.fixture()
def data_dir(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    rows = [listing_row(), listing_row(url="https://www.domclick.ru/card/sale__flat__2", metro="Сокол")]
    make_workbook(folder / "domclick.xlsx", rows)
    return folder


def run_main(data_dir, db_path, *extra):
    return extract_descriptions.main(["--data-dir", str(data_dir), "--db", str(db_path), *extra])


def test_main_without_embeddings_saves_texts(data_dir, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("с --no-embed Ollama не нужна")

    monkeypatch.setattr(extract_descriptions, "make_embedder", forbidden)
    db_path = tmp_path / "listings.db"

    assert run_main(data_dir, db_path, "--no-embed") == 0
    assert load_descriptions(db_path) == 2


@needs_vec
def test_main_builds_vector_index(data_dir, tmp_path, monkeypatch):
    calls = {}

    def make_fake_embedder(model, url, timeout, keep_alive):
        calls.update(model=model, url=url)
        return fake_embed

    monkeypatch.setattr(extract_descriptions, "make_embedder", make_fake_embedder)
    db_path = tmp_path / "listings.db"

    code = run_main(data_dir, db_path, "--embed-model", "fake-embed", "--ollama-url", "http://ollama:1")

    assert code == 0
    assert calls == {"model": "fake-embed", "url": "http://ollama:1"}
    connection = vector_store.connect(db_path)
    try:
        assert vector_store.stats(connection) == {"documents": 2, "model": "fake-embed", "dim": 3}
    finally:
        connection.close()


@needs_vec
def test_main_reports_ollama_failure(data_dir, tmp_path, monkeypatch):
    def broken_embed(texts):
        raise ConnectionError("connection refused")

    monkeypatch.setattr(extract_descriptions, "make_embedder", lambda *args: broken_embed)
    db_path = tmp_path / "listings.db"

    assert run_main(data_dir, db_path, "--embed-model", "fake-embed") == 2
    # Тексты при этом уже сохранены: чат можно включить, когда Ollama заработает.
    assert load_descriptions(db_path) == 2


def test_read_documents_builds_texts(tmp_path, data_dir):
    db_path = tmp_path / "listings.db"
    save_listings(extract_descriptions.collect_listings(data_dir), db_path)

    documents = extract_descriptions.read_documents(db_path)

    assert [doc_id for doc_id, _ in documents] == ["123456789", "2"]
    assert documents[1][1].startswith("Адрес: ул. Льва Толстого, 10. Метро: Сокол.")
