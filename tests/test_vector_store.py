"""Тесты векторной базы описаний (SQLite + sqlite-vec) с фейковым эмбеддером."""
import pytest

from extract_descriptions import save_listings
from service import vector_store

pytestmark = pytest.mark.skipif(
    not vector_store.extension_supported(),
    reason="Python собран без поддержки расширений SQLite: sqlite-vec не подключить",
)

#: Фейковый эмбеддер: координата вектора — сколько раз в тексте встречается слово.
KEYWORDS = ("парк", "школ", "балкон")


def fake_embed(texts):
    return [[text.lower().count(word) + 0.01 for word in KEYWORDS] for text in texts]


class CountingEmbedder:
    """Запоминает, какие тексты векторизовались, чтобы проверить инкрементальность."""

    def __init__(self, embed=fake_embed):
        self.embed = embed
        self.texts: list[str] = []

    def __call__(self, texts):
        self.texts.extend(texts)
        return self.embed(texts)


def make_listing(listing_id, description, **overrides):
    item = {
        "id": listing_id,
        "url": f"https://www.domclick.ru/card/sale__flat__{listing_id}",
        "description": description,
        "rooms": 2,
        "area": 56.0,
        "floor": 5,
        "total_floors": 9,
        "price": 25_000_000,
        "address": f"ул. Тестовая, {listing_id}",
        "metro": "Парк культуры",
        "source_file": "a.xlsx",
    }
    item.update(overrides)
    return item


LISTINGS = [
    make_listing("1", "Окна выходят на парк, рядом ещё один парк и сквер.", metro="Сокол"),
    make_listing("2", "Во дворе школа и детский сад, до школы пять минут.", metro="Динамо"),
    make_listing("3", "Большой балкон, второй балкон на кухне.", metro="Аэропорт"),
]


def documents_of(listings):
    return [(item["id"], vector_store.document_text(item)) for item in listings]


@pytest.fixture()
def db_path(tmp_path):
    path = tmp_path / "listings.db"
    save_listings(LISTINGS, path)
    return path


@pytest.fixture()
def connection(db_path):
    conn = vector_store.connect(db_path)
    yield conn
    conn.close()


# ---------------------------------------------------------------------------
# Текст документа и подключение
# ---------------------------------------------------------------------------

def test_document_text_contains_metadata_and_description():
    text = vector_store.document_text(LISTINGS[0])

    assert text.startswith("Адрес: ул. Тестовая, 1. Метро: Сокол. Комнат: 2.")
    assert "Площадь: 56.0 м². Этаж: 5/9. Цена: 25000000 руб." in text
    assert text.endswith("рядом ещё один парк и сквер.")


def test_document_text_marks_missing_values():
    item = make_listing("9", "описание", address="", metro=None, rooms=None, floor=None, total_floors=None)

    text = vector_store.document_text(item)

    assert "Адрес: не указан. Метро: не указано. Комнат: ?." in text
    assert "Этаж: ?/?." in text


def test_connect_reports_missing_db(tmp_path):
    with pytest.raises(vector_store.VectorStoreError, match="extract_descriptions"):
        vector_store.connect(tmp_path / "absent.db")


# ---------------------------------------------------------------------------
# Индексация
# ---------------------------------------------------------------------------

def test_index_documents_stores_vectors(connection):
    result = vector_store.index_documents(connection, documents_of(LISTINGS), fake_embed, "fake-embed")

    assert result == {"indexed": 3, "skipped": 0, "removed": 0, "total": 3, "model": "fake-embed", "dim": 3}
    assert vector_store.stats(connection) == {"documents": 3, "model": "fake-embed", "dim": 3}


def test_index_documents_is_incremental(connection):
    vector_store.index_documents(connection, documents_of(LISTINGS), fake_embed, "fake-embed")
    changed = [LISTINGS[0], make_listing("2", LISTINGS[1]["description"] + " Есть балкон.")]
    embedder = CountingEmbedder()

    result = vector_store.index_documents(connection, documents_of(changed), embedder, "fake-embed")

    # Первое объявление не менялось, второе изменилось, третье исчезло из выгрузки.
    assert (result["indexed"], result["skipped"], result["removed"], result["total"]) == (1, 1, 1, 2)
    assert len(embedder.texts) == 1 and "Есть балкон." in embedder.texts[0]


def test_index_documents_rebuilds_on_model_change(connection):
    vector_store.index_documents(connection, documents_of(LISTINGS), fake_embed, "fake-embed")
    embedder = CountingEmbedder(lambda texts: [vector + [1.0] for vector in fake_embed(texts)])

    result = vector_store.index_documents(connection, documents_of(LISTINGS), embedder, "other-embed")

    assert result["indexed"] == 3 and result["dim"] == 4
    assert vector_store.stats(connection) == {"documents": 3, "model": "other-embed", "dim": 4}


def test_index_documents_rejects_dimension_change_for_same_model(connection):
    vector_store.index_documents(connection, documents_of(LISTINGS[:2]), fake_embed, "fake-embed")

    with pytest.raises(vector_store.VectorStoreError, match="Размерность"):
        vector_store.index_documents(
            connection, documents_of(LISTINGS), lambda texts: [[1.0, 2.0] for _ in texts], "fake-embed"
        )


def test_index_documents_requires_documents(connection):
    with pytest.raises(vector_store.VectorStoreError, match="пуста"):
        vector_store.index_documents(connection, [], fake_embed, "fake-embed")


# ---------------------------------------------------------------------------
# Поиск
# ---------------------------------------------------------------------------

def test_search_returns_nearest_listings_first(connection):
    vector_store.index_documents(connection, documents_of(LISTINGS), fake_embed, "fake-embed")

    rows = vector_store.search(connection, fake_embed(["квартира у парка"])[0], top_k=2)

    assert len(rows) == 2
    assert rows[0]["id"] == "1"
    assert rows[0]["metro"] == "Сокол"
    assert rows[0]["price"] == 25_000_000
    assert rows[0]["distance"] <= rows[1]["distance"]


def test_search_finds_listing_by_meaning(connection):
    vector_store.index_documents(connection, documents_of(LISTINGS), fake_embed, "fake-embed")

    rows = vector_store.search(connection, fake_embed(["нужен балкон"])[0], top_k=1)

    assert rows[0]["id"] == "3"


def test_search_requires_index(connection):
    with pytest.raises(vector_store.VectorStoreError, match="не построен"):
        vector_store.search(connection, [1.0, 0.0, 0.0], top_k=3)


def test_search_rejects_wrong_dimension(connection):
    vector_store.index_documents(connection, documents_of(LISTINGS), fake_embed, "fake-embed")

    with pytest.raises(vector_store.VectorStoreError, match="Размерность запроса"):
        vector_store.search(connection, [1.0, 0.0], top_k=3)
