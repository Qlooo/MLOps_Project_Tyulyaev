"""Тесты RAG-модуля: настройки, векторный поиск, сборка контекста и запрос к модели."""
# Без `from __future__ import annotations`: фейковые компоненты Haystack ниже
# объявляют типы входов аннотациями метода run().
import pytest
from haystack import Document, component
from haystack.dataclasses import ChatMessage

from extract_descriptions import save_listings
from service import app as app_module
from service import llm_chat, vector_store

LONG_DESCRIPTION = (
    "Просторная квартира с видом на парк, свежий ремонт, "
    "вся мебель остаётся, рядом школа и метро."
)

needs_vec = pytest.mark.skipif(
    not vector_store.extension_supported(),
    reason="Python собран без поддержки расширений SQLite: sqlite-vec не подключить",
)

#: Фейковые эмбеддинги: координата — сколько раз в тексте встречается слово.
KEYWORDS = ("парк", "школ", "балкон")
EMBED_MODEL = "fake-embed"


def fake_embed(texts):
    return [[text.lower().count(word) + 0.01 for word in KEYWORDS] for text in texts]


@component
class FakeTextEmbedder:
    """Подменяет OllamaTextEmbedder в пайплайне поиска."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    @component.output_types(embedding=list[float])
    def run(self, text: str):
        return {"embedding": fake_embed([text])[0]}


@component
class BrokenTextEmbedder:
    """Эмбеддер, у которого «упала» Ollama."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    @component.output_types(embedding=list[float])
    def run(self, text: str):
        raise ConnectionError("Ollama недоступна")


def make_listing(listing_id="1", **overrides):
    item = {
        "id": listing_id,
        "url": f"https://www.domclick.ru/card/sale__flat__{listing_id}",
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
    item.update(overrides)
    return item


LISTINGS = [
    make_listing("1"),
    make_listing("2", rooms=1, price=15_000_000, address="ул. Школьная, 3", metro="Динамо",
                 description="Во дворе школа, рядом ещё одна школа и детский сад, тихий район."),
    make_listing("3", rooms=3, address="ул. Балконная, 7", metro="Сокол",
                 description="Два балкона: большой балкон в комнате и балкон на кухне, вид во двор."),
]


@pytest.fixture()
def listings_db(tmp_path):
    """База с описаниями, но без векторного индекса."""
    path = tmp_path / "listings.db"
    save_listings(LISTINGS, path)
    return path


@pytest.fixture()
def vector_db(listings_db):
    """База с описаниями и векторным индексом из фейковых эмбеддингов."""
    connection = vector_store.connect(listings_db)
    try:
        documents = [(item["id"], vector_store.document_text(item)) for item in LISTINGS]
        vector_store.index_documents(connection, documents, fake_embed, EMBED_MODEL)
    finally:
        connection.close()
    return listings_db


@pytest.fixture()
def chat_settings(monkeypatch):
    """Подставляет настройки чата: путь к тестовой базе и фейковую модель эмбеддингов."""

    def apply(db_path, embed_model=EMBED_MODEL):
        cfg = {**llm_chat.settings(), "db_path": str(db_path), "embed_model": embed_model, "top_k": 2}
        monkeypatch.setattr(llm_chat, "settings", lambda: cfg)
        return cfg

    return apply


# ---------------------------------------------------------------------------
# Настройки
# ---------------------------------------------------------------------------

def test_settings_clamps_top_k(monkeypatch):
    monkeypatch.setattr(llm_chat, "get", lambda key, default=None: {"RAG_TOP_K": "100"}.get(key, default))

    assert llm_chat.settings()["top_k"] == llm_chat.MAX_TOP_K


def test_settings_falls_back_on_invalid_top_k(monkeypatch):
    monkeypatch.setattr(llm_chat, "get", lambda key, default=None: {"RAG_TOP_K": "много"}.get(key, default))

    assert llm_chat.settings()["top_k"] == llm_chat.DEFAULT_TOP_K


def test_settings_reads_timeout_and_keep_alive(monkeypatch):
    values = {"OLLAMA_TIMEOUT": "600", "OLLAMA_KEEP_ALIVE": "1h"}
    monkeypatch.setattr(llm_chat, "get", lambda key, default=None: values.get(key, default))

    cfg = llm_chat.settings()

    assert cfg["timeout"] == 600
    assert cfg["keep_alive"] == "1h"


@pytest.mark.parametrize("raw", ["долго", "0", "-5"])
def test_settings_falls_back_on_invalid_timeout(monkeypatch, raw):
    monkeypatch.setattr(llm_chat, "get", lambda key, default=None: {"OLLAMA_TIMEOUT": raw}.get(key, default))

    assert llm_chat.settings()["timeout"] == llm_chat.DEFAULT_TIMEOUT


# ---------------------------------------------------------------------------
# Документы
# ---------------------------------------------------------------------------

def test_row_to_document_builds_content_meta_and_score():
    row = {**make_listing("1"), "distance": 0.25}

    document = llm_chat.row_to_document(row)

    assert document.content == vector_store.document_text(row)
    assert "ул. Льва Толстого, 10" in document.content
    assert document.meta["id"] == "1"
    assert document.meta["price"] == 25_000_000
    assert "distance" not in document.meta
    assert document.score == pytest.approx(0.75)


def test_index_info_reports_missing_db(tmp_path):
    with pytest.raises(llm_chat.ChatError, match="extract_descriptions"):
        llm_chat.index_info(tmp_path / "absent.db")


def test_serialize_document_rounds_score():
    document = Document(
        content="текст",
        meta={"id": "1", "price": 25_000_000, "description": "  описание  "},
        score=0.123456,
    )

    payload = llm_chat.serialize_document(document)

    assert payload["id"] == "1"
    assert payload["score"] == 0.1235
    assert payload["description"] == "описание"
    assert payload["url"] is None


def test_build_context_marks_empty_result():
    assert llm_chat.build_context([]) == "Подходящих объявлений не найдено."


def test_build_context_joins_documents():
    documents = [Document(content="первое"), Document(content="второе")]

    assert llm_chat.build_context(documents) == "первое\n---\nвторое"


# ---------------------------------------------------------------------------
# Движок
# ---------------------------------------------------------------------------

class StubGenerator:
    """Подменяет OllamaChatGenerator: возвращает заранее заданный ответ."""

    def __init__(self, text="Подойдёт квартира на Льва Толстого, 10."):
        self.text = text
        self.calls: list[list[ChatMessage]] = []

    def run(self, messages):
        self.calls.append(messages)
        return {"replies": [ChatMessage.from_assistant(self.text)]}


def test_ask_returns_answer_with_documents(monkeypatch):
    engine = llm_chat.RagEngine()
    document = Document(
        content="Адрес: ул. Льва Толстого, 10",
        meta={"id": "1", "price": 25_000_000, "address": "ул. Льва Толстого, 10"},
        score=0.9,
    )
    monkeypatch.setattr(engine, "search", lambda question, top_k=None: [document])
    generator = StubGenerator()
    engine._generator = generator

    result = engine.ask("Есть двухкомнатная у Парка культуры?")

    assert result["answer"].startswith("Подойдёт квартира")
    assert [item["id"] for item in result["documents"]] == ["1"]
    assert result["latency_ms"] >= 0
    assert result["model"] == llm_chat.settings()["llm_model"]
    system_prompt, user_prompt = generator.calls[0]
    assert "ассистент по подбору квартир" in system_prompt.text
    assert "Есть двухкомнатная у Парка культуры?" in user_prompt.text
    assert "ул. Льва Толстого, 10" in user_prompt.text


def test_ask_rejects_empty_question():
    engine = llm_chat.RagEngine()

    with pytest.raises(llm_chat.ChatError, match="Пустой запрос"):
        engine.ask("   ")


def test_ask_rejects_too_long_question():
    engine = llm_chat.RagEngine()

    with pytest.raises(llm_chat.ChatError, match="1000"):
        engine.ask("а" * 1001)


# ---------------------------------------------------------------------------
# Векторный поиск: ретривер и пайплайн
# ---------------------------------------------------------------------------

@needs_vec
def test_retriever_returns_nearest_listings(vector_db):
    retriever = llm_chat.SqliteVecRetriever(vector_db, top_k=2)

    documents = retriever.run(query_embedding=fake_embed(["нужен балкон"])[0])["documents"]

    assert len(documents) == 2
    assert documents[0].meta["id"] == "3"
    assert documents[0].score >= documents[1].score


@needs_vec
def test_retriever_respects_top_k_override(vector_db):
    retriever = llm_chat.SqliteVecRetriever(vector_db, top_k=2)

    documents = retriever.run(query_embedding=fake_embed(["школа"])[0], top_k=1)["documents"]

    assert [document.meta["id"] for document in documents] == ["2"]


@needs_vec
def test_search_runs_haystack_pipeline(vector_db, chat_settings, monkeypatch):
    chat_settings(vector_db)
    monkeypatch.setattr(
        "haystack_integrations.components.embedders.ollama.OllamaTextEmbedder", FakeTextEmbedder
    )
    engine = llm_chat.RagEngine()

    documents = engine.search("Квартира с видом на парк")

    assert len(documents) == 2
    assert documents[0].meta["id"] == "1"
    assert "Парк культуры" in documents[0].content
    assert engine.documents_count == 3
    embedder = engine._search_pipeline.get_component("embedder")
    assert embedder.kwargs["model"] == EMBED_MODEL


@needs_vec
def test_build_requires_vector_index(listings_db, chat_settings, monkeypatch):
    chat_settings(listings_db)
    monkeypatch.setattr(
        "haystack_integrations.components.embedders.ollama.OllamaTextEmbedder", FakeTextEmbedder
    )

    with pytest.raises(llm_chat.ChatError, match="нет эмбеддингов"):
        llm_chat.RagEngine().search("двухкомнатная")


@needs_vec
def test_build_rejects_other_embed_model(vector_db, chat_settings, monkeypatch):
    chat_settings(vector_db, embed_model="nomic-embed-text")
    monkeypatch.setattr(
        "haystack_integrations.components.embedders.ollama.OllamaTextEmbedder", FakeTextEmbedder
    )

    with pytest.raises(llm_chat.ChatError, match="Пересоберите индекс"):
        llm_chat.RagEngine().search("двухкомнатная")


def test_build_reports_missing_db(tmp_path, chat_settings):
    chat_settings(tmp_path / "absent.db")

    with pytest.raises(llm_chat.ChatError, match="extract_descriptions"):
        llm_chat.RagEngine().search("двухкомнатная")


@needs_vec
def test_search_wraps_ollama_failure(vector_db, chat_settings, monkeypatch):
    chat_settings(vector_db)
    monkeypatch.setattr(
        "haystack_integrations.components.embedders.ollama.OllamaTextEmbedder", BrokenTextEmbedder
    )

    with pytest.raises(llm_chat.ChatError, match="Ollama"):
        llm_chat.RagEngine().search("двухкомнатная")


@needs_vec
def test_search_reports_vector_store_error(vector_db, chat_settings, monkeypatch):
    chat_settings(vector_db)

    @component
    class ShortEmbedder:
        def __init__(self, **kwargs):
            pass

        @component.output_types(embedding=list[float])
        def run(self, text: str):
            return {"embedding": [1.0, 0.0]}

    monkeypatch.setattr(
        "haystack_integrations.components.embedders.ollama.OllamaTextEmbedder", ShortEmbedder
    )

    with pytest.raises(llm_chat.ChatError, match="Размерность запроса"):
        llm_chat.RagEngine().search("двухкомнатная")


# ---------------------------------------------------------------------------
# HTTP-маршрут /api/chat
# ---------------------------------------------------------------------------

@pytest.fixture()
def client():
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as test_client:
        yield test_client


@pytest.fixture()
def auth_headers():
    return {"Authorization": f"Bearer {app_module.AUTH_TOKEN}"}


def test_chat_requires_token(client):
    response = client.post("/api/chat", json={"question": "двухкомнатная"})

    assert response.status_code == 401


def test_chat_rejects_empty_question(client, auth_headers):
    response = client.post("/api/chat", json={"question": "  "}, headers=auth_headers)

    assert response.status_code == 400
    assert response.get_json()["status"] == "error"


def test_chat_rejects_non_json_body(client, auth_headers):
    response = client.post("/api/chat", data="not json", headers=auth_headers)

    assert response.status_code == 400


def test_chat_returns_answer(client, auth_headers, monkeypatch):
    payload = {
        "answer": "Подойдёт квартира на Льва Толстого, 10.",
        "documents": [{"id": "1", "price": 25_000_000}],
        "latency_ms": 12.5,
        "model": "qwen3:8b",
    }
    monkeypatch.setattr(llm_chat, "ask", lambda question: payload)

    response = client.post("/api/chat", json={"question": "двухкомнатная"}, headers=auth_headers)

    body = response.get_json()
    assert response.status_code == 200
    assert body["status"] == "success"
    assert body["data"]["answer"] == payload["answer"]
    assert body["data"]["documents"][0]["id"] == "1"


def test_chat_reports_chat_error_as_503(client, auth_headers, monkeypatch):
    def broken(question):
        raise llm_chat.ChatError("Ollama не запущена")

    monkeypatch.setattr(llm_chat, "ask", broken)

    response = client.post("/api/chat", json={"question": "двухкомнатная"}, headers=auth_headers)

    assert response.status_code == 503
    assert "Ollama" in response.get_json()["data"]

