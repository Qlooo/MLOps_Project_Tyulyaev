"""Тесты RAG-модуля: настройки, документы, сборка контекста и запрос к модели."""
from __future__ import annotations

import pytest
from haystack import Document
from haystack.dataclasses import ChatMessage

from extract_descriptions import save_listings
from service import app as app_module
from service import llm_chat

LONG_DESCRIPTION = (
    "Просторная квартира с видом на парк, свежий ремонт, "
    "вся мебель остаётся, рядом школа и метро."
)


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


@pytest.fixture()
def listings_db(tmp_path):
    path = tmp_path / "listings.db"
    save_listings([make_listing("1"), make_listing("2", rooms=1, price=15_000_000)], path)
    return path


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

def test_load_documents_reads_listings(listings_db):
    documents = llm_chat.load_documents(listings_db)

    assert len(documents) == 2
    first = next(document for document in documents if document.meta["id"] == "1")
    assert "ул. Льва Толстого, 10" in first.content
    assert "Парк культуры" in first.content
    assert first.meta["price"] == 25_000_000


def test_load_documents_reports_missing_db(tmp_path):
    with pytest.raises(llm_chat.ChatError, match="extract_descriptions"):
        llm_chat.load_documents(tmp_path / "absent.db")


def test_load_documents_reports_empty_db(tmp_path):
    import sqlite3

    from extract_descriptions import SCHEMA

    path = tmp_path / "empty.db"
    with sqlite3.connect(path) as connection:
        connection.executescript(SCHEMA)

    with pytest.raises(llm_chat.ChatError, match="нет описаний"):
        llm_chat.load_documents(path)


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


def test_search_wraps_ollama_failure(monkeypatch):
    engine = llm_chat.RagEngine()

    class BrokenEmbedder:
        def run(self, text):
            raise ConnectionError("Ollama недоступна")

    engine._text_embedder = BrokenEmbedder()
    engine._retriever = object()
    engine._top_k = 5

    with pytest.raises(llm_chat.ChatError, match="Ollama"):
        engine.search("двухкомнатная")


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

