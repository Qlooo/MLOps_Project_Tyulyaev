"""Тесты оценки качества RAG-поиска: разметка вопросов и метрики ранжирования."""
from __future__ import annotations

import pytest

from scripts.evaluate_rag import (
    build_queries,
    evaluate,
    matches_constraints,
    normalize_text,
    rooms_phrase,
    same_metro,
    score_ranking,
)


def make_listing(listing_id, metro="Парк культуры", rooms=2, price=20_000_000):
    return {
        "id": listing_id,
        "metro": metro,
        "rooms": rooms,
        "price": price,
        "area": 56.0,
        "address": "ул. Льва Толстого, 10",
    }


# ---------------------------------------------------------------------------
# Нормализация и ограничения
# ---------------------------------------------------------------------------

def test_normalize_text_strips_metro_prefix():
    assert normalize_text("  м. Парк   культуры ") == "парк культуры"
    assert normalize_text(None) == ""


def test_same_metro_tolerates_prefixes():
    assert same_metro("м. Парк культуры", "Парк культуры")
    assert same_metro("Парк культуры", "парк культуры")
    assert not same_metro("Парк культуры", "Кропоткинская")
    assert not same_metro("", "Кропоткинская")


def test_rooms_phrase():
    assert rooms_phrase(0) == "студию"
    assert rooms_phrase(2) == "2-комнатную квартиру"


def test_matches_constraints_checks_rooms_and_price():
    query = {"metro": "Парк культуры", "rooms": 2, "max_price": 21_000_000}

    assert matches_constraints(make_listing("1"), query)
    assert not matches_constraints(make_listing("2", rooms=1), query)
    assert not matches_constraints(make_listing("3", price=30_000_000), query)
    assert not matches_constraints(make_listing("4", metro="Арбатская"), query)
    assert not matches_constraints({"id": "5"}, query)


# ---------------------------------------------------------------------------
# Построение вопросов
# ---------------------------------------------------------------------------

def test_build_queries_skips_listings_without_metro():
    listings = [make_listing("1"), make_listing("2", metro=""), make_listing("3")]

    queries = build_queries(listings, limit=10)

    assert [query["anchor_id"] for query in queries] == ["1", "3"]


def test_build_queries_sets_price_margin():
    queries = build_queries([make_listing("1", price=20_000_000)], limit=1)

    assert queries[0]["max_price"] == pytest.approx(26_000_000)
    assert "Парк культуры" in queries[0]["question"]


def test_build_queries_limits_count():
    listings = [make_listing(str(index)) for index in range(40)]

    assert len(build_queries(listings, limit=10)) == 10


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------

def test_score_ranking_finds_first_relevant_document():
    assert score_ranking(["9", "1", "7"], {"1", "7"}) == {
        "hit": True,
        "rank": 2,
        "reciprocal_rank": pytest.approx(0.5),
    }


def test_score_ranking_reports_miss():
    assert score_ranking(["9", "8"], {"1"}) == {"hit": False, "rank": None, "reciprocal_rank": 0.0}


def test_evaluate_aggregates_metrics():
    listings = [
        make_listing("1"),
        make_listing("2"),
        make_listing("3", metro="Арбатская"),
    ]
    queries = build_queries(listings, limit=2)

    def search(question, top_k):
        # Первый вопрос — попадание с рангом 1, второй — промах.
        if question == queries[0]["question"]:
            return [make_listing("1"), make_listing("3")]
        return [make_listing("3")]

    report = evaluate(queries, listings, search, top_k=2)

    summary = report["summary"]
    assert summary["queries"] == 2
    assert summary["hit_rate"] == pytest.approx(0.5)
    assert summary["mrr"] == pytest.approx(0.5)
    assert summary["misses"] == 1
    assert 0 <= summary["constraint_compliance"] <= 1
    assert len(report["details"]) == 2


def test_evaluate_without_queries_returns_zeros():
    report = evaluate([], [], lambda question, top_k: [])

    assert report["summary"]["queries"] == 0
    assert report["summary"]["hit_rate"] == 0.0
    assert report["summary"]["mrr"] == 0.0
