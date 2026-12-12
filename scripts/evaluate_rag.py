"""Оценка качества RAG-поиска по описаниям объявлений.

Размеченный набор строится из самой базы ``features/listings.db`` без ручной
разметки: «якорное» объявление превращается в вопрос, а релевантными
считаются все объявления с тем же метро и тем же числом комнат. Метрики:

* **HitRate@k** — доля вопросов, где хотя бы одно релевантное объявление
  попало в top-k;
* **MRR** — средний обратный ранг первого релевантного объявления
  (1.0 — оно всегда первое, 0 — не найдено);
* **Constraint compliance** — доля выданных объявлений, реально
  удовлетворяющих ограничениям вопроса (метро, комнаты, цена).

Запуск (нужны запущенная Ollama и модели из ``.env``)::

    python scripts/evaluate_rag.py
    python scripts/evaluate_rag.py --top-k 3 --limit 30 --verbose
    python scripts/evaluate_rag.py --out reports/rag_eval.json
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import sys
import time
from pathlib import Path

DEFAULT_DB_PATH = "features/listings.db"
DEFAULT_TOP_K = 5
DEFAULT_LIMIT = 50
DEFAULT_OUT = "reports/rag_eval.json"

TEMPLATES = (
    "Ищу {rooms_phrase} рядом с метро {metro}",
    "Есть ли у метро {metro} варианты: {rooms_phrase}?",
    "{rooms_phrase} около метро {metro}, желательно до {price} млн рублей",
)


# ---------------------------------------------------------------------------
# Разметка
# ---------------------------------------------------------------------------

def normalize_text(value) -> str:
    """Приводит название метро к сравнимому виду: без «м.», регистра и пробелов."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = text.removeprefix("м.").removeprefix("метро").strip()
    return " ".join(text.split())


def same_metro(left, right) -> bool:
    """Сравнивает названия метро с учётом сокращений в выгрузках."""
    a, b = normalize_text(left), normalize_text(right)
    if not a or not b:
        return False
    return a == b or a in b or b in a


def rooms_phrase(rooms: int) -> str:
    """«студия», «1-комнатная», «2-комнатная» …"""
    return "студию" if rooms == 0 else f"{rooms}-комнатную квартиру"


def build_queries(listings: list[dict], limit: int = DEFAULT_LIMIT) -> list[dict]:
    """Строит вопросы из объявлений: метро, комнаты и цена задают ограничения."""
    usable = [
        item
        for item in listings
        if item.get("metro") and item.get("rooms") is not None and item.get("id")
    ]
    if not usable:
        return []

    step = max(1, len(usable) // max(1, limit))
    selected = usable[::step][:limit]

    queries: list[dict] = []
    for index, item in enumerate(selected):
        template = TEMPLATES[index % len(TEMPLATES)]
        price_million = None
        if item.get("price"):
            # В вопросе цена с запасом: объявления дешевле порога считаются подходящими.
            price_million = round(float(item["price"]) * 1.3 / 1_000_000, 1)
        question = template.format(
            rooms_phrase=rooms_phrase(int(item["rooms"])),
            metro=str(item["metro"]).strip(),
            price=price_million if price_million is not None else "…",
        )
        queries.append(
            {
                "question": question,
                "metro": item["metro"],
                "rooms": int(item["rooms"]),
                "max_price": int(price_million * 1_000_000) if price_million else None,
                "anchor_id": item["id"],
            }
        )
    return queries


def matches_constraints(document: dict, query: dict) -> bool:
    """Удовлетворяет ли выданное объявление ограничениям вопроса."""
    if not same_metro(document.get("metro"), query.get("metro")):
        return False
    rooms = document.get("rooms")
    if rooms is not None and int(rooms) != int(query["rooms"]):
        return False
    max_price = query.get("max_price")
    price = document.get("price")
    if max_price is not None and price is not None and float(price) > max_price:
        return False
    return True


def relevant_ids(listings: list[dict], query: dict) -> set[str]:
    """Все объявления базы, релевантные вопросу (то же метро и то же число комнат)."""
    return {
        str(item["id"])
        for item in listings
        if item.get("id") and matches_constraints(item, query)
    }


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------

def score_ranking(retrieved_ids: list[str], relevant: set[str]) -> dict:
    """Hit и обратный ранг первого релевантного документа в выдаче."""
    rank = None
    for position, doc_id in enumerate(retrieved_ids, start=1):
        if str(doc_id) in relevant:
            rank = position
            break
    return {
        "hit": rank is not None,
        "rank": rank,
        "reciprocal_rank": 1.0 / rank if rank else 0.0,
    }


def evaluate(
    queries: list[dict],
    listings: list[dict],
    search_fn,
    top_k: int = DEFAULT_TOP_K,
) -> dict:
    """Прогоняет вопросы через поиск и собирает метрики.

    Args:
        queries: вопросы из :func:`build_queries`.
        listings: все объявления базы — для определения релевантных.
        search_fn: ``(question, top_k) -> list[dict]`` с полями объявления.
    """
    details: list[dict] = []
    latencies: list[float] = []
    compliance_values: list[float] = []

    for query in queries:
        relevant = relevant_ids(listings, query)
        if not relevant:
            continue

        started = time.perf_counter()
        documents = search_fn(query["question"], top_k) or []
        latency_ms = (time.perf_counter() - started) * 1000
        latencies.append(latency_ms)

        retrieved_ids = [str(document.get("id")) for document in documents]
        ranking = score_ranking(retrieved_ids, relevant)
        if documents:
            matched = sum(1 for document in documents if matches_constraints(document, query))
            compliance_values.append(matched / len(documents))

        details.append(
            {
                "question": query["question"],
                "anchor_id": query["anchor_id"],
                "relevant_count": len(relevant),
                "retrieved_ids": retrieved_ids,
                **ranking,
                "latency_ms": round(latency_ms, 1),
            }
        )

    total = len(details)
    summary = {
        "queries": total,
        "top_k": top_k,
        "hit_rate": round(sum(1 for item in details if item["hit"]) / total, 4) if total else 0.0,
        "mrr": round(sum(item["reciprocal_rank"] for item in details) / total, 4) if total else 0.0,
        "constraint_compliance": (
            round(sum(compliance_values) / len(compliance_values), 4) if compliance_values else 0.0
        ),
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 1) if latencies else 0.0,
            "median": round(statistics.median(latencies), 1) if latencies else 0.0,
            "max": round(max(latencies), 1) if latencies else 0.0,
        },
        "misses": sum(1 for item in details if not item["hit"]),
    }
    return {"summary": summary, "details": details}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def load_listings(db_path: str | Path) -> list[dict]:
    """Читает объявления из базы, которую наполняет extract_descriptions.py."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(
            f"База '{path}' не найдена. Сначала выполните: python extract_descriptions.py"
        )
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT id, url, description, rooms, area, floor, total_floors,
                   price, address, metro
            FROM listing_descriptions
            """
        ).fetchall()
    return [dict(row) for row in rows]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Оценка качества RAG-поиска по объявлениям")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Путь к SQLite с описаниями")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Сколько объявлений достаёт поиск")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Сколько вопросов построить")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Куда сохранить JSON с результатами")
    parser.add_argument("--verbose", action="store_true", help="Печать результата по каждому вопросу")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)
    if __package__ in (None, ""):  # прямой запуск: python scripts/evaluate_rag.py
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from service import llm_chat  # noqa: PLC0415 — путь к проекту добавляется выше

    listings = load_listings(args.db)
    queries = build_queries(listings, limit=args.limit)
    if not queries:
        print("Не удалось построить вопросы: в базе нет метро/комнат. Запустите extract_descriptions.py")
        return 1

    def search(question: str, top_k: int):
        return [llm_chat.serialize_document(document) for document in llm_chat.search(question, top_k)]

    try:
        report = evaluate(queries, listings, search, top_k=args.top_k)
    except llm_chat.ChatError as exc:
        print(f"Оценка не выполнена: {exc}")
        return 2

    summary = report["summary"]
    print(f"Вопросов: {summary['queries']} · top_k: {summary['top_k']}")
    print(f"HitRate@{summary['top_k']}: {summary['hit_rate']:.3f}")
    print(f"MRR: {summary['mrr']:.3f}")
    print(f"Соответствие ограничениям: {summary['constraint_compliance']:.3f}")
    print(
        "Задержка поиска, мс: "
        f"mean {summary['latency_ms']['mean']}, "
        f"median {summary['latency_ms']['median']}, "
        f"max {summary['latency_ms']['max']}"
    )
    print(f"Промахов: {summary['misses']}")

    if args.verbose:
        for item in report["details"]:
            mark = "✓" if item["hit"] else "✗"
            print(f"  {mark} {item['question']} → ранг {item['rank']}, {item['latency_ms']} мс")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Отчёт сохранён: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
