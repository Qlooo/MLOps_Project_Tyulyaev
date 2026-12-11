"""Подготовка данных для обучения модели.

Скрипт читает выгрузки объявлений domclick (``.xlsx``), вытаскивает из
неструктурированных ячеек число комнат, площадь, этаж, этажность и цену,
и сохраняет два файла:

* ``features/raw_features.csv``   — распознанные значения как есть;
* ``features/train_features.csv`` — матрица признаков в том порядке и с теми
  же типами, которые использует сервис (``service/predict.py``).

Запуск::

    python preprocess.py                        # data/ -> features/
    python preprocess.py --data-dir data --out-dir features
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger("preprocess")

#: Заголовки, под которыми Instant Data Scraper отдаёт ссылку на объявление.
ID_COLUMN_CANDIDATES = ("sNO6x href", "sNO6x  href", "href")

#: Порядок колонок в ``features/raw_features.csv``.
RAW_COLUMNS = ["id", "rooms", "area", "floor", "total_floors", "price", "source_file"]

#: Признаки модели — строго в том же порядке, что и в ``service/predict.py``.
FEATURE_COLUMNS = [
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
]

CARD_URL_PATTERN = re.compile(r"/card/[a-z_]+__\d+")
ID_PATTERNS = (
    re.compile(r"sale__flat__(\d+)"),
    re.compile(r"/card/[a-z_]+__(\d+)"),
)

ROOMS_PATTERN = re.compile(r"(\d+)\s*-\s*комн", re.IGNORECASE)
STUDIO_PATTERN = re.compile(r"студи", re.IGNORECASE)
AREA_PATTERN = re.compile(r"(\d+(?:[.,]\d+)?)\s*м[²2]")
FLOOR_PATTERN = re.compile(r"(\d+)\s*/\s*(\d+)\s*эт")
PRICE_PATTERN = re.compile(r"([\d\s  ]+)\s*₽")


def configure_logging() -> None:
    """Логи в UTF-8: консоль Windows по умолчанию cp1251 и падает на кириллице."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)


# ---------------------------------------------------------------------------
# Разбор листа Excel
# ---------------------------------------------------------------------------

def find_id_column(df: pd.DataFrame) -> int | None:
    """Ищет колонку со ссылками на объявления domclick.

    Сначала по точному заголовку в первых строках листа (у domclick шапка
    встречается не в первой строке), затем — по содержимому: большинство
    значений похожи на ссылки ``/card/...``.
    """
    lowered = {name.lower() for name in ID_COLUMN_CANDIDATES}
    for col_idx in df.columns:
        for row_idx in range(min(5, len(df))):
            if str(df.iat[row_idx, col_idx]).strip().lower() in lowered:
                return col_idx

    for col_idx in df.columns:
        values = df[col_idx].dropna().astype(str)
        if values.empty:
            continue
        hits = values.str.contains(CARD_URL_PATTERN, regex=True).sum()
        if hits >= max(1, len(values) * 0.5):
            return col_idx
    return None


def extract_id(text: str) -> str | None:
    """Достаёт числовой id объявления из ссылки."""
    if not isinstance(text, str):
        return None
    for pattern in ID_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1)
    return None


def extract_features(text: str) -> dict:
    """Извлекает признаки из склеенного текста строки объявления."""
    features = {"rooms": None, "area": None, "floor": None, "total_floors": None, "price": None}
    if not isinstance(text, str):
        return features

    match = ROOMS_PATTERN.search(text)
    if match:
        features["rooms"] = int(match.group(1))
    elif STUDIO_PATTERN.search(text):
        features["rooms"] = 0

    match = AREA_PATTERN.search(text)
    if match:
        features["area"] = float(match.group(1).replace(",", "."))

    match = FLOOR_PATTERN.search(text)
    if match:
        features["floor"] = int(match.group(1))
        features["total_floors"] = int(match.group(2))

    match = PRICE_PATTERN.search(text)
    if match:
        digits = re.sub(r"[\s  ]", "", match.group(1))
        if digits.isdigit():
            features["price"] = int(digits)

    return features


def process_workbook(path: Path) -> pd.DataFrame:
    """Читает один Excel-файл и возвращает строки с id и признаками."""
    df = pd.read_excel(path, header=None, dtype=str).fillna("")
    id_col = find_id_column(df)
    if id_col is None:
        logger.warning("  ⚠ не найдена колонка со ссылкой в %s", path.name)
        return pd.DataFrame(columns=RAW_COLUMNS)

    rows = []
    for _, row in df.iterrows():
        listing_id = extract_id(str(row.iloc[id_col]))
        if listing_id is None:
            continue  # шапка, пустые строки, баннеры

        # Признаки ищем во всех ячейках, кроме самой ссылки.
        text = " | ".join(
            str(value) for index, value in enumerate(row.values)
            if index != id_col and str(value).strip()
        )
        features = extract_features(text)
        features.update(id=listing_id, source_file=path.name)
        rows.append(features)

    return pd.DataFrame(rows, columns=RAW_COLUMNS)


# ---------------------------------------------------------------------------
# Преобразование к матрице признаков
# ---------------------------------------------------------------------------

def build_train_features(raw: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Превращает сырые строки в матрицу признаков и убирает мусор.

    Строки без цены, площади или этажности бесполезны для обучения — они
    отбрасываются. Экстремальные значения площадей и цен отсекаются, чтобы
    пара опечаток в объявлениях не портила линейную модель.
    """
    params = params or {}
    rooms = pd.to_numeric(raw["rooms"], errors="coerce")
    area = pd.to_numeric(raw["area"], errors="coerce")
    floor = pd.to_numeric(raw["floor"], errors="coerce")
    total_floors = pd.to_numeric(raw["total_floors"], errors="coerce")
    price = pd.to_numeric(raw["price"], errors="coerce")

    features = pd.DataFrame(
        {
            "id": raw["id"].values,
            "total_meters": area.astype("float64"),
            "floors_count": total_floors.astype("Int64"),
            "rooms_1": (rooms == 1).astype("int64"),
            "rooms_2": (rooms == 2).astype("int64"),
            "rooms_3": (rooms >= 3).astype("int64"),
            "first_floor": floor == 1,
            "last_floor": (floor == total_floors) & floor.notna() & total_floors.notna(),
            "price": price.astype("float64"),
            "source_file": raw["source_file"].values,
        }
    )

    features = features.dropna(subset=["total_meters", "floors_count", "price", "id"])

    min_area = params.get("min_area", 10.0)
    max_area = params.get("max_area", 500.0)
    min_price = params.get("min_price", 500_000)
    max_price = params.get("max_price", 1_000_000_000)
    mask = (
        features["total_meters"].between(min_area, max_area)
        & features["price"].between(min_price, max_price)
        & (features["floors_count"] >= 1)
        & (features["floors_count"] <= 200)
    )
    features = features[mask]

    features["floors_count"] = features["floors_count"].astype("int64")
    return features.reset_index(drop=True)


def collect(data_dir: Path) -> pd.DataFrame:
    """Собирает строки из всех Excel-файлов каталога и убирает дубли по id."""
    files = sorted(data_dir.glob("*.xls*"))
    if not files:
        raise FileNotFoundError(f"В каталоге '{data_dir}' нет Excel-файлов с данными")

    frames = []
    for path in files:
        logger.info("Обработка: %s", path.name)
        frame = process_workbook(path)
        logger.info("  → извлечено записей: %d", len(frame))
        if not frame.empty:
            frames.append(frame)

    if not frames:
        raise ValueError("Не удалось извлечь ни одной записи: проверьте формат выгрузок")

    result = pd.concat(frames, ignore_index=True)[RAW_COLUMNS]
    before = len(result)
    result = result.drop_duplicates(subset=["id"], keep="first")
    if before != len(result):
        logger.info("Удалено дублей по id: %d", before - len(result))
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Подготовка данных domclick")
    parser.add_argument("--data-dir", default="data", help="Каталог с выгрузками .xlsx")
    parser.add_argument("--out-dir", default="features", help="Каталог для CSV")
    parser.add_argument("--params", default="params.yaml", help="Файл параметров пайплайна")
    return parser.parse_args(argv)


def load_params(path: str) -> dict:
    """Читает секцию ``preprocess`` из params.yaml (если файл есть)."""
    params_path = Path(path)
    if not params_path.exists():
        return {}
    import yaml

    with params_path.open(encoding="utf-8") as file:
        return (yaml.safe_load(file) or {}).get("preprocess", {})


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    args = parse_args(argv)
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    params = load_params(args.params)

    raw = collect(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = out_dir / "raw_features.csv"
    raw.to_csv(raw_path, index=False, encoding="utf-8-sig")
    logger.info("Сохранено %d сырых строк: %s", len(raw), raw_path)

    train_features = build_train_features(raw, params)
    if train_features.empty:
        raise ValueError("После очистки не осталось строк — проверьте парсинг выгрузок")
    train_path = out_dir / "train_features.csv"
    train_features.to_csv(train_path, index=False, encoding="utf-8-sig")
    logger.info("Матрица признаков (%d строк): %s", len(train_features), train_path)


if __name__ == "__main__":
    main()
