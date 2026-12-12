# MLOps: сервис прогнозирования стоимости квартиры

Учебный проект по дисциплине **MLOps** (преподаватель — А. И. Лабинцев).
Задача: пройти полный цикл MLOps на одном сквозном кейсе — от дизайн-документа
до работающего сервиса с версионированием данных, трекингом экспериментов,
мониторингом, CI/CD и RAG-чатом по описаниям объявлений.

Проект развивается по веткам: каждая тема курса — отдельная ветка и отдельный
pull request в `main`. Ветки после мержа **не удаляются**.

## Содержание курса и ветки

| № | Тема семинара | Ветка | Что сделано |
|---|---------------|-------|-------------|
| 0 | Базовый сервис | `main` | Flask-сервис, Bearer-токен, форма прогноза, baseline-модель |
| 1 | Разработка дизайн-документа | `design-doc` | Заполненный дизайн-документ: цель, данные, метрики, архитектура, риски |
| 2 | Внедрение DVC | `dvc` | Пайплайн подготовки данных, версионирование датасета, локальный remote |
| 3 | Внедрение MLflow | `mlflow` | Обучение Ridge-модели, трекинг экспериментов, Model Registry, alias `champion` |
| 4 | Дашборд мониторинга, CI/CD GitHub Actions | `monitoring-ci-cd` | Метрики latency/error rate/drift, дашборд, `/metrics`, CI-пайплайн |
| 5 | Чат Haystack + Ollama | `llm-chat` | RAG-чат по описаниям объявлений, оценка качества поиска |

## Архитектура

```mermaid
flowchart LR
    subgraph Данные
        X[Выгрузки domclick .xlsx] --> P[preprocess.py]
        P --> F[features/train_features.csv]
    end
    F --> T[train.py]
    T -->|параметры, метрики, артефакты| M[(MLflow)]
    T -->|champion.pkl| S
    M -->|alias champion| S[Flask-сервис]
    S --> W[Веб-форма и API]
    S --> L[(prediction_logs.sqlite)]
    L --> D[Дашборд мониторинга]
    F -->|описания объявлений| R[(listings.db)]
    R --> H[Haystack + Ollama]
    H --> C[Чат /api/chat]
```

## Данные

Датасет — выгрузки объявлений о продаже квартир с domclick.ru, собранные
расширением Instant Data Scraper. Файлы `.xlsx` лежат в `data/` и
версионируются DVC; в git попадает только метафайл `data.dvc`.

Признаки модели:

| Признак | Описание |
|---------|----------|
| `total_meters` | Общая площадь, м² |
| `floors_count` | Этажность дома |
| `rooms_1`, `rooms_2`, `rooms_3` | Индикаторы числа комнат (`rooms_3` — три и больше) |
| `first_floor` | Первый этаж |
| `last_floor` | Последний этаж |

Целевая переменная — `price`, цена в рублях. Метрики качества: MAE, MAPE, RMSE, R².

## Быстрый старт

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

cp .env.example .env             # Windows: copy .env.example .env
# откройте .env и задайте APP_TOKEN
```

Запуск сервиса:

```bash
python service/app.py                      # модель из MODEL_NAME (.env)
python service/app.py -m baseline_const    # без обучения модели
python service/app.py --port 5500 --debug
```

Сервис откроется на <http://localhost:5500>. Веб-форма спрашивает токен доступа —
это значение `APP_TOKEN` из `.env`.

## Работа в Visual Studio Code

Всё, что делают `demo.cmd` и скрипты, собрано в задачи VS Code — настройки лежат
в каталоге `.vscode/`: интерпретатор из `.venv`, общие задачи и конфигурация отладки.

1. Открыть папку проекта: `code .` в терминале или «Файл → Открыть папку».
2. Установить рекомендованные расширения — VS Code предложит их сам из
   `.vscode/extensions.json`: Python, Python Debugger, Ruff, Markdown Mermaid.
3. Первый запуск на новой машине — задача **«1. Развернуть проект (setup)»**:
   Python 3.12, `.venv`, пакеты, данные из DVC, обучение и MLflow, векторная база,
   `ruff` и `pytest`. Занимает несколько минут.
4. Дальше — **«2. Запустить всё: сервис и MLflow»**.

Задачи вызываются через `Ctrl+Shift+P` → «Tasks: Run Task» или меню
«Терминал → Запустить задачу»:

| Задача | Что происходит |
|--------|----------------|
| 1. Развернуть проект (setup) | полная подготовка окружения и обучение модели |
| 2. Запустить всё: сервис и MLflow | Flask на 5500, MLflow UI на 5000, Ollama на 11435 |
| 3. Остановить всё | освобождает порты 5000, 5500, 11435 |
| Открыть форму прогноза (5500) | <http://127.0.0.1:5500/> |
| Открыть дашборд мониторинга (5500/dashboard) | <http://127.0.0.1:5500/dashboard> |
| Открыть MLflow UI (5000) | <http://127.0.0.1:5000/> |
| 4. Обычный трафик (дашборд) | запросы из обучающей выборки: дрейфа нет |
| 5. Дрейф данных (PSI) | запросы со сдвигом: PSI уходит из `stable` |
| 6. Проверки как в CI (ruff + pytest) | то же, что запускает GitHub Actions |
| DVC: пересобрать пайплайн (repro) | `preprocess → train`, новый run в MLflow |
| DVC: данные v1 (3 выгрузки) и переобучение | `scripts/use_data.ps1 -Version v1 -Repro` |
| DVC: данные v2 (5 выгрузок) и переобучение | `scripts/use_data.ps1 -Version v2 -Repro` |
| RAG: база описаний и векторная база | `extract_descriptions.py` без вызовов LLM |
| RAG: оценка качества поиска | HitRate@k и MRR в `reports/rag_eval.json` |

`scripts/use_data.ps1` меняет не только файлы, но и модель: после задачи про v1
или v2 сервис нужно перезапустить («3. Остановить всё» → «2. Запустить всё»),
иначе он продолжит отвечать моделью, загруженной при старте.

Отладка: `F5` → «Сервис Flask (отладка, порт 5500)». Точки останова работают
в `service/*.py`, переменные берутся из `.env` (`envFile` в `.vscode/launch.json`).

## API

`POST /api/numbers` — прогноз цены. Заголовок `Authorization: Bearer <APP_TOKEN>`.

```bash
curl -X POST http://localhost:5500/api/numbers \
  -H "Authorization: Bearer $APP_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"area": 56, "rooms": 2, "floor": 5, "total_floors": 9}'
```

```json
{"status": "success", "data": 14250000}
```

Ошибки валидации возвращают `400` и текст причины в поле `data`,
недоступная модель — `501`/`503`.

`GET /health` — проверка живости: `{"status": "ok", "model": "lin_reg"}`.

## Модели

Модель выбирается аргументом `-m` или переменной `MODEL_NAME`:

* `baseline_const` — константа 10 млн ₽, точка отсчёта для сравнения;
* `lin_reg` — обученная Ridge-модель (локальный `models/champion.pkl`, затем MLflow Registry);
* `mlflow_champion` — только MLflow Registry (алиас `champion`).

## Воспроизведение пайплайна (DVC)

Датасет и стадии подготовки живут под управлением DVC: в git попадают только
`data.dvc`, `dvc.yaml` и `dvc.lock`, сами выгрузки и признаки — в кэш DVC.

```bash
dvc pull                 # получить версию данных из remote
dvc repro                # пересчитать стадии, у которых изменились входы
dvc status               # что устарело
dvc remote list          # настроенные хранилища
```

Разовые команды без DVC:

```bash
python preprocess.py                 # data/ -> features/
python preprocess.py --data-dir data --out-dir features
```

Параметры очистки данных (диапазоны площади, цены, этажности) вынесены в
`params.yaml` — меняются без правки кода и фиксируются в `dvc.lock`.

### Хранилище DVC (remote)

Remote `storage` — каталог **за пределами папки проекта**: `dvcstore/` рядом
с ней. В `.dvc/config` путь записан относительно самой папки `.dvc`
(`../../dvcstore`), поэтому он работает на любом компьютере, где проект и
хранилище лежат рядом:

```text
Desktop/
├── tyulyaev_mlops/      # проект (git)
└── dvcstore/            # remote DVC: все версии данных и артефактов
```

```bash
dvc remote add -d storage ../dvcstore      # так remote был создан (путь от корня проекта)
dvc remote list                            # показывает абсолютный путь к хранилищу
dvc push                                   # отправить данные текущей версии в хранилище
dvc pull                                   # получить их из хранилища
dvc status --cloud                         # совпадает ли кэш с хранилищем
```

Если хранилище лежит в другом месте, путь переопределяется только на своей
машине, без правки репозитория: `dvc remote modify --local storage url D:\dvcstore`.
Для командной работы тем же способом подключается S3/MinIO:
`dvc remote modify storage url s3://bucket/path`.

### Версии данных

Чтобы отработать `dvc push` / `dvc pull` на разных наборах, датасет собран
в две версии; каждая помечена git-тегом и лежит в хранилище:

| Тег | Выгрузки `data/*.xlsx` | Объектов после очистки | Test MAE, ₽ | Test MAPE | R² |
|-----|------------------------|-----------------------:|------------:|----------:|----:|
| `data-v1` | domclick (2), (3), (20) | 58 | 6 543 189 | 20,7 % | 0,36 |
| `data-v2` | + domclick (21), (22) | 78 | 3 803 527 | 15,8 % | 0,62 |

Как версия создаётся:

```bash
dvc add data             # пересчитать md5 каталога -> data.dvc
dvc push                 # отправить новые файлы в хранилище (одинаковые не дублируются)
dvc repro                # переобучить модель; запуск попадёт в MLflow с тегом data_version
git add data.dvc dvc.lock && git commit -m "Данные vN" && git tag -a data-vN -m "..."
```

Как переключиться между версиями:

```bash
git checkout data-v1 -- data.dvc    # взять описание версии v1 из git
dvc checkout data.dvc               # развернуть её в data/ из локального кэша
dvc pull data.dvc                   # ...или скачать из хранилища, если кэш пуст
git checkout HEAD -- data.dvc       # вернуться к текущей версии (v2)
dvc checkout data.dvc
```

Проверено с пустым кэшем (`.dvc/cache` удалён): `dvc pull` для v1 скачал
3 выгрузки, для v2 — только две недостающие; DVC хранит одинаковые файлы
один раз.

## Эксперименты и реестр моделей (MLflow)

Обучение запускается одной командой и всё логирует в MLflow — локальную
SQLite-базу `mlflow.db` по умолчанию (`MLFLOW_TRACKING_URI` в `.env`):

```bash
python train.py                 # обучение + регистрация чемпиона
dvc repro train                 # то же, но с кешированием входов в DVC
mlflow ui --backend-store-uri sqlite:///mlflow.db   # веб-интерфейс
```

Что попадает в run:

* параметры (`model`, `alpha`, `test_size`, `random_state`, `log_target`, размеры выборок);
* метрики train/test (MAE, MAPE, RMSE, R²), K-Fold CV, сравнение с baseline;
* теги `git_commit` и `data_version` — модель связана с кодом и версией датасета;
* артефакты: коэффициенты, тестовые предсказания, `metrics.json`,
  эталонное распределение признаков `reference_stats.json`;
* модель в Model Registry `HousePriceRidge` с алиасом **`champion`**.

Сервис берёт модель по алиасу ( `MODEL_NAME=mlflow_champion` ) или из
локального `models/champion.pkl`, который сохраняет `train.py`, — поэтому
запуск не зависит от работающего MLflow-сервера. Откат версии — переключение
алиаса `champion` в реестре, без пересборки и перезапуска сервиса.

## Мониторинг сервиса

Ветка `monitoring-ci-cd` добавляет в сервис три источника наблюдаемости —
все они живут в памяти процесса и в локальном SQLite, без внешней инфраструктуры:

| Маршрут | Что отдаёт |
|---------|------------|
| `GET /dashboard` | HTML-дашборд: запросы, доля 5xx, перцентили задержки, PSI по признакам, последние прогнозы (обновление каждые 5 с) |
| `GET /api/monitoring` | тот же снимок в JSON — источник данных для дашборда и внешних агентов |
| `GET /metrics` | метрики в текстовом формате Prometheus |

Что измеряется:

* **Задержка** — p50/p95/p99, средняя и максимум по последним 1000 запросам
  (`before_request`/`after_request` в `service/app.py`);
* **Ошибки** — доля ответов 5xx; ошибки валидации (400) в неё не попадают;
* **Расход** — каждый прогноз пишется в `features/prediction_logs.db`:
  площадь, комнаты, этаж, цена, длительность обработки, модель;
* **Дрейф данных** — PSI признаков запросов против распределения обучающей
  выборки из `reports/reference_stats.json` (его сохраняет `train.py`).
  Пороги: PSI < 0.1 — стабильно, 0.1–0.25 — умеренный сдвиг, > 0.25 — модель
  пора переобучать.

```bash
python train.py                      # создаст reports/reference_stats.json
python service/app.py -m lin_reg     # http://127.0.0.1:5500/dashboard
curl http://127.0.0.1:5500/metrics   # или scrape_configs в Prometheus
```

Пути настраиваются в `.env`: `PREDICTION_LOG_PATH` и `REFERENCE_STATS_PATH`.

## CI/CD (GitHub Actions)

`.github/workflows/ci.yml` запускается на каждый push в `main` и на каждый
pull request в `main` и состоит из двух job'ов:

1. **lint** — `ruff check .` (стиль и порядок импортов);
2. **test** — `pytest` на Python 3.12 и smoke-проверка: сервис импортируется,
   `/health`, `/dashboard` и `/metrics` отвечают 200.

Тяжёлых зависимостей вроде Ollama в CI нет: тесты RAG-чата работают на
подставных моделях, поэтому прогон занимает меньше минуты. Кэш pip включён,
параллельные запуски одной ветки отменяются (`concurrency`).

## RAG-чат по описаниям объявлений (Haystack + Ollama)

Ветка `llm-chat` добавляет ассистента, который отвечает про конкретные квартиры
из выгрузок domclick: ищет похожие объявления векторным поиском и формулирует
ответ по их текстам. Внешних API нет — всё работает на локальной Ollama.
Эмбеддинги считаются заранее, при подготовке базы, поэтому первый вопрос не
ждёт векторизации всех объявлений.

```
data/*.xlsx ──extract_descriptions.py──▶ features/listings.db
                                         ├─ listing_descriptions   (тексты и метаданные)
                                         ├─ listing_embeddings     (векторы, sqlite-vec)
                                         ├─ listing_embedding_state (хеши: что уже векторизовано)
                                         └─ vector_index_meta       (модель и размерность)

вопрос ──Haystack Pipeline──▶ OllamaTextEmbedder (nomic-embed-text)
                          ──▶ SqliteVecRetriever (KNN по sqlite-vec, top-K)
                          ──▶ OllamaChatGenerator (qwen3) ──▶ /api/chat
```

Порядок запуска:

```bash
ollama pull nomic-embed-text
ollama pull qwen3:8b
python extract_descriptions.py        # xlsx -> тексты + векторы в features/listings.db
python service/app.py -m lin_reg      # чат на http://127.0.0.1:5500/
```

`extract_descriptions.py` разбирает выгрузки Instant Data Scraper: находит
колонку со ссылками (`/card/...__<id>`), колонку с описанием (самая длинная
текстовая), вытаскивает комнаты, площадь, этаж, адрес, метро и цену регулярками.
Повторные карточки схлопываются по id, побеждает самое полное описание;
запись идёт через `INSERT … ON CONFLICT(id) DO UPDATE`, поэтому повторный
запуск безопасен.

Затем каждое объявление («Адрес: … Метро: … Комнат: … Площадь: … Этаж: … Цена: …
плюс текст описания») векторизуется моделью `nomic-embed-text` через Haystack
`OllamaDocumentEmbedder` и попадает в виртуальную таблицу `vec0` расширения
[sqlite-vec](https://github.com/asg017/sqlite-vec) с косинусным расстоянием
(768 чисел на объявление). Векторная база — тот же файл SQLite, отдельного
сервера не нужно. В таблице `listing_embedding_state` лежит хеш текста каждого
объявления: повторный запуск векторизует только новые и изменённые карточки
(80 объявлений ≈ 1,5 минуты на процессоре, без изменений — 1,5 секунды), а при
смене модели эмбеддингов индекс пересобирается целиком. Флаг `--no-embed`
сохраняет только тексты — так setup идёт дальше, если Ollama недоступна.

`POST /api/chat` (тот же Bearer-токен, что и у прогноза):

```bash
curl -X POST http://127.0.0.1:5500/api/chat \
  -H "Authorization: Bearer $APP_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "Есть двухкомнатная у метро Парк культуры?"}'
```

Ответ: `answer`, список найденных `documents` (с ценой, адресом, ссылкой и
оценкой близости), `latency_ms` и имя модели. Поиск — это Haystack-пайплайн
`OllamaTextEmbedder` → собственный компонент `SqliteVecRetriever`: на вопрос
считается один эмбеддинг, sqlite-vec отдаёт top-K объявлений по KNN-запросу.
Индекс в памяти не строится, поэтому поиск занимает десятки миллисекунд, а
ответ ограничен работой самой LLM (на CPU около 35 с для `qwen3:1.7b`).
Если Ollama не запущена, модели не скачаны или индекс не построен, сервис
отвечает 503 с подсказкой, а прогноз цен продолжает работать.

### Оценка качества поиска

`scripts/evaluate_rag.py` строит размеченный набор прямо из базы: каждое
объявление превращается в вопрос, а релевантными считаются объявления с тем же
метро и тем же числом комнат. Считаются три метрики:

* **HitRate@k** — доля вопросов, где релевантное объявление попало в top-k;
* **MRR** — средний обратный ранг первого релевантного объявления;
* **Constraint compliance** — доля выданных объявлений, удовлетворяющих
  ограничениям вопроса (метро, комнаты, цена с запасом 30%).

```bash
python scripts/evaluate_rag.py --top-k 5 --limit 50 --verbose
# → reports/rag_eval.json, код возврата 0
```

Скрипт отвечает 2, если Ollama недоступна, и 1, если в базе нет метро/комнат, —
так его можно ставить в CI и ночные прогоны.

## Проверки

```bash
ruff check .
pytest
```

## Структура репозитория

```
service/          Flask-сервис: маршруты, конфигурация, модели, шаблоны, RAG-чат
scripts/          Служебные скрипты: оценка качества RAG-поиска
tests/            pytest-тесты сервиса, обучения, мониторинга и RAG
data/             исходные выгрузки (под управлением DVC)
features/         подготовленные признаки и SQLite для RAG
models/           сохранённые модели-чемпионы
reports/          метрики, предикции, отчёты, качество RAG
```

## Лицензия

MIT — см. [LICENSE](LICENSE).
