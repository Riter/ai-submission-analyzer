# ai-submission-analyzer

> Выполнил студент 102 группы Иванов Илья

Система онлайн-школы: приём сдач лабораторных, валидация и анализ (сходство, обратная связь по рубрике).

## Отчёты

| ЛР | Тема | Отчёт |
|----|------|-------|
| 1 | Приём работ и расширяемые анализаторы | [docs/reports/lab-1.md](docs/reports/lab-1.md) |
| 2 | Анализ сходства и оценка качества | [docs/reports/lab-2.md](docs/reports/lab-2.md) |
| 3 | Конкурентная обработка и состояние системы | [docs/reports/lab-3.md](docs/reports/lab-3.md) |
| 4 | Надёжность, ручной разбор и релиз | [docs/reports/lab-4.md](docs/reports/lab-4.md) |

## Установка

Требуется Python ≥ 3.11 (разработка ведётся на 3.13). Все зависимости объявлены в `pyproject.toml`,

**venv:**

```bash
git clone git@github.com:Riter/ai-submission-analyzer.git
cd ai-submission-analyzer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip      # нужен pip ≥ 21.3 для установки по pyproject.toml
pip install -e ".[dev]"
```

**conda (альтернатива):**

```bash
conda create -n python-lab python=3.13
conda activate python-lab
pip install -e ".[dev]"
```


## Ограниченный исполнитель (ЛР 3, этап А)

Внутри запущенного event loop создайте `AnalysisExecutor(service, ExecutionSettings())`,
где `service` — существующий `AnalysisService` с реестром. Передайте принятую сдачу в
`submit(submission, analyzer_id)`. По возвращённому `job_id` доступны `get`, `cancel`,
`await wait(job_id)` и `report`. Закройте исполнитель через `await shutdown()` в `finally`.

Лимиты по умолчанию — три активные задачи и 20 ожидающих, тайм-аут — 30 секунд с момента старта.
Задачи и отчёты хранятся в памяти экземпляра исполнителя. Запуск и отмена проверяются через pytest:

```bash
python -m pytest -q tests/test_executor.py
python scripts/benchmark_executor.py --seed 42 --repeats 3
```

## Локальный HTTP-сервис (ЛР 3, этап Б)

Установите зависимости через `python -m pip install -e ".[dev]"`. Создайте локальный
файл токенов и синтетическую сдачу из учебного корпуса:

```bash
mkdir -p out
python - <<'PYDEMO'
import json
import secrets
from pathlib import Path

with Path("datasets/lab2/submissions.jsonl").open() as source:
    submission = json.loads(next(source))
student, teacher = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
Path("out/submission.json").write_text(json.dumps(submission))
Path("out/auth.json").write_text(json.dumps({
    student: {"role": "student", "id": submission["student_id"]},
    teacher: {"role": "teacher", "id": "demo-teacher", "assignment_ids": [submission["assignment_id"]]},
}))
PYDEMO
python -m uvicorn submission_analyzer.api:create_app --factory --host 127.0.0.1
```

В другом терминале выполните запросы:

```bash
student_token=$(python -c 'import json; print(next(iter(json.load(open("out/auth.json")))))')
submission_id=$(python -c 'import json; print(json.load(open("out/submission.json"))["submission_id"])')
curl -fsS http://127.0.0.1:8000/submissions -H "Authorization: Bearer $student_token" \
  -H 'Content-Type: application/json' --data-binary @out/submission.json
curl -fsS "http://127.0.0.1:8000/submissions/$submission_id/analysis" \
  -H "Authorization: Bearer $student_token" -H 'Idempotency-Key: demo-1' \
  -H 'Content-Type: application/json' -d '{"analyzer_id":"threshold:jaccard"}'
```

Возьмите `job_id` из ответа и посмотрите `GET /jobs/{id}` с тем же заголовком авторизации.
Когда задача получит статус `succeeded`, остановите Uvicorn и запустите его снова той же
командой. Готовый отчёт доступен в прежней БД:

```bash
curl -fsS "http://127.0.0.1:8000/submissions/$submission_id/reports" \
  -H "Authorization: Bearer $student_token"
```

При одной сдаче результат сравнения будет неопределённым. Для сравнения добавьте сдачу другого
синтетического студента по тому же заданию с его собственным токеном. Активную задачу можно
отменить через `POST /jobs/{id}/cancel`. Управляемая демонстрация отмены во время анализа —
`python -m pytest -q tests/test_api.py -k cancel_full_queue`.

Для режима `classifier:logistic_regression` зарегистрируйте эксперимент локально, задайте
`SUBMISSION_MLFLOW_RUN` из поля `mlflow.run_id` результата и перезапустите Uvicorn:

```bash
submission-analyzer experiment --corpus datasets/lab2 --config configs/default.toml --mlflow mlruns --out out/experiment.json
export SUBMISSION_MLFLOW_RUN=$(python -c 'import json; print(json.load(open("out/experiment.json"))["mlflow"]["run_id"])')
```

| Переменная | Значение по умолчанию |
|---|---|
| `SUBMISSION_DB` | `out/api.sqlite3` |
| `SUBMISSION_AUTH` | `out/auth.json` |
| `SUBMISSION_CORPUS` | `datasets/lab2` |
| `SUBMISSION_CONFIG` | `configs/default.toml` |
| `SUBMISSION_MLFLOW` | `mlruns` |
| `SUBMISSION_MLFLOW_RUN` | По умолчанию используется baseline по запросу |

Для просмотра MLflow run запустите `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`
на порту 5000. Запускайте сервис с одним процессом Uvicorn. Токены из примера генерируются
локально для учебной демонстрации, файлы в `out/` игнорируются Git.

## Отказы и диагностика (ЛР 4, этап А)

Временный сбой повторяется внутри исходной задачи, по умолчанию допускаются три выполнения.
После исчерпания попыток модели сервис использует локальный baseline или публикует отметку
`manual_review`. Причина видна в `processing_error`, фактический анализатор — в `analyzer_id`.
Ожидающую повтора задачу можно отменить. Состояние ожидания отображается как `pending`
с заполненным `available_at`.

| Переменная | По умолчанию |
|---|---:|
| `SUBMISSION_MAX_ATTEMPTS` | 3 |
| `SUBMISSION_BACKOFF_SECONDS` | 0,25 с |
| `SUBMISSION_MODEL_MAX_AGE_DAYS` | 90 дней |
| `SUBMISSION_MODEL_MAX_INPUT_BYTES` | 65 536 байт |

Структурированные события выполнения выводятся в stderr. Для сводки и демонстрации
двух окон сбоя используйте:

```bash
submission-analyzer diagnostics --db out/api.sqlite3
python -m pytest -q tests/test_reliability.py -k process_crash
python scripts/benchmark_reliability.py
```

## Релиз 1.0 через Docker Compose (ЛР 4, этап Б)

Из корня репозитория с запущенным Docker Desktop:

```bash
python3 scripts/demo_release.py prepare --directory out/compose-demo
export SUBMISSION_AUTH_FILE=./out/compose-demo/auth.json
docker compose build api
docker compose up -d --wait --pull never --no-build api
python3 scripts/demo_release.py run --directory out/compose-demo
docker compose up -d --wait --pull never --no-build --force-recreate api
python3 scripts/demo_release.py verify --directory out/compose-demo
```

`prepare` создаёт локальные учебные токены и оставляет существующий файл нетронутым.
`run` отправляет две синтетические сдачи, ждёт отчёта, записывает два решения
преподавателя и читает последнее пояснение от имени студента. `verify` повторяет чтение
после пересоздания API. Запуск использует собранный образ.
Для сборки образа с нуля нужен доступ к реестрам образов и PyPI. `docker compose down`
останавливает сервисы, сохраняя именованные тома.

### Проверка baseline без внешней сети

В отдельном Compose-проекте добавьте файл `compose.offline.yaml` и выведите запросы
внутрь контейнера. Если основной проект уже использует порт 8000, остановите его
перед проверкой. Используйте тот же файл токенов:

```bash
docker compose -p offline-demo -f compose.yaml -f compose.offline.yaml up -d --wait --pull never --no-build api
docker compose -p offline-demo -f compose.yaml -f compose.offline.yaml exec -T api \
  sh -ec 'mkdir -p /data/demo; ln -sf /run/secrets/auth.json /data/demo/auth.json; python scripts/demo_release.py run --directory /data/demo'
docker compose -p offline-demo -f compose.yaml -f compose.offline.yaml up -d --wait --pull never --no-build --force-recreate api
docker compose -p offline-demo -f compose.yaml -f compose.offline.yaml exec -T api \
  python scripts/demo_release.py verify --directory /data/demo
```

### Локальная модель и MLflow

После сборки образа используйте свежий MLflow-том для создания release-bundle:

```bash
mkdir -p out/release
docker compose run --rm --no-deps -v "$PWD/out/release:/release" api \
  python scripts/release_model.py --output /release
export SUBMISSION_MLFLOW_RUN=$(python3 -c 'import json; print(json.load(open("out/release/release-manifest.json"))["run_id"])')
docker compose --profile ml up -d --wait --pull never --no-build
python3 scripts/demo_release.py run --directory out/compose-demo --analyzer classifier:logistic_regression
```

UI MLflow открывается на `http://127.0.0.1:5000`. В `out/release` находятся архив
выбранного run и манифест с идентификаторами, хешами и попарной регрессией на `eval`.
Для запуска с проверенным артефактом из репозитория сравните SHA-256 архива с
`archive_sha256` в манифесте и распакуйте его в пустой MLflow-том:

```bash
shasum -a 256 release/mlflow-release-1.0.tar.gz
docker compose run --rm --no-deps -v "$PWD/release:/release:ro" api \
  sh -ec 'test ! -e /mlflow/release-1.0/mlflow.db; mkdir -p /mlflow/release-1.0; tar -xzf /release/mlflow-release-1.0.tar.gz -C /mlflow/release-1.0'
```

Затем задайте `SUBMISSION_MLFLOW_RUN` из `docs/release-manifest.json` и запустите ML-профиль.
Идентификаторы и хеши проверенного релизного run зафиксированы в [манифесте](docs/release-manifest.json).
Повторное обучение на тех же данных выдаёт новый run с собственным манифестом.
Политика устаревания артефактов и fallback действует для обоих способов установки.

## Данные

Датасет синтетический и генерируется детерминированно (seed=42):

```bash
python scripts/generate_lab1_data.py      # → datasets/lab1/
```

| Файл | Содержимое |
|------|-----------|
| `datasets/lab1/assignments.json` | 3 задания с разрешённым шаблоном кода |
| `datasets/lab1/submissions.jsonl` | 12 корректных сдач + дубликат + конфликт идентификатора |
| `datasets/lab1/invalid_submissions.jsonl` | по строке на каждый тип ошибки + 1 корректная строка в конце |

Корпус для анализа сходства (ЛР 2) генерируется так же детерминированно:

```bash
python scripts/generate_lab2_data.py      # → datasets/lab2/
```

| Файл | Содержимое |
|------|-----------|
| `datasets/lab2/assignments.json` | 4 задания с разрешённым шаблоном |
| `datasets/lab2/submissions.jsonl` | 48 сдач: оригиналы, копии, переформатированные, переименованные и изменённые (`modified`) варианты, шаблон, SyntaxError, повторные версии |
| `datasets/lab2/provenance.jsonl` | происхождение каждой сдачи: `family_id`, `origin`, `derived_from` |
| `datasets/lab2/pairs.jsonl` | 110 размеченных пар: `derivation_relation`, `template_only`, `split` |
| `datasets/lab2/split.json` | сторона `tune` / `eval` каждого семейства и сдачи |

Формат записей, коды ошибок, формат manifest и корпуса — в [`docs/data_contract.md`](docs/data_contract.md).

## Запуск

```bash
# импорт: JSON-отчёт {accepted, duplicate, errors, counts} в stdout
submission-analyzer import datasets/lab1/submissions.jsonl \
    --assignments datasets/lab1/assignments.json \
    --config configs/default.toml \
    --manifest out/manifest.json

# импорт файла с ошибками: неверные строки попадают в errors с номером строки, импорт не прерывается
submission-analyzer import datasets/lab1/invalid_submissions.jsonl --assignments datasets/lab1/assignments.json

# детерминированный baseline для режима из конфигурации (ml | llm)
submission-analyzer baseline datasets/lab1/submissions.jsonl --config configs/default.toml

# анализ: импорт + все анализаторы из [analyzers].enabled → AnalysisReport на каждую пару (сдача, анализатор)
submission-analyzer analyze datasets/lab1/submissions.jsonl \
    --assignments datasets/lab1/assignments.json \
    --config configs/default.toml

# сходство (ЛР 2): потоковое чтение -> признаки tokenize -> пары одного задания разных студентов
submission-analyzer similarity datasets/lab2/submissions.jsonl \
    --assignments datasets/lab2/assignments.json --config configs/default.toml \
    [--method jaccard|tfidf] [--split datasets/lab2/split.json] [--submission sub-0001 --top-k 5] \
    [--threshold 0.59]

# эксперимент (ЛР 2, этап Б): пороги и классификатор review_required обучаются на tune, оцениваются на eval
submission-analyzer experiment --corpus datasets/lab2 --config configs/default.toml \
    --mlflow mlruns --out out/experiment.json
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # просмотр run: params, метрики, артефакты, модель

python scripts/run_seed_sweep.py          # разброс метрик по seed корпуса (нестабильность на малом наборе)
python scripts/profile_similarity.py      # wall time и peak memory на 100/1000/5000 записей
```

`--method tfidf` требует `--split`: векторизатор обучается только на стороне `tune`. Без `--submission`
печатаются все пары (`pairs`) и отдельно версии одного студента (`same_student_pairs`); с `--submission` —
top-k кандидатов без самой работы и без сдач других заданий. `--threshold` (например, порог из эксперимента)
добавляет `review_required` и строит evidence только для отмеченных пар. Score — сигнал для ручного разбора,
а не вердикт.

### Защита: преподаватель добавляет новый шаблон

1. Дописать строки в `allowed_template` нужного задания в `datasets/lab2/assignments.json`.
2. `submission-analyzer similarity ... --submission <id>`: строки нового шаблона уходят из `evidence` и из score,
   растёт число шаблонных n-грамм, пояснение говорит, что шаблон разрешён.
3. `submission-analyzer experiment --corpus datasets/lab2 --mlflow mlruns`: в новом run другой
   `sha256:assignments.json` — по нему отчёты со старым и новым шаблоном различаются; сравнить метрики и
   `template_only_max` двух run в `mlflow ui`. Проверка — `tests/test_template_change.py`.

### Анализаторы

| id | Что делает |
|----|-----------|
| `length` | число непустых строк текста и кода; пояснение в `rubric_feedback`, `score=null` |
| `template` | точные строки разрешённого шаблона в коде → `similarity` + evidence; совпадение с шаблоном разрешено |
| `requirements` | локальная проверка требований задания по маркерам (имена функций, литералы) |
| `token_similarity` | наибольший Jaccard по токенным 3-граммам с работой другого студента того же задания; шаблон не учитывается |
| `model_stub` | заглушка модели: `InputPreparer → ModelClient → FeedbackFormatter`, тот же контракт отчёта |

Набор анализаторов задаётся в конфигурации, каждый отчёт содержит `analyzer_id`, `analyzer_version`
и `config_hash`. Формат отчёта — в [`docs/data_contract.md`](docs/data_contract.md).

### Как добавить свой анализатор

Наследоваться ни от чего не нужно — достаточно соблюсти протокол `Analyzer`
и зарегистрировать фабрику; `AnalysisService` при этом не меняется:

```python
from submission_analyzer.analyzers import build_report
from submission_analyzer.analysis.registry import default_registry

class MyAnalyzer:
    analyzer_id = "my"
    analyzer_version = "1.0.0"

    def analyze(self, submission, context):
        return build_report(self, submission, context, rubric_feedback=())

registry = default_registry()
registry.register("my", lambda config: MyAnalyzer())
# и добавить "my" в [analyzers].enabled
```

Вместо `submission-analyzer` можно использовать `python -m submission_analyzer`.
Код возврата: `0` — команда выполнена (даже если часть строк отклонена), `2` — не читается файл, неверная
конфигурация или аргументы.

Валидацию можно вызвать и напрямую из Python, без CLI:

```python
from submission_analyzer.ingestion.service import IngestionService
from submission_analyzer.storage.repository import InMemorySubmissionRepository

service = IngestionService(InMemorySubmissionRepository())
outcome = service.submit({...})   # IngestOutcome или SchemaError / ConflictError
```

## Проверка

```bash
pytest -q
python scripts/measure_index_memory.py    # память индекса признаков (ЛР 2)
python scripts/run_seed_sweep.py          # стабильность метрик эксперимента
```

## Структура

```
src/submission_analyzer/
  cli.py, __main__.py   CLI (тонкий адаптер: читает файлы, печатает JSON)
  core/                 доменные типы и общие утилиты — ни от чего в пакете не зависят
    models.py             Submission, AIDeclaration, Assignment (frozen dataclasses)
    errors.py             FormatError / SchemaError / ConflictError с деталями code, field, message
    reports.py            AnalysisReport, RubricFeedback, Evidence
    config.py             ProcessingConfig, режим ml | llm, анализаторы, [similarity], [experiment], config_hash
    corpus.py             происхождение примеров, размеченные пары, split, проверка утечки семейств
    hashing.py            content_hash, file_sha256
    textutils.py          source_lines, count_nonempty_lines
  ingestion/            приём сдач
    validation.py         parse_record, validate_record
    service.py            IngestionService: submit, import_numbered → ImportReport
    manifest.py           manifest корпуса
  storage/
    repository.py         SubmissionRepository (Protocol) + in-memory реализация
  adapters/             работа с файлами
    sources.py            JsonlFileSource / InMemorySource (контекстные менеджеры)
    loaders.py            чтение assignments.json и метаданных корпуса (provenance, pairs, split)
    corpus.py             загрузка каталога корпуса в индекс признаков + хеши файлов
    tracking.py           MLflow: params, метрики, артефакты разбиения, модель (SQLite в mlruns/)
  analyzers/            протокол Analyzer + length, template, requirements, token_similarity, model_stub
  similarity/           сходство кода (ЛР 2)
    features.py           токены tokenize -> n-граммы, шаблонные n-граммы отдельно
    methods.py            SimilarityMethod: Jaccard, TF-IDF + cosine (fit только на tune)
    pairs.py              кандидаты, PairResult с evidence, top-k
    pair_features.py      признаки пары для ML-классификатора (схема pair-1)
    index.py, pipeline.py индекс признаков и ленивый конвейер read -> validate -> features
  evaluation/           оценка сигнала review_required (ЛР 2, этап Б)
    dataset.py            размеченные пары + признаки; методы обучаются только на tune
    metrics.py            матрица ошибок, precision / recall / F1, доля неопределённых
    threshold.py          пороговый baseline (порог с лучшим F1 на tune)
    classifier.py         логистическая регрессия на признаках pair-1, проверка ответа модели, fallback
    experiment.py         сравнение детекторов на одном split, список ошибок
  analysis/             запуск анализаторов
    registry.py           реестр фабрик анализаторов
    service.py            AnalysisService: запуск по реестру, изоляция ошибок
    baseline.py           детерминированный baseline для обоих режимов
```

Зависимости направлены к `core`, циклов нет: `storage` → `core`; `ingestion` → `core`, `storage`;
`similarity` → `core`, `ingestion`; `evaluation` → `core`, `similarity`; `analyzers` → `core`, `similarity`;
`analysis` → `analyzers`, `core`; `adapters` (файлы, MLflow) → доменные пакеты; `cli` собирает всё вместе.
Файлы, stdin и MLflow трогают только `adapters`, `cli` и `core.config.load_config`; доменные пакеты
(`core`, `ingestion`, `storage`, `similarity`, `evaluation`, `analyzers`, `analysis`) работают с уже прочитанными
данными.

## Документы
- [`docs/data_contract.md`](docs/data_contract.md) — формат данных, коды ошибок, manifest, AnalysisReport
- [`AI_USAGE.md`](AI_USAGE.md) — использование ИИ при разработке
