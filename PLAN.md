# Taskflow — план реализации

Сервис планирования и автоматического выполнения задач с зависимостями (DAG), ретраями и прогнозом времени завершения. Упрощённый аналог Airflow/Celery. Это учебный проект: главное в нём — осмысленный выбор структур данных и алгоритмов, который можно объяснить и подтвердить замерами. CRUD-приложение с планировщиком «сбоку» — провал.

Этот файл — главный источник требований. Если что-то здесь противоречит твоим привычкам, прав этот файл. Если что-то неясно или кажется ошибкой, спроси, а не додумывай.

---

## 0. Режим работы

- **Я учусь.** Моя цель — глубоко понять код, а не просто получить работающий проект. Поэтому:
  - Работай **строго по этапам** (раздел 6). В конце каждого этапа остановись, покажи, что сделано, как проверить, и жди моего «продолжай». Не начинай следующий этап сам.
  - Перед реализацией нетривиального модуля (scheduler, dag, coordinator, forecast, cron) коротко опиши план: структуры данных, сложность операций, альтернативы и почему выбрана эта. Затем пиши код.
  - В коде комментируй **почему**, а не **что**. Особенно — неочевидные решения (lazy deletion, порядок `clear()` у Event и т.п.).
  - Если я прошу «объясни» — объясняй, не переписывая код.
- **Тесты вместе с кодом**, а не в конце. Модуль без тестов не считается готовым.
- **Маленькие коммиты** — по правилам ниже («Git и история разработки»).
- **Не добавляй зависимости** сверх списка в разделе 2 без согласования.
- **Не делай** того, что в разделе 9 («Чего не делать»).

### Git и история разработки

Цель — по истории коммитов должно быть видно, что проект разрабатывался постепенно.

- Этап 1 начинается с `git init` и первого коммита (`chore: init project skeleton`).
- Один коммит = одна логическая мелкая фича (обычно 20–200 строк). Пункт чек-листа разбивается на несколько коммитов, если в нём несколько независимых шагов (например, scheduler: heap + schedule → cancel/lazy deletion → compaction → main loop).
- Тесты фичи — в том же коммите, что и код.
- Каждый коммит проходит `ruff`, `mypy`, `pytest`.
- Формат сообщения: `<модуль>: <глагол в повелительном наклонении>` на английском, например `scheduler: add lazy deletion and compaction`. Префиксы для не-фич: `chore:`, `docs:`, `test:`, `refactor:`, `ci:`.
- **Ветки для больших фич.** Большая фича (нетривиальный модуль: scheduler, dag, coordinator, executor, cron, forecast, storage, api, notify, workers) делается в отдельной ветке от `main`: `feature/<модуль>`, например `feature/scheduler`. Мелкие правки (конфиги, README, опечатки) можно коммитить прямо в `main`.
- Когда фича готова (все коммиты зелёные), ветка мержится в `main` через `git merge --no-ff feature/<модуль>`. Так в истории остаётся merge-коммит, а коммиты фичи видны по отдельности. После мержа ветку можно удалить.
- Не использовать squash, amend и rebase для уже сделанных коммитов; не делать коммитов «wip», «fix».
- В отчёте в конце этапа — список коммитов этапа (`git log --oneline`).

---

## 1. Что делает сервис

Пример сценария (он же демо):

1. Каждый день в 09:00 задача `fetch_rates` скачивает данные.
2. После неё параллельно запускаются `compute_stats` и `build_report`.
3. Когда обе закончились, `send_summary` шлёт сводку в Telegram.
4. Если `fetch_rates` упала — до 3 повторов с растущей паузой. Не помогло — зависимые задачи получают статус SKIPPED, приходит алерт.
5. У пайплайна дедлайн 09:30. Если по ходу прогона прогноз завершения уезжает за дедлайн — приходит алерт с отставанием и названием задачи-узкого места.

Входит в проект:
- регистрация задач через REST API: разовые, по интервалу, по cron;
- зависимости (DAG) с проверкой циклов;
- выполнение с ограничением параллелизма, таймаутами, ретраями;
- история запусков в БД, восстановление после перезапуска;
- **кастомная фича:** прогноз времени завершения пайплайна (оценка длительностей + критический путь) и SLA-алерты;
- уведомления в Telegram, визуализация графа (Mermaid);
- опционально: воркеры в отдельных процессах через PostgreSQL.

Не входит: веб-интерфейс с авторизацией, выполнение произвольного кода/shell от пользователя, многопользовательский режим.

---

## 2. Стек

- Python 3.12+
- `uv` для зависимостей и окружения
- FastAPI + uvicorn
- pydantic v2, pydantic-settings
- aiosqlite (основное хранилище); asyncpg — только на этапе 6
- httpx (асинхронные HTTP-запросы в обработчиках)
- pandas — только внутри обработчика `csv_stats`
- Тесты: pytest, pytest-asyncio, pytest-cov, hypothesis
- Качество: ruff (линт + формат), mypy (`--strict` для `src/taskflow/core/`), import-linter
- Для сверки в тестах: croniter (только dev-зависимость, в рантайме cron парсим сами)
- Бенчмарки: matplotlib (dev)

---

## 3. Архитектура

### 3.1. Компоненты

| Компонент | Отвечает за | Не отвечает за |
|---|---|---|
| API (FastAPI) | HTTP, валидацию входа, перевод исключений ядра в коды | Логику |
| Registry | Определения задач, граф зависимостей, проверку циклов | Время и запуск |
| Scheduler | Только: что и когда запускать следующим | Как выполнять |
| Coordinator | Прогоны пайплайнов: кого разблокировать, кого пропустить, ретраи | Таймеры |
| Executor | Выполнение: параллелизм, таймауты, классификация ошибок | Решение о ретрае |
| Forecaster | Оценка длительностей, критический путь, SLA-автомат | Выполнение |
| EventBus | Доставка событий подписчикам | — |
| Storage | Сохранение задач и истории | Бизнес-логику |
| Notifier | Отправку сообщений | Решение, когда слать |

### 3.2. Жёсткие правила

1. **`core/` не импортирует ничего** из `api/`, `storage/`, `notify/`, `handlers/`, `worker/`. Проверяется import-linter в CI.
2. Ядро работает с внешним миром только через `Protocol`-интерфейсы в `core/ports.py`: `Clock`, `RunRepository`, `Notifier`. Реализации подставляются в `main.py` (инверсия зависимостей).
3. **Время, случайность и хранилище внедряются** через конструктор. Никаких `time.time()`, `random.random()`, глобальных соединений внутри ядра. Это нужно, чтобы тесты шли мгновенно и детерминированно.
4. Notifier и Forecaster **подписываются на EventBus**; ядро не вызывает их напрямую (паттерн «наблюдатель»). Падение Telegram не должно влиять на планировщик.
5. Внутри ядра время — `float`. В API — ISO 8601 с часовым поясом. Конвертация только на границе.

### 3.3. Поток одного запуска

1. Scheduler просыпается: у вершины кучи наступило время → вызывает `on_due(key)`.
2. Coordinator создаёт PipelineRun и TaskRun корня, отдаёт в Executor.
3. Executor выполняет и публикует `RunSucceeded` / `RunFailed(retryable)`.
4. Coordinator: успех → уменьшает счётчики потомков, у кого 0 — в Executor. Ошибка → ретрай через Scheduler или FAILED + SKIPPED потомкам.
5. Storage пишет статусы, Forecaster пересчитывает прогноз, Notifier шлёт важное.
6. Scheduler ставит следующий тик корня по расписанию.

---

## 4. Структура репозитория

```text
taskflow/
├── pyproject.toml
├── README.md
├── PLAN.md                    # этот файл
├── .importlinter
├── .pre-commit-config.yaml
├── .github/workflows/ci.yml
├── src/taskflow/
│   ├── main.py                # сборка компонентов
│   ├── config.py              # pydantic-settings, env-префикс TASKFLOW_
│   ├── models.py              # pydantic-модели, RunStatus
│   ├── core/
│   │   ├── ports.py           # Protocol: Clock, RunRepository, Notifier
│   │   ├── clock.py           # RealClock
│   │   ├── scheduler.py
│   │   ├── dag.py
│   │   ├── coordinator.py
│   │   ├── executor.py
│   │   ├── retry.py
│   │   ├── cron.py
│   │   ├── forecast.py
│   │   ├── events.py          # классы событий + EventBus
│   │   ├── states.py          # таблица переходов статусов
│   │   └── errors.py          # исключения ядра
│   ├── handlers/
│   │   ├── registry.py
│   │   └── builtin.py
│   ├── storage/
│   │   ├── memory.py
│   │   ├── sqlite.py
│   │   └── schema.sql
│   ├── notify/
│   │   ├── console.py         # для разработки
│   │   └── telegram.py
│   ├── api/
│   │   ├── app.py
│   │   ├── routes_tasks.py
│   │   ├── routes_runs.py
│   │   └── static/ui.html
│   └── worker/main.py         # этап 6
├── tests/
│   ├── fakes.py               # FakeClock и др.
│   ├── unit/
│   ├── integration/
│   └── property/
├── benchmarks/
└── examples/demo_pipeline.json
```

---

## 5. Ключевые проектные решения

Реализуй именно так. Отступления — только после обсуждения.

### 5.1. Модели (`models.py`)

```python
class Schedule(BaseModel):
    kind: Literal["once", "interval", "cron"]
    value: str                 # ISO-дата | секунды | "0 9 * * *"
    timezone: str = "UTC"

class RetryPolicy(BaseModel):
    max_attempts: int = Field(3, ge=1, le=10)
    base_delay: float = Field(5.0, gt=0)
    max_delay: float = Field(300.0, gt=0)   # валидатор: max_delay >= base_delay

class TaskDefinition(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    handler: str               # валидатор: есть в реестре
    params: dict[str, Any] = {}
    schedule: Schedule | None = None        # None = только как зависимость
    depends_on: list[str] = []
    retry: RetryPolicy = RetryPolicy()
    timeout: float = Field(60.0, gt=0)
    deadline: str | None = None             # "09:30", SLA для пайплайна с этим корнем
    catchup: bool = False
    enabled: bool = True

class RunStatus(StrEnum):
    PENDING, RUNNING, RETRYING, SUCCESS, FAILED, SKIPPED, CANCELLED
```

TaskDefinition (что делать) и TaskRun (одно выполнение) — **разные сущности**.

### 5.2. Конечный автомат статусов (`states.py`)

Словарь `ALLOWED: dict[RunStatus, frozenset[RunStatus]]` и функция `transition(current, new)`, бросающая `InvalidTransition`.

| Из | В |
|---|---|
| PENDING | RUNNING, SKIPPED, CANCELLED |
| RUNNING | SUCCESS, RETRYING, FAILED |
| RETRYING | RUNNING, CANCELLED |

SUCCESS, FAILED, SKIPPED, CANCELLED — конечные.

### 5.3. Scheduler (`core/scheduler.py`)

- **Min-heap** (`heapq`) из `Entry(run_at, seq, key, cancelled)`, `@dataclass(order=True)`, `key` и `cancelled` — `compare=False`.
- `seq` из `itertools.count()` — тай-брейкер: FIFO при равном времени.
- `_live: dict[str, Entry]` — у ключа не больше одного живого тика; `schedule()` для существующего ключа = отмена старого + новый.
- **Lazy deletion:** `cancel()` ставит `cancelled=True`; мусор выбрасывается при всплытии наверх.
- **Компактация:** если отменённых > 64 и > половины кучи — пересборка списком + `heapify` (O(n)).
- **Главный цикл:** `clear()` события → выбросить отменённые с вершины → если куча пуста, ждать событие → иначе `clock.sleep_until(top.run_at, wakeup)`; если разбудили раньше — `continue`, иначе pop и `asyncio.create_task(on_due(key))`.
- Порядок «clear → проверка → ожидание» закрывает гонку потерянного пробуждения — это должно быть в комментарии.
- `schedule()` всегда делает `wakeup.set()`.
- Ключи: `task_id` для тиков по расписанию, `retry:<run_id>` для повторов.
- Хранить ссылки на созданные asyncio-задачи и логировать их исключения через `add_done_callback`.

Интерфейс часов:

```python
class Clock(Protocol):
    def now(self) -> float: ...
    async def sleep_until(self, t: float, wakeup: asyncio.Event) -> bool:
        """True — разбудили раньше, False — дождались t."""
```

`RealClock` использует `time.monotonic()` (системные часы могут переводиться назад). Для cron настенное время пересчитывается в монотонное через разницу «сейчас по стене → нужный момент по стене».

### 5.4. DAG (`core/dag.py`)

- Два словаря смежности: `children[x]` (кто ждёт x) и `parents[x]` (кого ждёт x). Матрица смежности — нет (граф разреженный).
- `find_cycle(children) -> list[str] | None` — DFS с тремя цветами (WHITE/GRAY/BLACK); серая вершина = обратное ребро; возвращает путь цикла `[a, b, c, a]`.
- `topo_sort(children) -> list[str]` — алгоритм Кана, `deque`, стартовые вершины отсортированы (детерминизм), `len(order) != len(graph)` → `CycleError`.
- `reachable(root)`, `descendants(task_id)` — BFS.
- **Правило пайплайна:** корень — задача с расписанием; задача без расписания достижима ровно из одного корня. Нарушение → ошибка регистрации.
- **Регистрация транзакционна:** изменения применяются к копии графа, проверяются, и только потом подменяют оригинал.
- Ссылка `depends_on` на несуществующую задачу → ошибка регистрации.

### 5.5. Coordinator (`core/coordinator.py`)

```python
@dataclass
class PipelineState:
    run_id: int
    remaining: dict[str, int]   # task_id → сколько зависимостей ещё не SUCCESS
    done: set[str]
    failed: bool = False
```

- Счётчики живут в **PipelineState (на прогон)**, а не в задаче: два прогона не должны мешать друг другу.
- Успех задачи → декремент `remaining` у детей; 0 → submit.
- Окончательное падение → `failed=True`, все потомки SKIPPED.
- Уже запущенные параллельные ветки не убиваем, даём доработать; пайплайн всё равно FAILED.
- `max_active_runs = 1` по умолчанию: если прошлый прогон не закончен, новый тик пропускается (логируем).
- Ретрай: `attempt < max_attempts` и `retryable` → RETRYING + `scheduler.schedule(f"retry:{run_id}", now + delay)`. Отдельного механизма повторов нет.

### 5.6. Executor и обработчики

- `asyncio.Semaphore(max_concurrent)`, `asyncio.wait_for(handler(**params), timeout)`.
- Исключения: `TransientError` (повторять), `PermanentError` (не повторять), любое другое — повторять с логом трассировки; `TimeoutError` → retryable.
- Реестр: декоратор `@handler("name")` кладёт функцию в `HANDLERS: dict[str, Handler]`; дубль имени → ошибка. У каждого обработчика pydantic-модель параметров.
- Встроенные: `sleep`, `flaky` (падает с вероятностью p — для демо), `http_get`, `download_file`, `csv_stats` (pandas через `asyncio.to_thread`), `send_telegram`.
- Блокирующий I/O — только через `asyncio.to_thread`. В README честно описать: таймаут не убивает код, ушедший в поток.

### 5.7. Ретраи (`core/retry.py`)

Full jitter: `delay = rng.uniform(0, min(max_delay, base_delay * 2 ** attempt))`. `rng: random.Random` передаётся снаружи.

### 5.8. Cron (`core/cron.py`) — свой парсер

- 5 полей: минута 0–59, час 0–23, день месяца 1–31, месяц 1–12, день недели 0–6.
- Поддержать: `*`, `5`, `1,15,30`, `10-20`, `*/15`, `10-30/5`. Каждое поле → `frozenset[int]`.
- Следующее время — перебор по полям сверху вниз с прыжками (месяц → день → час → минута), **не по минутам**.
- Если заданы и день месяца, и день недели (оба не `*`) — срабатывает при совпадении **любого** (как в классическом cron).
- Поиск ограничен 5 годами; невозможное выражение (`0 0 30 2 *`) отклоняется при регистрации.
- Часовые пояса через `zoneinfo`.

### 5.9. Forecaster (`core/forecast.py`) — кастомная фича

**Оценка длительности задачи:**

```python
@dataclass
class DurationStats:
    window: deque[float]   # maxlen=50
    ewma: float | None     # alpha = 0.3
    def add(self, d: float) -> None: ...
    def median(self) -> float: ...
    def p90(self) -> float: ...      # сортировка окна — для 50 значений это оптимально
```

- Холодный старт (< 5 запусков): оценка `timeout / 2`, `confidence="low"`.
- Стратегия оценки (median / ewma / p90) — параметр, чтобы сравнить их по точности.

**Идущая задача:** `remaining = max(estimate - elapsed, 0.25 * estimate)`.

**Прогноз завершения** — ДП в топологическом порядке, O(V + E):
- завершённая задача → её фактическое время окончания;
- идущая → `now + remaining`;
- ожидающая → `max(finish родителей, now) + estimate`;
- запомнить родителя с максимальным finish → восстановить критический путь.
- Возвращает `(finish_at, critical_path)`.
- Ограничение модели (не учитывает лимит параллелизма) — описать в README.

**SLA-автомат с гистерезисом:**

| Состояние | Условие | Переход | Событие |
|---|---|---|---|
| OK | прогноз > дедлайн | AT_RISK | `SlaAtRisk(late_by, bottleneck)` |
| AT_RISK | отставание выросло ещё на ≥ 5 мин | AT_RISK | повторный `SlaAtRisk` |
| AT_RISK | прогноз < дедлайн − 2 мин | OK | `SlaRecovered` |

Пересчёт — на каждом событии прогона.

**Замер точности:** сохранять прогноз в моменты 25/50/75 % прогона и фактическое время; считать MAE по каждой стратегии.

### 5.10. Хранилище

Схема (`storage/schema.sql`):

```sql
CREATE TABLE tasks (
    id TEXT PRIMARY KEY, definition TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL);
CREATE TABLE pipeline_runs (
    id INTEGER PRIMARY KEY, root_task TEXT NOT NULL REFERENCES tasks(id),
    status TEXT NOT NULL, started_at REAL NOT NULL,
    finished_at REAL, deadline_at REAL);
CREATE TABLE task_runs (
    id INTEGER PRIMARY KEY,
    pipeline_run_id INTEGER NOT NULL REFERENCES pipeline_runs(id),
    task_id TEXT NOT NULL REFERENCES tasks(id),
    status TEXT NOT NULL, attempt INTEGER NOT NULL,
    scheduled_at REAL NOT NULL, started_at REAL, finished_at REAL, error TEXT);
CREATE INDEX ix_runs_task_finished ON task_runs(task_id, finished_at);
CREATE INDEX ix_runs_status ON task_runs(status);
```

- `PRAGMA journal_mode=WAL`.
- Создание PipelineRun + корневого TaskRun — в одной транзакции.
- `InMemoryRunRepository` с тем же интерфейсом — для тестов ядра.

**Порядок старта сервиса:**
1. Загрузить задачи, построить и проверить граф.
2. TaskRun в статусе RUNNING (процесс умер) → RETRYING, если попытки остались, иначе FAILED.
3. Восстановить PipelineState незавершённых прогонов.
4. Посчитать следующие тики и собрать кучу одним `heapify`.
5. Прогреть DurationStats из БД.
6. Запустить цикл и API.

`catchup=False` — пропущенные тики пропускаются; `catchup=True` — выполняются по порядку, не больше 10.

### 5.11. REST API

| Метод | Путь | Успех | Ошибки |
|---|---|---|---|
| POST | `/tasks` | 201 | 409 id занят · 422 цикл / handler / cron / правило пайплайна |
| GET | `/tasks` | 200 | — |
| GET | `/tasks/{id}` | 200 | 404 |
| PATCH | `/tasks/{id}` | 200 | 404 · 422 |
| DELETE | `/tasks/{id}` | 204 | 404 · 409 есть зависимые |
| POST | `/tasks/{id}/trigger` | 202 | 404 · 409 прогон уже идёт |
| GET | `/pipelines/{run_id}` | 200 | 404 |
| POST | `/pipelines/{run_id}/cancel` | 202 | 404 · 409 |
| GET | `/runs?task_id=&status=&limit=` | 200 | 422 |
| GET | `/dag?format=json\|mermaid` | 200 | — |
| GET | `/health` | 200 | 503 цикл не жив |

- Ошибка цикла: `422 {"error": "cycle", "path": ["a", "b", "a"]}`.
- Исключения ядра → коды через `@app.exception_handler`; роуты по 3–5 строк.
- Ядро стартует и останавливается в `lifespan`.
- `/pipelines/{id}` включает блок `forecast`: `finish_at`, `late_by_sec`, `critical_path`, `confidence`.

### 5.12. Уведомления и визуализация

- Notifier — подписчик EventBus с собственной `asyncio.Queue` и отдельной корутиной отправки.
- Шлём только: окончательный FAILED, `SlaAtRisk`, `SlaRecovered`, `PipelineFinished`.
- Токен — `TASKFLOW_TG_TOKEN` из окружения. Без токена используется `ConsoleNotifier`.
- `/ui` — статичная страница, Mermaid с CDN, статусы раскрашены классами, критический путь — жирные рёбра `==>`.

---

## 6. Этапы

Каждый этап: серия маленьких коммитов (каждый — код + тесты, `ruff`, `mypy`, `pytest` зелёные, см. «Git и история разработки» в разделе 0) → краткий отчёт мне со списком коммитов → **стоп**.

### Этап 1. Каркас и ядро планировщика
- [ ] `git init`, проверенный `.gitignore`, первый коммит
- [ ] `uv init`, `pyproject.toml`, src-layout, зависимости из раздела 2
- [ ] ruff, mypy (strict для `core/`), pytest, pytest-asyncio, import-linter, pre-commit, CI (GitHub Actions)
- [ ] `core/ports.py`, `core/clock.py` (RealClock), `tests/fakes.py` (FakeClock)
- [ ] `core/scheduler.py` по разделу 5.3
- [ ] Тесты: порядок по времени; FIFO при равном времени; срочная задача будит цикл; отменённая не запускается; перенос не создаёт дубль; компактация срабатывает и сохраняет корректность; пустая куча не крутит CPU
- [ ] `examples/scheduler_demo.py`: 5 ключей с разными интервалами печатают время срабатывания

FakeClock (ориентир):

```python
class FakeClock:
    def __init__(self, t: float = 0.0): ...
    def now(self) -> float: ...
    async def sleep_until(self, t, wakeup) -> bool:
        # ждёт либо advance() до t, либо wakeup; True если разбудил wakeup
    async def advance(self, dt: float) -> None:
        # сдвигает время, будит спящих, затем несколько раз await asyncio.sleep(0)
```

### Этап 2. Модели, выполнение, ретраи
- [ ] `models.py`, `core/states.py`, `core/errors.py`
- [ ] `core/events.py`: события `RunStarted`, `RunSucceeded`, `RunFailed`, `PipelineFinished`, `SlaAtRisk`, `SlaRecovered`; `EventBus` с подпиской
- [ ] `handlers/registry.py`, `handlers/builtin.py` (`sleep`, `flaky`, `http_get`)
- [ ] `core/executor.py`, `core/retry.py`
- [ ] Тесты: все запрещённые переходы бросают исключение; таймаут → retryable; PermanentError → не retryable; задержки в [0, max_delay] и воспроизводимы с фиксированным seed; семафор реально ограничивает параллелизм

### Этап 3. DAG, Coordinator, API
- [ ] `core/dag.py` по 5.4, Registry с транзакционной регистрацией
- [ ] `core/coordinator.py` по 5.5 (с `InMemoryRunRepository`)
- [ ] `api/` — эндпоинты из 5.11, кроме `/dag` и `/ui`
- [ ] Тесты: цикл найден и путь верный; самопетля; ромб A→B, A→C, B→D, C→D — D ровно один раз и после B и C; падение B в ромбе → D SKIPPED, C дорабатывает; два прогона не мешают друг другу; неудачная регистрация не меняет граф; все коды ответов API (`TestClient`)

### Этап 4. Хранение, cron, уведомления — минимально сдаваемая версия
- [ ] `storage/sqlite.py`, `schema.sql`, порядок старта из 5.10, `catchup`
- [ ] `core/cron.py` по 5.8
- [ ] `notify/console.py`, `notify/telegram.py`, обработчик `send_telegram`
- [ ] `/dag?format=mermaid`, `/ui`
- [ ] `examples/demo_pipeline.json` + скрипт регистрации одной командой
- [ ] README: запуск, архитектура, описание демо
- [ ] Тесты: cron — таблица выражений со сверкой по croniter, 31-е число, оба поля дня (ИЛИ), отклонение 30 февраля; рестарт посреди прогона → прогон доезжает; интеграционные тесты API + SQLite

### Этап 5. Прогноз и SLA — кастомная фича
- [ ] `core/forecast.py` по 5.9
- [ ] Forecaster подписан на EventBus, прогноз в `/pipelines/{id}`, критический путь на `/ui`
- [ ] Обработчик `csv_stats`
- [ ] Скрипт генерации 30–50 синтетических прогонов и таблица MAE по стратегиям
- [ ] Тесты: EWMA на известной последовательности; критический путь на ручном примере; задача дольше оценки; холодный старт; гистерезис (нет спама при колебаниях вокруг дедлайна)

### Этап 6. Усиление (по согласованию, в порядке приоритета)
- [ ] `benchmarks/`: куча vs отсортированный список vs опрос на 10³…10⁶; lazy deletion с компактацией и без; графики matplotlib
- [ ] `tests/property/` на hypothesis: topo_sort корректен для любого случайного DAG; планировщик запускает ровно неотменённые ключи в порядке времени; следующее время cron больше текущего и удовлетворяет выражению
- [ ] Распределённые воркеры: PostgreSQL, `FOR UPDATE SKIP LOCKED`, аренда 30 с + heartbeat 10 с, «жнец» истёкших аренд, fencing token (`lease_token`), идемпотентные обработчики, `docker-compose.yml`, демо с `kill -9` воркера
- [ ] README: раздел «Архитектурные решения» — по абзацу на решение по шаблону «контекст → варианты → выбор → почему → цена»

---

## 7. Стандарты кода

- Type hints везде; `mypy --strict` для `core/` без `# type: ignore` (исключения — с комментарием почему).
- Функции короткие; ядро без глобального состояния, кроме реестра обработчиков.
- Логирование через `logging` (структурно: `task_id`, `run_id`, `attempt`), не `print`.
- Константы (лимиты, пороги гистерезиса, α) — в `config.py` или как параметры конструктора, не магические числа.
- Покрытие `core/` ≥ 90 %.
- Docstring у публичных классов и функций ядра: что делает и сложность ключевых операций.

---

## 8. Definition of Done для проекта

- Демо-сценарий из раздела 1 воспроизводится одной командой.
- Все тесты зелёные, CI зелёный, покрытие `core/` ≥ 90 %.
- README: запуск, архитектура (схема компонентов), демо, архитектурные решения, известные ограничения.
- Бенчмарки с графиками и таблица точности прогноза в README.

---

## 9. Чего не делать

- Не выполнять пользовательский код или shell-команды — только обработчики из реестра.
- Не использовать APScheduler, Celery, croniter (в рантайме), networkx и подобные библиотеки для того, что составляет суть проекта: планировщик, граф, cron, прогноз пишем сами.
- Не опрашивать задачи в цикле `while True: ... sleep(1)`.
- Не вызывать блокирующий код в `async def` без `to_thread`.
- Не хранить секреты в коде и репозитории.
- Не переходить к следующему этапу без моего подтверждения.
- Не переписывать массово уже принятый код без согласования.
