"""In-memory run repository: ids, atomic pipeline creation, filters and ordering."""

import pytest

from taskflow.core.ports import RunRepository
from taskflow.models import RunStatus as S
from taskflow.storage.memory import InMemoryRunRepository


def test_satisfies_the_port() -> None:
    repo: RunRepository = InMemoryRunRepository()
    assert repo is not None


async def test_create_pipeline_run_creates_root_run() -> None:
    repo = InMemoryRunRepository()

    pipeline, root = await repo.create_pipeline_run(
        root_task="fetch", started_at=100.0, deadline_at=200.0
    )

    assert (pipeline.id, pipeline.status, pipeline.started_at) == (1, S.RUNNING, 100.0)
    assert pipeline.deadline_at == 200.0
    assert pipeline.finished_at is None
    assert (root.pipeline_run_id, root.task_id, root.status) == (1, "fetch", S.PENDING)
    assert (root.attempt, root.scheduled_at) == (0, 100.0)
    assert await repo.get_pipeline_run(1) == pipeline
    assert await repo.pipeline_task_runs(1) == [root]


async def test_save_overwrites_records() -> None:
    repo = InMemoryRunRepository()
    pipeline, root = await repo.create_pipeline_run(
        root_task="fetch", started_at=1.0, deadline_at=None
    )

    await repo.save_task_run(root.model_copy(update={"status": S.RUNNING, "attempt": 1}))
    await repo.save_pipeline_run(pipeline.model_copy(update={"status": S.SUCCESS}))

    stored_pipeline = await repo.get_pipeline_run(pipeline.id)
    assert stored_pipeline is not None
    assert stored_pipeline.status is S.SUCCESS
    [stored_root] = await repo.pipeline_task_runs(pipeline.id)
    assert (stored_root.status, stored_root.attempt) == (S.RUNNING, 1)


async def test_unknown_ids_are_errors() -> None:
    repo = InMemoryRunRepository()
    pipeline, root = await repo.create_pipeline_run(
        root_task="fetch", started_at=1.0, deadline_at=None
    )

    assert await repo.get_pipeline_run(99) is None
    with pytest.raises(KeyError):
        await repo.create_task_run(
            pipeline_run_id=99, task_id="x", status=S.PENDING, scheduled_at=1.0
        )
    with pytest.raises(KeyError):
        await repo.save_task_run(root.model_copy(update={"id": 99}))
    with pytest.raises(KeyError):
        await repo.save_pipeline_run(pipeline.model_copy(update={"id": 99}))


async def test_list_filters_newest_first_with_limit() -> None:
    repo = InMemoryRunRepository()
    p1, _ = await repo.create_pipeline_run(root_task="fetch", started_at=1.0, deadline_at=None)
    p2, _ = await repo.create_pipeline_run(root_task="fetch", started_at=2.0, deadline_at=None)
    stats = await repo.create_task_run(
        pipeline_run_id=p1.id, task_id="stats", status=S.SKIPPED, scheduled_at=3.0
    )

    all_runs = await repo.list_task_runs()
    assert [r.id for r in all_runs] == [3, 2, 1]
    assert [r.id for r in await repo.list_task_runs(limit=2)] == [3, 2]
    assert [r.id for r in await repo.list_task_runs(task_id="fetch")] == [2, 1]
    assert await repo.list_task_runs(status=S.SKIPPED) == [stats]
    assert await repo.list_task_runs(task_id="fetch", status=S.SKIPPED) == []
    assert [r.task_id for r in await repo.pipeline_task_runs(p1.id)] == ["fetch", "stats"]
    assert [r.task_id for r in await repo.pipeline_task_runs(p2.id)] == ["fetch"]
