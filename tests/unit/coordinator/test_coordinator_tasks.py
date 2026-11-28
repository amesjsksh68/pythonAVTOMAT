"""Task changes go to the registry first and to the task repository second, atomically."""

from __future__ import annotations

import pytest

from taskflow.core.errors import CycleError
from taskflow.core.ports import StoredTask
from taskflow.models import TaskDefinition
from tests.coordinator_env import make_env
from tests.factories import define


class BrokenDisk(OSError):
    pass


async def test_changes_are_persisted() -> None:
    env = make_env()
    created = env.clock.wall()

    await env.coordinator.add_task(define("fetch", root=True))
    await env.coordinator.add_task(define("stats", ["fetch"]))
    await env.clock.advance(60)
    renamed = define("stats", ["fetch"], params={"seconds": 5})
    await env.coordinator.replace_task(renamed)
    await env.coordinator.remove_task("stats")

    assert await env.tasks.list_tasks() == [StoredTask(define("fetch", root=True), created)]


async def test_replace_keeps_created_at() -> None:
    env = make_env()
    created = env.clock.wall()
    await env.coordinator.add_task(define("fetch", root=True))
    await env.clock.advance(60)

    await env.coordinator.replace_task(define("fetch", root=True, enabled=False))

    [stored] = await env.tasks.list_tasks()
    assert stored.created_at == created
    assert not stored.definition.enabled


async def test_refused_change_never_reaches_the_repository() -> None:
    env = make_env()
    await env.coordinator.add_task(define("ta", root=True))
    await env.coordinator.add_task(define("tb", ["ta"]))

    with pytest.raises(CycleError):
        await env.coordinator.add_task(define("tc", ["tc"]))

    assert [s.definition.id for s in await env.tasks.list_tasks()] == ["ta", "tb"]


@pytest.mark.parametrize("operation", ["add", "replace", "remove"])
async def test_failed_write_undoes_the_registry_and_books_no_tick(
    operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = make_env()
    await env.coordinator.add_task(define("keep", root=True))
    await env.coordinator.add_task(define("fetch", root=True))
    before = env.registry.snapshot()
    tick_before = env.coordinator.next_tick_at("fetch")

    async def broken(*args: object, **kwargs: object) -> None:
        raise BrokenDisk("disk full")

    monkeypatch.setattr(env.tasks, "save_task", broken)
    monkeypatch.setattr(env.tasks, "delete_task", broken)
    await env.clock.advance(5)  # a re-planned tick would differ from tick_before

    changes = {
        "add": lambda: env.coordinator.add_task(define("fresh", root=True)),
        "replace": lambda: env.coordinator.replace_task(_every_minute("fetch")),
        "remove": lambda: env.coordinator.remove_task("fetch"),
    }

    with pytest.raises(BrokenDisk):
        await changes[operation]()

    assert env.registry.snapshot() == before
    assert env.coordinator.next_tick_at("fresh") is None
    assert env.coordinator.next_tick_at("fetch") == tick_before


def _every_minute(task_id: str) -> TaskDefinition:
    return define(task_id, schedule={"kind": "interval", "value": "60"})
