"""Task registry: validation order, the pipeline rule and transactional changes."""

from collections.abc import Callable

import pytest

from taskflow.core.errors import (
    CycleError,
    NotARoot,
    PipelineRuleViolation,
    TaskAlreadyExists,
    TaskflowError,
    TaskHasDependents,
    TaskNotFound,
    UnknownDependency,
)
from taskflow.core.registry import TaskRegistry
from tests.factories import define

# Task ids need at least two characters, hence "ta".."td" for the classic A..D diamond.
ABCD = ["ta", "tb", "tc", "td"]


def diamond() -> TaskRegistry:
    registry = TaskRegistry()
    registry.add(define("ta", root=True))
    registry.add(define("tb", ["ta"]))
    registry.add(define("tc", ["ta"]))
    registry.add(define("td", ["tb", "tc"]))
    return registry


def snapshot(registry: TaskRegistry) -> tuple[object, ...]:
    return (
        registry.all(),
        dict(registry.dag.children),
        dict(registry.dag.parents),
        {t.id: registry.root_of(t.id) for t in registry.all()},
    )


def test_add_builds_graph_and_roots() -> None:
    registry = diamond()

    assert len(registry) == 4
    assert "td" in registry
    assert [t.id for t in registry.all()] == ["ta", "tb", "tc", "td"]
    assert registry.dag.children["ta"] == {"tb", "tc"}
    assert registry.dag.parents["td"] == {"tb", "tc"}
    assert {t: registry.root_of(t) for t in ABCD} == dict.fromkeys(ABCD, "ta")


def test_get_and_find() -> None:
    registry = diamond()

    assert registry.get("tb").id == "tb"
    assert registry.find("tb") is registry.get("tb")
    assert registry.find("zz") is None
    with pytest.raises(TaskNotFound):
        registry.get("zz")
    with pytest.raises(TaskNotFound):
        registry.root_of("zz")


def test_duplicate_id_is_rejected() -> None:
    registry = diamond()

    with pytest.raises(TaskAlreadyExists):
        registry.add(define("tb", ["ta"]))


def test_unknown_dependency_lists_missing_ids() -> None:
    registry = diamond()

    with pytest.raises(UnknownDependency) as info:
        registry.add(define("te", ["ta", "zz", "yy"]))

    assert info.value.missing == ["yy", "zz"]
    assert info.value.details() == {"task_id": "te", "missing": ["yy", "zz"]}


def test_self_loop_is_a_cycle() -> None:
    registry = diamond()

    with pytest.raises(CycleError) as info:
        registry.replace(define("tb", ["ta", "tb"]))

    assert info.value.path == ["tb", "tb"]


def test_cycle_through_replace_reports_path() -> None:
    registry = diamond()

    # b now also waits for d, while d waits for b: b -> d -> b.
    with pytest.raises(CycleError) as info:
        registry.replace(define("tb", ["ta", "td"]))

    assert info.value.path == ["tb", "td", "tb"]


def test_failed_registration_leaves_registry_unchanged() -> None:
    registry = diamond()
    before = snapshot(registry)

    bad: list[Callable[[], None]] = [
        lambda: registry.add(define("te", ["zz"])),
        lambda: registry.replace(define("tb", ["ta", "td"])),
        lambda: registry.add(define("te")),  # no schedule, no dependency
        lambda: registry.add(define("ta", root=True)),
        lambda: registry.remove("ta"),
    ]
    for change in bad:
        with pytest.raises(TaskflowError):
            change()
        assert snapshot(registry) == before


def test_orphan_task_violates_pipeline_rule() -> None:
    registry = TaskRegistry()

    with pytest.raises(PipelineRuleViolation) as info:
        registry.add(define("lonely"))

    assert info.value.task_id == "lonely"
    assert "not reachable" in str(info.value)


def test_root_cannot_have_dependencies() -> None:
    registry = diamond()

    with pytest.raises(PipelineRuleViolation) as info:
        registry.add(define("r2", ["td"], root=True))

    assert info.value.task_id == "r2"


def test_task_reachable_from_two_roots_is_rejected() -> None:
    registry = diamond()
    registry.add(define("r2", root=True))

    with pytest.raises(PipelineRuleViolation) as info:
        registry.add(define("shared", ["td", "r2"]))

    assert info.value.task_id == "shared"
    assert "'ta'" in str(info.value)
    assert "'r2'" in str(info.value)


def test_removing_root_schedule_orphans_dependents() -> None:
    registry = diamond()

    with pytest.raises(PipelineRuleViolation):
        registry.replace(define("ta"))


def test_replace_unknown_task() -> None:
    with pytest.raises(TaskNotFound):
        TaskRegistry().replace(define("ta", root=True))


def test_replace_swaps_definition_and_graph() -> None:
    registry = diamond()

    registry.replace(define("td", ["tb"]))

    assert registry.dag.parents["td"] == {"tb"}
    assert registry.dag.children["tc"] == frozenset()


def test_remove_leaf_then_parent() -> None:
    registry = diamond()

    registry.remove("td")
    registry.remove("tb")

    assert [t.id for t in registry.all()] == ["ta", "tc"]
    assert registry.dag.children["ta"] == {"tc"}
    with pytest.raises(TaskNotFound):
        registry.remove("td")


def test_remove_task_with_dependents_is_refused() -> None:
    registry = diamond()

    with pytest.raises(TaskHasDependents) as info:
        registry.remove("ta")

    assert info.value.dependents == ["tb", "tc"]


def test_pipeline_snapshot_is_independent_of_later_changes() -> None:
    registry = diamond()
    registry.add(define("other", root=True))

    spec = registry.pipeline("ta")
    registry.remove("td")

    assert spec.root == "ta"
    assert set(spec.tasks) == {"ta", "tb", "tc", "td"}
    assert spec.dag.parents["td"] == {"tb", "tc"}
    assert "other" not in spec.dag


def test_pipeline_requires_a_root() -> None:
    registry = diamond()

    with pytest.raises(NotARoot) as info:
        registry.pipeline("tc")

    assert info.value.details() == {"root": "ta"}
    with pytest.raises(TaskNotFound):
        registry.pipeline("zz")
