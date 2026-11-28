"""Mermaid text of the graph: stable, safe node ids, status classes."""

from __future__ import annotations

from taskflow.api.mermaid import to_mermaid
from taskflow.core.dag import Dag
from taskflow.models import RunStatus as S

DIAMOND = Dag.from_dependencies({"ta": [], "tb": ["ta"], "tc": ["ta"], "td": ["tb", "tc"]})


def test_graph_without_statuses() -> None:
    assert to_mermaid(DIAMOND) == (
        "flowchart LR\n"
        '  n_ta["ta"]\n'
        '  n_tb["tb"]\n'
        '  n_tc["tc"]\n'
        '  n_td["td"]\n'
        "  n_ta --> n_tb\n"
        "  n_ta --> n_tc\n"
        "  n_tb --> n_td\n"
        "  n_tc --> n_td\n"
    )


def test_statuses_become_classes() -> None:
    text = to_mermaid(
        DIAMOND, {"ta": S.SUCCESS, "tb": S.FAILED, "td": S.SKIPPED, "gone": S.SUCCESS}
    )

    assert "  classDef FAILED fill:#ffe3e3,stroke:#e03131,stroke-width:2px" in text
    assert text.endswith("  class n_ta SUCCESS\n  class n_tb FAILED\n  class n_td SKIPPED\n")
    assert "n_gone" not in text  # a run of a task deleted since is not drawn
    assert "class n_tc" not in text  # no run yet: left unstyled


def test_reserved_words_are_safe_as_task_ids() -> None:
    text = to_mermaid(Dag.from_dependencies({"end": [], "graph": ["end"]}))

    assert '  n_end["end"]' in text
    assert "  n_end --> n_graph" in text
