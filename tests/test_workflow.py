"""Smoke test without an LLM: model=None skips extraction and synthesis, so no API key is needed."""

from pathlib import Path

import pytest

from eda_workflow.eda_workflow import EDAWorkflow

DATA = Path(__file__).resolve().parent.parent / "data" / "cafe_sales.csv"
TOOL_STEPS = ["profile_dataset", "analyze_missingness", "compute_aggregates", "analyze_relationships", "analyze_time_patterns"]


@pytest.fixture(scope="module")
def cafe() -> dict:
    workflow = EDAWorkflow(model=None)
    workflow.invoke_workflow(str(DATA))
    return workflow.response


def test_every_tool_stores_its_results(cafe):
    for step in TOOL_STEPS:
        assert step in cafe["results"], f"{step} stored no results"


def test_without_model_synthesis_says_so(cafe):
    assert cafe["summary"] == "No LLM provided for synthesis"
    assert cafe["observations"] == {}
