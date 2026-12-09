"""Workflow tests without an LLM: model=None skips extraction and synthesis, so no API key is needed."""

from pathlib import Path

import pandas as pd
import pytest

from eda_workflow.eda_workflow import EDAWorkflow

DATA = Path(__file__).resolve().parent.parent / "data" / "cafe_sales.csv"
TOOL_STEPS = ["profile_dataset", "analyze_missingness", "compute_aggregates", "analyze_relationships"]


def run(filepath) -> dict:
    workflow = EDAWorkflow(model=None)
    workflow.invoke_workflow(str(filepath))
    return workflow.response


@pytest.fixture(scope="module")
def cafe() -> dict:
    return run(DATA)


# Smoke test

def test_every_tool_stores_its_results(cafe):
    for step in TOOL_STEPS:
        assert step in cafe["results"], f"{step} stored no results"


def test_without_model_synthesis_says_so(cafe):
    assert cafe["summary"] == "No LLM provided for synthesis"
    assert cafe["observations"] == {}


# compute_aggregates

def test_groups_show_row_share_and_sum_share(cafe):
    items = cafe["results"]["compute_aggregates"]["by_category"]["Item"]
    assert list(items)[0] == "juice"  # largest group first
    # cookie: many rows, little of Total Spent
    assert items["cookie"].startswith("rows 1092 (11.2%)")
    assert "Total Spent 4.3% of sum" in items["cookie"]


def test_aggregates_fold_small_groups_into_other(tmp_path):
    # 12 groups of 2 rows, plus one row missing its category
    df = pd.DataFrame({
        "cat": [f"g{i:02d}" for i in range(12)] * 2 + [None],
        "amount": [1.0] * 25,
    })
    path = tmp_path / "groups.csv"
    df.to_csv(path, index=False)

    groups = run(path)["results"]["compute_aggregates"]["by_category"]["cat"]
    assert len(groups) == 11  # TOP_GROUPS shown, then "other"
    assert groups["other (3 groups)"] == "rows 5 (20.0%)"  # two 2-row groups and the missing row


def test_aggregates_label_missing_group(tmp_path):
    df = pd.DataFrame({"cat": ["a", "a", "b", None], "amount": [1.0, 1.0, 1.0, 1.0]})
    path = tmp_path / "missing.csv"
    df.to_csv(path, index=False)

    groups = run(path)["results"]["compute_aggregates"]["by_category"]["cat"]
    assert groups["(missing)"] == "rows 1 (25.0%), amount 25.0% of sum"


def test_only_the_date_spike_stands_out(cafe):
    standout = cafe["results"]["compute_aggregates"]["standout_values"]
    assert list(standout) == ["Transaction Date"]
    assert standout["Transaction Date"].startswith("value 2023-02-06 rows 491 (5.0%)")


def test_standout_needs_five_times_the_next_value(tmp_path):
    df = pd.DataFrame({
        "four_to_one": ["yes"] * 80 + ["no"] * 20,     # 4x: a normal imbalance, not reported
        "five_to_one": [0] * 50 + [1, 2, 3, 4, 5] * 10, # exactly 5x: reported
        "fill_value": [999] * 50 + list(range(50)),     # 999 has 50x the rows of any other value
    })
    path = tmp_path / "standout.csv"
    df.to_csv(path, index=False)

    standout = run(path)["results"]["compute_aggregates"]["standout_values"]
    assert list(standout) == ["five_to_one", "fill_value"]
    assert standout["fill_value"] == "value 999 rows 50 (50.0%), next value rows 1 (1.0%), 50.0x"


def test_cafe_has_one_id_column_and_no_duplicate_rows(cafe):
    duplicates = cafe["results"]["compute_aggregates"]["duplicates"]
    assert duplicates["exact_duplicate_rows"] == "0 (0.0%)"
    assert duplicates["unique_per_row_columns"] == ["Transaction ID"]
    assert duplicates["near_unique_columns"] == {}


def test_duplicates_on_a_small_known_dataset(tmp_path):
    # 20 rows: the last row copies the first, so order_id 1 appears twice
    df = pd.DataFrame({
        "order_id": list(range(1, 20)) + [1],
        "code": [f"c{i}" for i in range(19)] + ["c0"],
        "amount": [i + 0.5 for i in range(19)] + [0.5],  # float: never treated as an ID
    })
    path = tmp_path / "dupes.csv"
    df.to_csv(path, index=False)

    duplicates = run(path)["results"]["compute_aggregates"]["duplicates"]
    assert duplicates["exact_duplicate_rows"] == "1 (5.0%)"
    assert duplicates["unique_per_row_columns"] == []
    assert duplicates["near_unique_columns"] == {
        "order_id": "rows repeating an earlier value: 1",
        "code": "rows repeating an earlier value: 1",
    }


def test_repeated_id_found_when_ids_have_gaps(tmp_path):
    # an empty cell makes pandas read the integer IDs as float
    ids = list(range(1, 20)) + [1, None]
    df = pd.DataFrame({"order_id": ids, "label": [f"r{i}" for i in range(21)]})
    path = tmp_path / "gaps.csv"
    df.to_csv(path, index=False)

    duplicates = run(path)["results"]["compute_aggregates"]["duplicates"]
    assert duplicates["near_unique_columns"] == {"order_id": "rows repeating an earlier value: 1"}


# analyze_relationships

def test_item_explains_price_most(cafe):
    strongest = cafe["results"]["analyze_relationships"]["category_by_numeric"][0]
    assert (strongest["category"], strongest["numeric"]) == ("Item", "Price Per Unit")
    assert strongest["eta_squared"] > 0.8


def test_fixed_price_item_has_zero_spread(cafe):
    groups = cafe["results"]["analyze_relationships"]["category_by_numeric"][0]["by_group"]
    assert groups["cake"] == "mean 3.0, std 0.0, rows 1139"
    assert groups["juice"] == "mean 2.99, std 0.57, rows 1499"  # price varies within juice


def test_weak_groupings_left_out(cafe):
    # Item explains almost none of Quantity (eta squared 0.012), below MIN_ETA_SQUARED
    groupings = cafe["results"]["analyze_relationships"]["category_by_numeric"]
    assert [g["numeric"] for g in groupings] == ["Price Per Unit", "Total Spent"]


def test_correlations_strongest_first(cafe):
    pairs = cafe["results"]["analyze_relationships"]["numeric_correlations"]
    assert pairs[0]["columns"] == ["Quantity", "Total Spent"]
    assert pairs[0]["rows_used"] == 9741
    strengths = [abs(p["pearson_r"]) for p in pairs]
    assert strengths == sorted(strengths, reverse=True)


def test_relationships_on_a_small_known_dataset(tmp_path):
    # price fully set by item
    df = pd.DataFrame({
        "item": ["a", "a", "b", "b", "c", "c"],
        "price": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
        "qty": [1, 2, 3, 4, 5, 6],
    })
    path = tmp_path / "small.csv"
    df.to_csv(path, index=False)

    rel = run(path)["results"]["analyze_relationships"]
    price = next(g for g in rel["category_by_numeric"] if g["numeric"] == "price")
    assert price["eta_squared"] == 1.0
