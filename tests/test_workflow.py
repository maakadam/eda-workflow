"""Workflow tests without an LLM: model=None skips extraction and synthesis, so no API key is needed."""

from pathlib import Path

import pandas as pd
import pytest

from eda_workflow.eda_workflow import EDAWorkflow

DATA = Path(__file__).resolve().parent.parent / "data" / "cafe_sales.csv"
TOOL_STEPS = ["profile_dataset", "analyze_missingness", "compute_aggregates", "analyze_relationships", "analyze_time_patterns"]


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


# profile_dataset

def test_profile_summarises_text_columns_by_role(cafe):
    profile = cafe["results"]["profile_dataset"]
    assert profile["column_roles"]["Transaction ID"] == "id"
    assert profile["column_roles"]["Transaction Date"] == "date"
    summary = profile["categorical_summary"]
    assert summary["Item"]["unknown"] == "337 (3.5%)"
    assert summary["Transaction Date"]["most_frequent"]["2023-02-06"] == "491 (5.0%)"  # the date spike
    assert summary["Transaction ID"] == "9741 distinct values (100.0% of rows)"


def test_column_roles_on_a_small_known_dataset(tmp_path):
    rows = 40
    df = pd.DataFrame({
        "order_id": range(rows),                                     # whole numbers, one per row
        "amount": [i * 1.5 for i in range(rows)],                    # decimals, all distinct: still numeric
        "name": [f"name{i % 30}" for i in range(rows)],              # 30 distinct texts
        "flag": ["yes", "no"] * (rows // 2),
        "same": ["x"] * rows,
        "day": [f"2024-01-{i % 28 + 1:02d}" for i in range(rows - 1)] + ["unknown"],  # 97.5% parse
    })
    path = tmp_path / "roles.csv"
    df.to_csv(path, index=False)

    roles = run(path)["results"]["profile_dataset"]["column_roles"]
    assert roles == {
        "order_id": "id", "amount": "numeric", "name": "text",
        "flag": "categorical", "same": "constant", "day": "date",
    }


# analyze_missingness

def test_cafe_placeholders_found(cafe):
    missing = cafe["results"]["analyze_missingness"]
    assert missing["placeholder_values"] == {"Item": "'unknown' 337 (3.5%), 'error' 283 (2.9%)"}
    assert missing["rows_without_missing_or_placeholder"] == "9121 (93.6%)"


def test_placeholders_ignore_case_and_spaces(tmp_path):
    df = pd.DataFrame({
        "city": ["Oslo", " Unknown ", "?", None, "Bergen"],
        "note": ["fine", "unknown person", "ok", "ok", "ok"],  # placeholder only as the whole value
        "amount": [1, 2, 3, 4, 5],
    })
    path = tmp_path / "placeholders.csv"
    df.to_csv(path, index=False)

    missing = run(path)["results"]["analyze_missingness"]
    assert missing["placeholder_values"] == {"city": "' Unknown ' 1 (20.0%), '?' 1 (20.0%)"}
    assert missing["rows_without_missing_or_placeholder"] == "2 (40.0%)"  # Oslo and Bergen rows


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

def test_only_strong_relationships_on_cafe(cafe):
    # Item sets the price (eta 0.92); Item -> Total (0.58) and the numeric pairs (top r 0.655) are below 0.8
    rel = cafe["results"]["analyze_relationships"]
    assert rel["numeric_pairs_abs_r_at_least_0.8"] == []
    assert rel["category_links_eta_at_least_0.8"] == [{"category": "Item", "numeric": "Price Per Unit", "eta": 0.921}]


def test_relationships_on_a_small_known_dataset(tmp_path):
    df = pd.DataFrame({
        "item": ["a", "a", "b", "b", "c", "c"],
        "price": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0],  # fully set by item
        "qty": [1, 2, 3, 4, 5, 6],
        "noise": [5, 1, 4, 2, 6, 3],               # unrelated to price
    })
    path = tmp_path / "small.csv"
    df.to_csv(path, index=False)

    rel = run(path)["results"]["analyze_relationships"]
    assert [p["columns"] for p in rel["numeric_pairs_abs_r_at_least_0.8"]] == [["price", "qty"]]
    price = next(link for link in rel["category_links_eta_at_least_0.8"] if link["numeric"] == "price")
    assert price["eta"] == 1.0


# analyze_time_patterns

def test_cafe_has_one_spike_day_and_a_flat_trend(cafe):
    dates = cafe["results"]["analyze_time_patterns"]["date_columns"]["Transaction Date"]
    assert dates["spike_days"] == {"2023-02-06": "491 rows on this single day (5.0% of all rows), 20x a typical day"}
    assert dates["rows_per_month"]["2023-02"] == "1164 rows, 28 of 28 days with data, 491 of the rows on spike days"
    assert dates["rows_per_month"]["2023-03"] == "805 rows, 31 of 31 days with data"
    assert dates["days_with_data"] == "365 of 365 (100.0%)"
    assert dates["days_without_data"] == []
    assert abs(float(dates["trend"].split("%")[0])) < 1  # flat once the spike day is left out


def test_time_patterns_on_a_small_known_dataset(tmp_path):
    # Jan-May 2024 with 1 to 5 rows a day, one spike day, one day without data; data ends on 10 May
    days = []
    for month, per_day in [(1, 1), (2, 2), (3, 3), (4, 4)]:
        for day in pd.date_range(f"2024-{month:02d}-01", periods=pd.Period(f"2024-{month:02d}").days_in_month):
            days += [day] * per_day
    days += [pd.Timestamp("2024-02-15")] * 30                    # spike day
    days = [d for d in days if d != pd.Timestamp("2024-03-10")]  # empty day
    days += list(pd.date_range("2024-05-01", "2024-05-10")) * 5  # partial last month
    df = pd.DataFrame({"when": [d.strftime("%Y-%m-%d") for d in days], "value": range(len(days))})
    path = tmp_path / "time.csv"
    df.to_csv(path, index=False)

    dates = run(path)["results"]["analyze_time_patterns"]["date_columns"]["when"]
    assert list(dates["spike_days"]) == ["2024-02-15"]
    assert dates["days_with_data"] == "130 of 131 (99.2%)"
    assert dates["days_without_data"] == ["2024-03-10"]
    assert dates["rows_per_month"]["2024-03"] == "90 rows, 30 of 31 days with data"
    assert dates["rows_per_month"]["2024-05"] == "50 rows, 10 of 10 days with data"
    assert dates["trend"].startswith("+")
