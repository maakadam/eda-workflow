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
    assert summary["Item"] == "10 distinct values, most frequent 'juice' 1499 (15.4%)"
    assert summary["Transaction Date"] == "from 2023-01-01 to 2023-12-31"
    assert summary["Transaction ID"] == "9741 distinct values (100.0% of rows)"
    assert list(profile["numeric_summary"]) == ["Quantity", "Price Per Unit", "Total Spent"]
    assert profile["numeric_summary"]["Total Spent"]["mean"] == 8.45  # rounded to 2 decimals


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


def test_cafe_has_one_id_column_and_no_duplicate_rows(cafe):
    duplicates = cafe["results"]["analyze_missingness"]["duplicates"]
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

    duplicates = run(path)["results"]["analyze_missingness"]["duplicates"]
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

    duplicates = run(path)["results"]["analyze_missingness"]["duplicates"]
    assert duplicates["near_unique_columns"] == {"order_id": "rows repeating an earlier value: 1"}


# compute_aggregates

def test_cafe_tables_per_item_and_numeric_column(cafe):
    by_category = cafe["results"]["compute_aggregates"]["by_category"]
    assert list(by_category) == ["Item"]  # the only categorical column
    assert list(by_category["Item"]) == ["Quantity", "Price Per Unit", "Total Spent"]
    total = by_category["Item"]["Total Spent"]
    assert total[0] == "group | rows | Total Spent sum | Total Spent mean"  # no missing values, so no missing column
    assert total[1].startswith("juice | 1499 (15.4%)")  # largest group first
    # cookie: 11.2% of the rows, 4.3% of Total Spent
    cookie = next(line for line in total if line.startswith("cookie"))
    assert cookie.startswith("cookie | 1092 (11.2%) | 3526.00 (4.3%)")
    assert total[-1].startswith("all | 9741 (100.0%)")


def test_aggregates_fold_small_groups_into_other(tmp_path):
    # 12 groups of 2 rows, plus one row missing its category
    df = pd.DataFrame({
        "cat": [f"g{i:02d}" for i in range(12)] * 2 + [None],
        "amount": [0.5, 1.5] * 12 + [1.5],
    })
    path = tmp_path / "groups.csv"
    df.to_csv(path, index=False)

    table = run(path)["results"]["compute_aggregates"]["by_category"]["cat"]["amount"]
    assert len(table) == 13  # header, TOP_GROUPS, "other", "all"
    assert table[-2].startswith("other (3 groups) | 5 (20.0%)")  # two 2-row groups and the missing row


def test_aggregates_missing_group_and_missing_column(tmp_path):
    df = pd.DataFrame({
        "cat": ["a", "a", "a", "b", "b", None],
        "amount": [1.0, None, 2.0, 3.0, 3.0, 4.0],
    })
    path = tmp_path / "missing.csv"
    df.to_csv(path, index=False)

    table = run(path)["results"]["compute_aggregates"]["by_category"]["cat"]["amount"]
    assert table == [
        "group | rows | amount sum | amount mean | amount missing",
        "a | 3 (50.0%) | 3.00 (23.1%) | 1.50 | 1 (100.0%)",
        "b | 2 (33.3%) | 6.00 (46.2%) | 3.00 | 0 (0.0%)",
        "(missing) | 1 (16.7%) | 4.00 (30.8%) | 4.00 | 0 (0.0%)",
        "all | 6 (100.0%) | 13.00 (100.0%) | 2.60 | 1 (100.0%)",
    ]


# analyze_relationships

def test_only_strong_relationships_on_cafe(cafe):
    # Item sets the price (eta 0.92); Item -> Total (0.58) and the numeric pairs (top r 0.655) are below 0.8
    rel = cafe["results"]["analyze_relationships"]
    assert rel["numeric_pairs_abs_r_at_least_0.8"] == []
    assert rel["category_links_eta_at_least_0.8"] == [{"category": "Item", "numeric": "Price Per Unit", "eta": 0.921}]


def test_relationships_on_a_small_known_dataset(tmp_path):
    df = pd.DataFrame({
        "row_id": [1, 2, 3, 4, 5, 6],              # an ID: left out, though r with price is 0.96
        "item": ["a", "a", "b", "b", "c", "c"],
        "price": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0],  # fully set by item
        "qty": [1, 1, 2, 3, 3, 3],                 # r with price 0.91
        "noise": [2, 1, 1, 2, 2, 1],               # unrelated to price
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
    # months within a few % of the average once the spike day is left out
    assert dates["busiest_month"].startswith("2023-06: 26.7 rows per day with data, +")
    assert dates["quietest_month"].startswith("2023-05: 24.5 rows per day with data, -")
    assert dates["rows_per_weekday"]["Monday"] == "25.6 rows per day, 51 days with data"  # 52 Mondays, spike left out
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
    # rows per day with data: 1 in January up to 5 in May; the partial month is not read as quiet
    assert dates["busiest_month"].startswith("2024-05: 5.0 rows per day with data")
    assert dates["quietest_month"].startswith("2024-01: 1.0 rows per day with data")
    assert list(dates["rows_per_weekday"]) == ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    assert dates["trend"].startswith("+")


def test_weekday_without_data_is_shown(tmp_path):
    # four weeks of data, never on a Sunday
    days = [d for d in pd.date_range("2024-01-01", "2024-01-28") if d.day_name() != "Sunday"]
    df = pd.DataFrame({"when": [d.strftime("%Y-%m-%d") for d in days], "value": range(len(days))})
    path = tmp_path / "weekdays.csv"
    df.to_csv(path, index=False)

    weekdays = run(path)["results"]["analyze_time_patterns"]["date_columns"]["when"]["rows_per_weekday"]
    assert weekdays["Sunday"] == "no days with data"
    assert weekdays["Monday"] == "1.0 rows per day, 4 days with data"
