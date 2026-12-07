"""Tests for the attrition metrics in src/metrics.py.

Most tests use a small, hand-built team of 10 employees, so every expected
number below can be checked with a calculator:

    id  department  overtime  job_satisfaction  monthly_income  attrition
     1  Sales       Yes       1                 3000            Yes
     2  Sales       Yes       2                 4000            Yes
     3  Sales       No        3                 5000            Yes
     4  Sales       No        4                 6000            No
     5  HR          Yes       2                 3500            Yes
     6  HR          No        3                 7000            No
     7  HR          No        3                 6500            No
     8  HR          No        4                 8000            No
     9  IT          Yes       2                 5500            No
    10  IT          No        4                 9000            No

4 of 10 employees left, so overall attrition is 40%.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "employees.csv"


@pytest.fixture
def team():
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "department": ["Sales", "Sales", "Sales", "Sales", "HR", "HR", "HR", "HR", "IT", "IT"],
            "overtime": ["Yes", "Yes", "No", "No", "Yes", "No", "No", "No", "Yes", "No"],
            "job_satisfaction": [1, 2, 3, 4, 2, 3, 3, 4, 2, 4],
            "monthly_income": [3000, 4000, 5000, 6000, 3500, 7000, 6500, 8000, 5500, 9000],
            "attrition": ["Yes", "Yes", "Yes", "No", "Yes", "No", "No", "No", "No", "No"],
        }
    )


# ---------------------------------------------------------------------------
# attrition_rate
# ---------------------------------------------------------------------------

def test_attrition_rate_on_sample_team(team):
    assert attrition_rate(team) == 40.0


def test_attrition_rate_is_zero_when_nobody_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_is_100_when_everyone_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


def test_attrition_rate_rounds_to_two_decimals():
    # 1 of 3 = 33.333...%
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


# ---------------------------------------------------------------------------
# attrition_by_department
# ---------------------------------------------------------------------------

def test_attrition_by_department_values(team):
    result = attrition_by_department(team)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]
    assert result.to_dict("records") == [
        {"department": "Sales", "employees": 4, "leavers": 3, "attrition_rate": 75.0},
        {"department": "HR", "employees": 4, "leavers": 1, "attrition_rate": 25.0},
        {"department": "IT", "employees": 2, "leavers": 0, "attrition_rate": 0.0},
    ]


def test_attrition_by_department_sorted_highest_rate_first(team):
    rates = list(attrition_by_department(team)["attrition_rate"])
    assert rates == sorted(rates, reverse=True)


# ---------------------------------------------------------------------------
# attrition_by_overtime
# ---------------------------------------------------------------------------

def test_attrition_by_overtime_values(team):
    result = attrition_by_overtime(team)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]
    assert result.to_dict("records") == [
        {"overtime": "No", "employees": 6, "leavers": 1, "attrition_rate": 16.67},
        {"overtime": "Yes", "employees": 4, "leavers": 3, "attrition_rate": 75.0},
    ]


# ---------------------------------------------------------------------------
# average_income_by_attrition
# ---------------------------------------------------------------------------

def test_average_income_by_attrition_values(team):
    # Leavers:  (3000 + 4000 + 5000 + 3500) / 4 = 3875
    # Stayers:  (6000 + 7000 + 6500 + 8000 + 5500 + 9000) / 6 = 7000
    result = average_income_by_attrition(team)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]
    assert result.to_dict("records") == [
        {"attrition": "No", "avg_monthly_income": 7000.0},
        {"attrition": "Yes", "avg_monthly_income": 3875.0},
    ]


# ---------------------------------------------------------------------------
# satisfaction_summary
# ---------------------------------------------------------------------------

def test_satisfaction_summary_values(team):
    result = satisfaction_summary(team)
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]
    assert result.to_dict("records") == [
        {"job_satisfaction": 1, "total_employees": 1, "leavers": 1, "attrition_rate": 100.0},
        {"job_satisfaction": 2, "total_employees": 3, "leavers": 2, "attrition_rate": 66.67},
        {"job_satisfaction": 3, "total_employees": 3, "leavers": 1, "attrition_rate": 33.33},
        {"job_satisfaction": 4, "total_employees": 3, "leavers": 0, "attrition_rate": 0.0},
    ]


def test_satisfaction_rate_is_within_each_level_not_share_of_all_leavers(team):
    # Guards against the earlier bug. Level 2 has 2 of its 3 employees leaving
    # (66.67%). Dividing by all 4 leavers instead would wrongly give 50%.
    level_2 = satisfaction_summary(team).set_index("job_satisfaction").loc[2]
    assert level_2["attrition_rate"] == 66.67


# ---------------------------------------------------------------------------
# Checks that apply to every "rate by group" table
# ---------------------------------------------------------------------------

GROUP_TABLES = [
    (attrition_by_department, "employees"),
    (attrition_by_overtime, "employees"),
    (satisfaction_summary, "total_employees"),
]


@pytest.mark.parametrize("metric, employees_col", GROUP_TABLES)
def test_group_tables_add_up_to_company_totals(team, metric, employees_col):
    # Every employee and every leaver should appear in exactly one group.
    result = metric(team)
    assert result[employees_col].sum() == len(team)
    assert result["leavers"].sum() == (team["attrition"] == "Yes").sum()


@pytest.mark.parametrize("metric, employees_col", GROUP_TABLES)
def test_group_rates_match_leavers_divided_by_employees(team, metric, employees_col):
    result = metric(team)
    expected = (result["leavers"] / result[employees_col] * 100).round(2)
    assert list(result["attrition_rate"]) == list(expected)
    assert result["attrition_rate"].between(0, 100).all()


@pytest.mark.parametrize(
    "metric",
    [attrition_rate, attrition_by_department, attrition_by_overtime,
     average_income_by_attrition, satisfaction_summary],
)
def test_metrics_do_not_change_the_input_data(team, metric):
    before = team.copy()
    metric(team)
    pd.testing.assert_frame_equal(team, before)


# ---------------------------------------------------------------------------
# Known issues that have not been fixed yet.
# These are marked "xfail" (expected to fail). Once the code is fixed they
# will start passing, pytest will report that, and the marker should be removed.
# ---------------------------------------------------------------------------

@pytest.mark.xfail(
    raises=ZeroDivisionError,
    strict=True,
    reason="Known issue: attrition_rate crashes on empty data instead of giving a clear error",
)
def test_attrition_rate_gives_clear_error_on_empty_data():
    empty = pd.DataFrame({"employee_id": [], "attrition": []})
    with pytest.raises(ValueError):
        attrition_rate(empty)


@pytest.mark.xfail(
    strict=True,
    reason="Known issue: group tables count employee IDs, so rows with a blank ID are not counted",
)
def test_department_counts_employees_with_blank_id():
    df = pd.DataFrame(
        {
            "employee_id": [1, None, 3],
            "department": ["Sales", "Sales", "Sales"],
            "attrition": ["Yes", "Yes", "No"],
        }
    )
    row = attrition_by_department(df).iloc[0]
    assert row["employees"] == 3
    assert row["attrition_rate"] == 66.67


# ---------------------------------------------------------------------------
# End-to-end check on the real employee file
# ---------------------------------------------------------------------------

def test_real_data_headline_figures():
    df = clean_employee_data(load_employee_data(DATA_FILE))

    assert len(df) == 30
    assert attrition_rate(df) == 43.33

    satisfaction = satisfaction_summary(df).set_index("job_satisfaction")["attrition_rate"]
    assert satisfaction.to_dict() == {1: 100.0, 2: 100.0, 3: 0.0, 4: 0.0}

    overtime = attrition_by_overtime(df).set_index("overtime")["attrition_rate"]
    assert overtime.to_dict() == {"No": 0.0, "Yes": 100.0}
