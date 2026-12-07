"""Tests for the data cleaning in src/load_data.py.

The metrics only give correct answers if cleaning produces consistent values
(for example, exactly "Yes" / "No" for attrition), so cleaning is checked here.
"""

import pandas as pd
import pytest

from src.load_data import REQUIRED_COLUMNS, clean_employee_data


def make_row(**overrides):
    """One valid employee row; pass keyword arguments to change any field."""
    row = {
        "employee_id": 1,
        "department": "Sales",
        "age": 30,
        "monthly_income": 5000,
        "job_satisfaction": 3,
        "overtime": "No",
        "travel_frequency": "Rarely",
        "years_at_company": 4,
        "attrition": "No",
    }
    row.update(overrides)
    return row


def test_missing_required_column_raises_clear_error():
    df = pd.DataFrame([make_row()]).drop(columns=["attrition"])
    with pytest.raises(ValueError, match="attrition"):
        clean_employee_data(df)


def test_all_required_columns_present_passes():
    df = pd.DataFrame([make_row()])
    assert list(clean_employee_data(df).columns) == REQUIRED_COLUMNS


def test_attrition_is_standardised_to_yes_or_no():
    # The metrics look for exactly "Yes", so variations must be tidied up.
    df = pd.DataFrame([make_row(attrition=" yes "), make_row(attrition="NO")])
    assert list(clean_employee_data(df)["attrition"]) == ["Yes", "No"]


def test_text_columns_are_trimmed():
    df = pd.DataFrame([make_row(department=" HR ", overtime="Yes ", travel_frequency=" Frequent")])
    cleaned = clean_employee_data(df).iloc[0]
    assert cleaned["department"] == "HR"
    assert cleaned["overtime"] == "Yes"
    assert cleaned["travel_frequency"] == "Frequent"


def test_blanks_are_filled_with_documented_defaults():
    df = pd.DataFrame(
        [
            make_row(
                employee_id=1,
                department=None,
                overtime=None,
                travel_frequency=None,
                job_satisfaction=None,
                monthly_income=None,
            ),
            make_row(employee_id=2, monthly_income=4000),
            make_row(employee_id=3, monthly_income=6000),
        ]
    )
    blank_row = clean_employee_data(df).iloc[0]
    assert blank_row["department"] == "Unknown"
    assert blank_row["overtime"] == "No"
    assert blank_row["travel_frequency"] == "Rarely"
    assert blank_row["job_satisfaction"] == 3
    assert blank_row["monthly_income"] == 5000  # median of 4000 and 6000


def test_cleaning_does_not_change_the_original_data():
    df = pd.DataFrame([make_row(attrition=" yes ")])
    before = df.copy()
    clean_employee_data(df)
    pd.testing.assert_frame_equal(df, before)
