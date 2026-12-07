import pandas as pd
from src.metrics import attrition_rate, attrition_by_department, satisfaction_summary


def test_attrition_rate_returns_expected_percent():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    assert attrition_rate(df) == 50.0


def test_attrition_by_department_returns_expected_columns():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    result = attrition_by_department(df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_rate_is_within_each_level():
    # Level 1: 2 of 2 left (100%). Level 3: 1 of 2 left (50%).
    # The old code divided by all 3 leavers, giving 66.67% and 33.33%.
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "job_satisfaction": [1, 1, 3, 3],
            "attrition": ["Yes", "Yes", "Yes", "No"],
        }
    )
    result = satisfaction_summary(df)
    assert list(result["attrition_rate"]) == [100.0, 50.0]
