import pandas as pd
import pytest

from src import scoring


def test_sleep_score_peaks_at_8_hours():
    assert scoring.sleep_score(8) == 100
    assert scoring.sleep_score(6) == 75
    assert scoring.sleep_score(0) == 0


def test_activity_and_cardio_are_clipped():
    assert scoring.activity_score(20, 30000) == 100
    assert scoring.cardio_score(70) == 100
    assert scoring.cardio_score(200) == 0


def test_bmi_and_category():
    assert scoring.bmi(70, 175) == pytest.approx(22.86, abs=0.01)
    assert scoring.bmi_category(17) == "ผอม"
    assert scoring.bmi_category(24.9) == "ปกติ"
    assert scoring.bmi_category(27) == "น้ำหนักเกิน"
    assert scoring.bmi_category(31) == "อ้วน"


def test_same_formula_for_dataset_and_app_user():
    """A dataset row and an app user with the same inputs get the same scores."""
    s = scoring.all_scores(pd.Series([7.0]), pd.Series([5.0]), pd.Series([10000]), pd.Series([68.0]))
    lv = scoring.ACTIVITY_LEVELS[4]
    assert (lv["exercise_hours_per_week"], lv["daily_steps"]) == (5.0, 10000)
    app, details = scoring.score_app_user(7, 4, resting_heart_rate=68)
    for k, v in s.items():
        assert app[k] == round(float(v.iloc[0]), 1)
    assert details["heart_rate_estimated"] is False


def test_heart_rate_is_estimated_when_missing():
    _, details = scoring.score_app_user(7, 2)
    assert details["heart_rate_estimated"] is True
    assert details["resting_heart_rate"] == scoring.TYPICAL_RESTING_HR_BY_LEVEL[2]
