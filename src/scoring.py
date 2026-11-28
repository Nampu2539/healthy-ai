"""Health score formulas, shared by the training pipeline and the API.

Every function works on plain numbers and on pandas Series / numpy arrays,
so the dataset and a single app user are scored by exactly the same code.
All scores are on a 0-100 scale (higher = healthier).
"""
import numpy as np

IDEAL_SLEEP_HOURS = 8.0
IDEAL_RESTING_HR = 70.0

# The app form asks for an activity level 1-5 instead of raw numbers.
# These are the typical values each level stands for.
ACTIVITY_LEVELS = {
    1: {"exercise_hours_per_week": 0.5, "daily_steps": 3000, "label": "ไม่ค่อยขยับเลย นั่งทำงานตลอดวัน"},
    2: {"exercise_hours_per_week": 1.5, "daily_steps": 5000, "label": "เดินบ้างเล็กน้อย ไม่ค่อยออกกำลังกาย"},
    3: {"exercise_hours_per_week": 3.0, "daily_steps": 7500, "label": "ออกกำลังกายบ้าง 1-2 ครั้งต่อสัปดาห์"},
    4: {"exercise_hours_per_week": 5.0, "daily_steps": 10000, "label": "ออกกำลังกายสม่ำเสมอ 3-4 ครั้งต่อสัปดาห์"},
    5: {"exercise_hours_per_week": 8.0, "daily_steps": 12500, "label": "ออกกำลังกายหนักมาก 5-7 ครั้งต่อสัปดาห์"},
}

# Used only when the user does not give a resting heart rate.
# Fitter people tend to have a lower resting heart rate.
TYPICAL_RESTING_HR_BY_LEVEL = {1: 78, 2: 75, 3: 72, 4: 68, 5: 64}


def _clip(x):
    return np.clip(x, 0, 100)


def bmi(weight_kg, height_cm):
    return weight_kg / (height_cm / 100) ** 2


def bmi_category(value):
    if value < 18.5:
        return "ผอม"
    if value < 25:
        return "ปกติ"
    if value < 30:
        return "น้ำหนักเกิน"
    return "อ้วน"


def sleep_score(hours):
    """100 at 8 hours; loses 12.5 points per hour away from 8."""
    return _clip(100 - np.abs(hours - IDEAL_SLEEP_HOURS) * 12.5)


def activity_score(exercise_hours_per_week, daily_steps):
    """60% exercise (10 h/week = 100) + 40% steps (10,000/day = 100)."""
    exercise = _clip(exercise_hours_per_week / 10 * 100)
    steps = _clip(daily_steps / 10000 * 100)
    return _clip(exercise * 0.6 + steps * 0.4)


def cardio_score(resting_hr):
    """100 at 70 bpm; loses 1 point per bpm away from 70."""
    return _clip(100 - np.abs(resting_hr - IDEAL_RESTING_HR))


def mental_score(hours, exercise_hours_per_week, resting_hr):
    """Lifestyle proxy (not a mental-health measurement):
    40% sleep, 40% exercise, 20% heart rate."""
    s = sleep_score(hours)
    e = _clip(exercise_hours_per_week / 10 * 100)
    h = _clip(100 - np.abs(resting_hr - IDEAL_RESTING_HR) * 1.5)
    return _clip(s * 0.4 + e * 0.4 + h * 0.2)


def all_scores(hours, exercise_hours_per_week, daily_steps, resting_hr):
    s = sleep_score(hours)
    a = activity_score(exercise_hours_per_week, daily_steps)
    c = cardio_score(resting_hr)
    m = mental_score(hours, exercise_hours_per_week, resting_hr)
    return {
        "Sleep_Health_Score": s,
        "Activity_Health_Score": a,
        "Cardiovascular_Health_Score": c,
        "Mental_Health_Score": m,
        "Overall_Wellness_Score": (s + a + c + m) / 4,
    }


def score_app_user(sleep_hours, activity_level, resting_heart_rate=None):
    """Score one person from the app form. Returns (scores, details)."""
    level = int(min(max(activity_level, 1), 5))
    lv = ACTIVITY_LEVELS[level]
    hr_estimated = resting_heart_rate is None
    hr = TYPICAL_RESTING_HR_BY_LEVEL[level] if hr_estimated else float(resting_heart_rate)
    scores = {k: round(float(v), 1) for k, v in all_scores(
        float(sleep_hours), lv["exercise_hours_per_week"], lv["daily_steps"], hr).items()}
    details = {
        "activity_label": lv["label"],
        "exercise_hours_per_week": lv["exercise_hours_per_week"],
        "daily_steps": lv["daily_steps"],
        "resting_heart_rate": hr,
        "heart_rate_estimated": hr_estimated,
    }
    return scores, details
