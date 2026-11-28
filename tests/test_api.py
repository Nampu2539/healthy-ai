import os

os.environ.pop("GEMINI_API_KEY", None)   # test without calling the real AI
os.environ.pop("API_KEY", None)

from fastapi.testclient import TestClient  # noqa: E402
from api.main import app  # noqa: E402

client = TestClient(app)
FORM = {"age": 22, "weight": 65, "height": 172, "sleep_hours": 7,
        "activity_level": 3, "gender": "male"}


def test_analytics_has_named_segments():
    r = client.get("/analytics").json()
    assert set(r["segments"]) == set(r["segment_names"])
    assert sum(r["segments"].values()) == r["total_users"]


def test_user_lookup_and_404():
    assert "Segment_Name" in client.get("/user/0").json()
    assert client.get("/user/999999").status_code == 404


def test_calculate_wellness_works_without_ai():
    r = client.post("/calculate-wellness", json=FORM)
    assert r.status_code == 200
    body = r.json()
    for key in ["bmi", "bmi_category", "sleep_score", "activity_score", "cardiovascular_score",
                "mental_score", "overall_score", "summary", "advice", "avg_wellness",
                "percentile", "total_users"]:      # fields the mobile app reads
        assert key in body
    assert body["ai_explained"] is False
    assert body["bmi"] == 22.0
    assert 0 <= body["overall_score"] <= 100
    assert body["segment_name"]


def test_calculate_wellness_is_deterministic():
    a = client.post("/calculate-wellness", json=FORM).json()
    b = client.post("/calculate-wellness", json=FORM).json()
    assert a["overall_score"] == b["overall_score"] and a["segment"] == b["segment"]


def test_calculate_wellness_rejects_bad_input():
    assert client.post("/calculate-wellness", json={**FORM, "activity_level": 9}).status_code == 422
    assert client.post("/calculate-wellness", json={**FORM, "height": 0}).status_code == 422


def test_ai_text_is_used_but_scores_stay_from_formula(monkeypatch):
    import api.main as m

    class Fake:
        text = '{"summary": "AI สรุป", "advice": "AI แนะนำ", "overall_score": 1}'

    monkeypatch.setattr(m, "client_gemini", object())
    monkeypatch.setattr(m, "call_gemini_generate", lambda **kw: Fake())
    body = client.post("/calculate-wellness", json=FORM).json()
    assert body["summary"] == "AI สรุป" and body["ai_explained"] is True
    assert body["overall_score"] != 1   # AI cannot change the score
