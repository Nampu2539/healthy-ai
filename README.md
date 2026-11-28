# Health & Lifestyle AI

A health-scoring backend for the HealthyAI mobile app, plus a Streamlit dashboard.

From sleep hours, activity level, height and weight, it:

- calculates health scores from 0 to 100 using fixed formulas,
- places the person in one of four lifestyle groups with a saved KMeans model,
- gives rule-based recommendations,
- and, when a Gemini key is set, asks Gemini to explain the result in plain Thai.

The scores always come from the formulas. Gemini only writes the explanation, and the API still works without it.

## How it works

```
data/raw/health_raw.csv
  → src/data/clean_data.py              fill missing values, drop duplicates, recompute BMI
  → src/features/feature_engineering.py health scores (formulas in src/scoring.py)
  → src/models/clustering.py            StandardScaler + KMeans(4) → models/segment_model.joblib
  → src/recommender/recommendation_engine.py   rule-based advice
  → data/output/health_recommendations.csv
```

`src/scoring.py` is shared by the pipeline and the API, so a dataset row and an app user with the same inputs always get the same score.

| Score | Formula |
|---|---|
| Sleep | 100 − 12.5 × \|hours − 8\| |
| Activity | 60% exercise (10 h/week = 100) + 40% steps (10,000/day = 100) |
| Cardiovascular | 100 − \|resting heart rate − 70\| |
| Mental (lifestyle proxy) | 40% sleep + 40% exercise + 20% heart rate. This is not a mental-health measurement. |
| Overall | mean of the four above |

The app asks for an activity level from 1 to 5 instead of steps and exercise hours. `ACTIVITY_LEVELS` in `src/scoring.py` maps each level to typical values. If no resting heart rate is sent, a typical value for that activity level is used, and the response marks it with `heart_rate_estimated: true`.

## Segmentation and its limits

KMeans uses only Sleep, Activity and Cardiovascular. Mental and Overall are built from the same inputs, so including them would count those inputs twice.

Groups are renumbered so that 0 has the highest average score. Each group is then named after its weakest score:

| ID | Name | Profile |
|---|---|---|
| 0 | สุขภาพสมดุลดี | all scores high |
| 1 | ควรขยับร่างกายเพิ่ม | low activity |
| 2 | ควรปรับการนอน | low sleep |
| 3 | ควรดูแลหัวใจ | low cardiovascular |

**Honest caveat:** the dataset is synthetic. Its columns are almost uncorrelated (highest |r| ≈ 0.07), so there are no natural clusters to find. The silhouette score is about 0.27–0.30 for every k from 2 to 8, so KMeans is partitioning the score space rather than discovering real groups. k = 4 was chosen because the groups are easy to explain. See `models/segment_report.json`. Real user data would be needed before treating the groups as meaningful.

The BMI column in the raw file does not match its own height and weight, so the cleaning step recomputes it.

## Run it

```bash
python -m venv venv && venv\Scripts\activate      # Windows
pip install -r requirements-dev.txt

python -m src.pipeline                 # rebuild data/ and models/
pytest                                 # run the tests
uvicorn api.main:app --reload          # API at http://127.0.0.1:8000/docs
streamlit run dashboard/app.py         # dashboard
```

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` to enable AI explanations, chat and food analysis.

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/analytics` | Averages, group sizes and `segment_names` |
| GET | `/user/{id}` | One dataset user with scores, group and recommendations |
| POST | `/calculate-wellness` | Scores, group and advice for a new person (see `/docs` for fields) |
| POST | `/chat`, `/symptom-check`, `/analyze-food`, `/ai-recommend/{id}` | Gemini features; these need `GEMINI_API_KEY` |

## Tech stack

Python, pandas, scikit-learn, FastAPI, Gemini (google-genai), Streamlit, Plotly, pytest. Deployed on Render using the `Procfile`.
