"""Group users with KMeans and save the fitted model for the API.

Only the three independent scores are used. Mental and Overall are built
from the same inputs, so adding them would count sleep and exercise twice.
"""
import json
import os

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

IN = "data/processed/health_features.csv"
OUT = "data/processed/health_segmented.csv"
MODEL = "models/segment_model.joblib"
REPORT = "models/segment_report.json"

FEATURES = ["Sleep_Health_Score", "Activity_Health_Score", "Cardiovascular_Health_Score"]
N_CLUSTERS = 4          # kept at 4: silhouette is flat across k (see report)
K_RANGE = range(2, 9)

WEAK_LABEL = {
    "Sleep_Health_Score": "ควรปรับการนอน",
    "Activity_Health_Score": "ควรขยับร่างกายเพิ่ม",
    "Cardiovascular_Health_Score": "ควรดูแลหัวใจ",
}


def name_segments(centers: pd.DataFrame) -> dict:
    """Name each group by its weakest score compared with everyone else."""
    names = {}
    overall = centers.mean()
    for seg, row in centers.iterrows():
        gap = row - overall
        if (gap > 0).all() or row.min() >= 75:
            names[seg] = "สุขภาพสมดุลดี"
        else:
            names[seg] = WEAK_LABEL[gap.idxmin()]
    # make names unique if two groups share the same weakest area
    seen = {}
    for seg in sorted(names):
        n = names[seg]
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[seg] = f"{n} ({seen[n]})"
    return names


def create_user_segments(in_path=IN, out_path=OUT, model_path=MODEL, report_path=REPORT):
    df = pd.read_csv(in_path)
    X = df[FEATURES]
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    silhouette = {}
    for k in K_RANGE:
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xs)
        silhouette[k] = round(float(silhouette_score(Xs, labels)), 3)
    print("Silhouette by k:", silhouette)

    km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10).fit(Xs)
    raw = pd.Series(km.labels_)

    # Re-number groups so 0 = highest average overall score. KMeans numbering
    # is arbitrary; this keeps IDs stable and meaningful.
    order = (df.assign(_c=raw).groupby("_c")["Overall_Wellness_Score"].mean()
             .sort_values(ascending=False).index.tolist())
    remap = {old: new for new, old in enumerate(order)}
    df["User_Segment"] = raw.map(remap)

    centers = df.groupby("User_Segment")[FEATURES].mean()
    names = name_segments(centers)
    df["Segment_Name"] = df["User_Segment"].map(names)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump({"scaler": scaler, "kmeans": km, "remap": remap,
                 "features": FEATURES, "names": names}, model_path)

    report = {
        "features": FEATURES,
        "n_clusters": N_CLUSTERS,
        "silhouette_by_k": silhouette,
        "segments": {
            int(s): {"name": names[s], "size": int((df["User_Segment"] == s).sum()),
                     **{f: round(float(centers.loc[s, f]), 1) for f in FEATURES}}
            for s in centers.index
        },
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    df.to_csv(out_path, index=False)
    print(json.dumps(report["segments"], ensure_ascii=False, indent=1))
    print(f"Saved {out_path}, {model_path}, {report_path}")
    return df


def load_model(model_path=MODEL):
    return joblib.load(model_path)


def predict_segment(bundle, scores: dict) -> int:
    row = pd.DataFrame([[scores[f] for f in bundle["features"]]], columns=bundle["features"])
    raw = int(bundle["kmeans"].predict(bundle["scaler"].transform(row))[0])
    return int(bundle["remap"][raw])


if __name__ == "__main__":
    create_user_segments()
