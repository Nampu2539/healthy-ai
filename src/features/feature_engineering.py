import os
import pandas as pd

from src.scoring import all_scores

IN = "data/processed/health_cleaned.csv"
OUT = "data/processed/health_features.csv"


def create_health_scores(in_path=IN, out_path=OUT):
    df = pd.read_csv(in_path)
    scores = all_scores(
        df["Hours_of_Sleep"],
        df["Exercise_Hours_per_Week"],
        df["Daily_Steps"],
        df["Heart_Rate"],
    )
    for name, values in scores.items():
        df[name] = values.round(1)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    return df


if __name__ == "__main__":
    create_health_scores()
