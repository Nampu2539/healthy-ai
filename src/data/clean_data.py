import os
import numpy as np
import pandas as pd

from src.scoring import bmi

RAW = "data/raw/health_raw.csv"
OUT = "data/processed/health_cleaned.csv"


def clean_data(raw_path=RAW, out_path=OUT):
    df = pd.read_csv(raw_path)
    print(f"Loaded {raw_path}: {df.shape}")

    num = df.select_dtypes(include=[np.number]).columns
    cat = df.select_dtypes(exclude=[np.number]).columns
    df[num] = df[num].fillna(df[num].mean())
    for c in cat:
        df[c] = df[c].fillna(df[c].mode()[0])

    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df)} duplicate rows")

    # The BMI column in the raw file does not match Height/Weight,
    # so recompute it from the two measurements.
    df["BMI"] = bmi(df["Weight_kg"], df["Height_cm"]).round(1)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    return df


if __name__ == "__main__":
    clean_data()
