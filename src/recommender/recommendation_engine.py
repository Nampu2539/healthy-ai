"""Rule-based recommendations. Used by the pipeline and by the API."""
import os
import pandas as pd

IN = "data/processed/health_segmented.csv"
OUT = "data/output/health_recommendations.csv"


def exercise_rec(activity_score, bmi):
    if activity_score >= 75:
        rec = "HIIT, วิ่ง, เวทเทรนนิ่ง"
    elif activity_score >= 50:
        rec = "ปั่นจักรยาน, ว่ายน้ำ, ฟิตเนส"
    else:
        rec = "เดินเร็ว, โยคะ, ยืดเหยียด"
    if bmi >= 30:
        rec += " (เน้นท่าที่แรงกระแทกต่ำ)"
    return rec


def nutrition_rec(bmi):
    if bmi >= 30:
        return "ลดน้ำตาลและของทอด เพิ่มผัก คุมปริมาณต่อมื้อ"
    if bmi >= 25:
        return "คุมปริมาณต่อมื้อ เลือกโปรตีนไขมันต่ำ"
    if bmi < 18.5:
        return "เพิ่มพลังงานและโปรตีนในแต่ละมื้อ"
    return "กินให้ครบหมู่ในสัดส่วนที่สมดุล"


def lifestyle_rec(sleep_hours):
    if sleep_hours < 7:
        return "นอนให้ได้ 7-9 ชั่วโมงต่อคืน"
    if sleep_hours > 9:
        return "ระวังการนอนมากเกินไป ลองตื่นให้เป็นเวลา"
    return "รักษาเวลานอนแบบนี้ไว้"


def recommend(activity_score, bmi, sleep_hours) -> dict:
    return {
        "exercise": exercise_rec(activity_score, bmi),
        "nutrition": nutrition_rec(bmi),
        "lifestyle": lifestyle_rec(sleep_hours),
    }


def generate_recommendations(in_path=IN, out_path=OUT):
    df = pd.read_csv(in_path)
    df["Exercise_Recommendation"] = [exercise_rec(a, b) for a, b in zip(df["Activity_Health_Score"], df["BMI"])]
    df["Nutrition_Recommendation"] = df["BMI"].map(nutrition_rec)
    df["Lifestyle_Recommendation"] = df["Hours_of_Sleep"].map(lifestyle_rec)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    return df


if __name__ == "__main__":
    generate_recommendations()
