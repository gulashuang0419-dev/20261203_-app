from pathlib import Path

import seaborn as sns

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "titanic_clean.csv"
TARGET = "survived"
NUMERIC_FEATURES = ["age", "sibsp", "parch", "fare"]
CATEGORICAL_FEATURES = ["pclass", "sex", "embarked"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def main():
    # 只保留預測時可取得的欄位，避免把生存結果的別名納入特徵。
    raw = sns.load_dataset("titanic")
    cleaned = raw.loc[:, [*FEATURES, TARGET]].dropna(subset=[TARGET]).copy()
    cleaned[TARGET] = cleaned[TARGET].astype(int)
    for column in ["sex", "embarked"]:
        cleaned[column] = cleaned[column].astype("string").str.strip().str.lower()

    # 年齡與登船港口的缺值保留到訓練階段，再由訓練資料估計填補值。
    cleaned.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    print(f"已輸出 {len(cleaned)} 筆資料至 {CSV_PATH.name}")


if __name__ == "__main__":
    main()

