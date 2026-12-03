import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from prepare_data import CATEGORICAL_FEATURES, CSV_PATH, FEATURES, NUMERIC_FEATURES, ROOT, TARGET

MODEL_PATH = ROOT / "titanic_model.joblib"


def main():
    data = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2,
        random_state=42, stratify=data[TARGET],
    )

    # 將填補與編碼放入同一管線，訓練與網頁預測就會套用相同轉換。
    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), CATEGORICAL_FEATURES),
    ])
    model = make_pipeline(
        preprocessor,
        RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    )
    model.fit(x_train, y_train)
    accuracy = model.score(x_test, y_test)
    joblib.dump({"model": model, "accuracy": accuracy, "test_size": len(y_test)}, MODEL_PATH)
    print(f"測試集準確率 {accuracy:.1%}（{len(y_test)} 筆）")
    print(f"已儲存模型至 {MODEL_PATH.name}")


if __name__ == "__main__":
    main()

