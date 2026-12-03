import joblib
import pandas as pd
import streamlit as st

from prepare_data import FEATURES
from train_model import MODEL_PATH

st.set_page_config(page_title="鐵達尼號生存預測", page_icon="🚢", layout="centered")


@st.cache_resource
def load_model(version):
    # 模型檔重新產生後，下次執行網頁時會重新載入。
    return joblib.load(MODEL_PATH)


st.title("鐵達尼號生存預測")
st.write("輸入乘客資料，查看隨機森林模型對生存結果的估計。")

if not MODEL_PATH.is_file():
    st.error("尚未找到模型。請依序在專案目錄執行下列指令。")
    st.code("py -m pip install -r requirements.txt\npy prepare_data.py\npy train_model.py", language="powershell")
    st.stop()

artifact = load_model(MODEL_PATH.stat().st_mtime_ns)
model = artifact["model"]
st.caption(f"測試集準確率 {artifact['accuracy']:.1%}（{artifact['test_size']} 筆乘客資料）")

classes = {1: "一等艙", 2: "二等艙", 3: "三等艙"}
sexes = {"female": "女性", "male": "男性"}
ports = {"s": "南安普敦", "c": "瑟堡", "q": "皇后鎮"}

with st.form("passenger", border=True):
    st.subheader("乘客資料")
    left, right = st.columns(2)
    with left:
        pclass = st.selectbox("船艙等級", list(classes), index=2, format_func=classes.get)
        sex = st.selectbox("性別", list(sexes), format_func=sexes.get)
        age = st.number_input("年齡（歲）", min_value=0.0, max_value=120.0, value=30.0, step=0.5)
        embarked = st.selectbox("登船港口", list(ports), format_func=ports.get)
    with right:
        fare = st.number_input("票價（英鎊）", min_value=0.0, value=15.0, step=0.5)
        sibsp = st.number_input("同行兄弟姊妹及配偶人數", min_value=0, value=0, step=1)
        parch = st.number_input("同行父母及子女人數", min_value=0, value=0, step=1)
    submitted = st.form_submit_button("預測生存結果", type="primary")

if submitted:
    # 欄位名稱與訓練 CSV 一致，類別轉換及缺值處理由已訓練的管線負責。
    passenger = pd.DataFrame([{
        "pclass": pclass, "sex": sex, "age": age, "embarked": embarked,
        "fare": fare, "sibsp": sibsp, "parch": parch,
    }], columns=FEATURES)
    survived = model.predict(passenger)[0]
    survival_index = list(model.classes_).index(1)
    probability = float(model.predict_proba(passenger)[0, survival_index])
    with st.container(border=True):
        st.subheader("預測結果")
        st.metric("模型判定", "生存" if survived else "未生存")
        st.progress(probability, text=f"模型估計生存機率　{probability:.1%}")

with st.expander("資料與模型說明"):
    st.write(
        "資料來自 seaborn 的 Titanic 資料集。清理後先輸出 CSV，"
        "再以八成資料訓練隨機森林，剩餘兩成用於評估。"
        "模型使用訓練集的年齡中位數與港口眾數填補缺值。"
        "預測結果反映模型從歷史樣本學到的關聯。"
    )

