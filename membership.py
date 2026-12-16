"""Supervised silver-membership classification from labelled order history."""

import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from pathlib import Path

from dashboard_data import numeric, read_csv


def train_classifier(frame, features, target, silver_label):
    if not features or target in features:
        raise ValueError("請選擇至少一個交易數值欄位，且不可包含會員標籤。")
    labels = frame[target].astype("string").str.strip().replace("", pd.NA)
    valid = labels.notna()
    x = frame.loc[valid, features].apply(numeric)
    y = labels.loc[valid].eq(silver_label).astype(int)
    counts = y.value_counts()
    if len(x) < 20 or len(counts) != 2 or counts.min() < 5:
        raise ValueError("需至少 20 筆有標籤的歷史資料，且銀卡與非銀卡各至少 5 筆。")
    if x.isna().all().any():
        raise ValueError("所選交易欄位包含完全無法轉為數值的欄位，請重新選擇。")
    train_x, test_x, train_y, test_y = train_test_split(x, y, test_size=0.25, stratify=y, random_state=42)
    if train_x.isna().all().any():
        raise ValueError("部分欄位的有效數值過少，請補充資料或移除該欄位。")
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    model.fit(train_x, train_y)
    predicted = model.predict(test_x)
    metrics = {
        "測試資料筆數": len(test_y),
        "平衡準確率": balanced_accuracy_score(test_y, predicted),
        "銀卡精確率": precision_score(test_y, predicted, zero_division=0),
        "銀卡召回率": recall_score(test_y, predicted, zero_division=0),
    }
    return model, metrics, x


FEATURES = ["性別", "註冊天數", "年齡", "曾購買的金額總數", "曾購買的數量"]


def prepare_customers(customers, orders, items, as_of):
    for frame, key in [(customers, "customer_id"), (orders, "order_id"), (items, "order_item_id")]:
        if frame[key].isna().any() or frame[key].duplicated().any():
            raise ValueError(f"{key} 必須唯一且不可空白。")
    if not orders.customer_id.isin(customers.customer_id).all() or not items.order_id.isin(orders.order_id).all():
        raise ValueError("訂單、客戶或明細有無法對應的關聯編號。")
    paid = orders.loc[orders.payment_status.eq("已付款") & ~orders.order_status.eq("已取消")].copy()
    joined = items.merge(paid[["order_id", "customer_id"]], on="order_id", validate="many_to_one")
    for field in ["subtotal", "quantity"]:
        joined[field] = numeric(joined[field])
        if joined[field].isna().any() or joined[field].lt(0).any():
            raise ValueError("有效訂單明細的金額或數量包含無效值。")
    totals = joined.groupby("customer_id")[["subtotal", "quantity"]].sum()
    data = customers.merge(totals, on="customer_id", how="left", validate="one_to_one")
    data[["subtotal", "quantity"]] = data[["subtotal", "quantity"]].fillna(0)
    data["性別"] = data.gender.astype("string").str.strip().fillna("未提供").replace("", "未提供")
    registration = pd.to_datetime(data.registration_date, format="mixed", errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    data["註冊天數"] = (pd.Timestamp(as_of) - registration).dt.days
    data["年齡"] = numeric(data.age)
    if registration.isna().any() or data["註冊天數"].lt(0).any() or data["年齡"].isna().any() or not data["年齡"].between(0, 120).all():
        raise ValueError("客戶註冊日期或年齡無效，請先檢查資料。")
    return data.rename(columns={"subtotal": "曾購買的金額總數", "quantity": "曾購買的數量"})


@st.cache_resource(show_spinner=False)
def train_membership(customer_bytes, order_bytes, item_bytes, as_of):
    data = prepare_customers(read_csv(customer_bytes), read_csv(order_bytes), read_csv(item_bytes), as_of)
    labels = data.membership_level.astype("string").str.strip().replace("", pd.NA)
    data = data.loc[labels.notna()].copy()
    y = labels.loc[labels.notna()].eq("銀卡會員").astype(int)
    if len(data) < 20 or y.nunique() != 2 or y.value_counts().min() < 5:
        raise ValueError("需至少 20 位有會員標籤的客戶，且銀卡與非銀卡各至少 5 位。")
    train_x, test_x, train_y, test_y = train_test_split(data[FEATURES], y, test_size=0.25, stratify=y, random_state=42)
    preprocessing = ColumnTransformer([
        ("gender", OneHotEncoder(handle_unknown="ignore"), ["性別"]),
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), FEATURES[1:]),
    ])
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000, random_state=42))
    model.fit(train_x, train_y)
    predicted = model.predict(test_x)
    metrics = {"平衡準確率": balanced_accuracy_score(test_y, predicted), "銀卡精確率": precision_score(test_y, predicted, zero_division=0), "銀卡召回率": recall_score(test_y, predicted, zero_division=0)}
    return model, metrics, data, len(test_y)


def render_membership_page():
    st.title("銀卡會員分類預測")
    st.caption("依性別、註冊日期、年齡與歷史購買金額及數量，預測是否屬於銀卡會員。")
    root = Path(__file__).resolve().parent
    as_of = pd.Timestamp.now(tz="Asia/Taipei").date()
    try:
        with st.spinner("讀取客戶與訂單資料、訓練分類模型…"):
            model, metrics, data, test_count = train_membership(
                (root / "客戶.csv").read_bytes(), (root / "訂單.csv").read_bytes(),
                (root / "訂單明細.csv").read_bytes(), as_of,
            )
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error(f"無法建立模型：{exc}")
        return
    st.caption("歷史購買額採已付款且未取消訂單的明細小計合計（折扣後、不含運費）；購買數量為商品件數。無購買紀錄的客戶以 0 計。")
    with st.expander("模型資料與驗證"):
        st.write(f"以 {len(data)} 位客戶訓練及驗證，每位客戶一筆，保留 {test_count} 位客戶作測試。")
        st.dataframe(pd.DataFrame({"指標": metrics.keys(), "分數": [f"{v:.1%}" for v in metrics.values()]}), hide_index=True)
        st.caption(f"註冊日期以 {as_of} 為基準轉換為註冊天數。標籤為目前是否「銀卡會員」；金卡與 VIP 等其他等級歸為非銀卡，此模型不代表未來升等預測。")
    with st.form("silver_prediction"):
        gender = st.selectbox("性別", sorted(set(data["性別"]) | {"男", "女", "其他"}))
        registered = st.date_input("註冊日期", value=as_of, min_value=pd.Timestamp("1900-01-01").date(), max_value=as_of)
        age = st.number_input("年齡", min_value=0, max_value=120, value=30, step=1)
        amount = st.number_input("曾購買的金額總數", min_value=0.0, value=0.0, step=100.0, format="%.2f")
        quantity = st.number_input("曾購買的數量", min_value=0, value=0, step=1)
        submitted = st.form_submit_button("預測是否可能成為銀卡會員", type="primary")
    if submitted:
        if (amount > 0 and quantity == 0):
            st.warning("購買金額大於 0 時，請填入購買數量。")
            return
        record = pd.DataFrame([{"性別": gender, "註冊天數": (as_of - registered).days, "年齡": age, "曾購買的金額總數": amount, "曾購買的數量": quantity}])
        probability = float(model.predict_proba(record)[0, list(model.classes_).index(1)])
        st.info("預測結果：" + ("可能為銀卡會員" if probability >= 0.5 else "較不可能為銀卡會員"))
        st.metric("模型估計的銀卡機率", f"{probability:.1%}")
        st.caption("分類門檻為 50%；預測結果不會變更客戶的實際會員資格。")
        if any(record[c].iloc[0] < data[c].min() or record[c].iloc[0] > data[c].max() for c in FEATURES[1:]):
            st.warning("部分輸入超出歷史資料範圍，預測參考性較低。")


