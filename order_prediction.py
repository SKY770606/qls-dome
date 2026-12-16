"""Order-level regression using customer and basket information."""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from dashboard_data import numeric, read_csv


FEATURES = ["性別", "年齡", "註冊天數", "主要商品分類", "購買數量"]


def prepare_orders(customers, orders, items, products):
    for frame, key in [(customers, "customer_id"), (orders, "order_id"), (items, "order_item_id"), (products, "product_id")]:
        if frame[key].isna().any() or frame[key].duplicated().any():
            raise ValueError(f"{key} 必須唯一且不可空白。")
    if not orders.customer_id.isin(customers.customer_id).all() or not items.order_id.isin(orders.order_id).all() or not items.product_id.isin(products.product_id).all():
        raise ValueError("資料表有無法對應的客戶、訂單或商品編號。")
    valid = orders.loc[orders.payment_status.eq("已付款") & ~orders.order_status.eq("已取消")]
    detail = items.merge(valid[["order_id"]], on="order_id", validate="many_to_one")
    detail = detail.merge(products[["product_id", "category"]], on="product_id", validate="many_to_one")
    for field in ["subtotal", "quantity"]:
        detail[field] = numeric(detail[field])
        if detail[field].isna().any() or detail[field].lt(0).any():
            raise ValueError("有效訂單的明細金額或數量無效。")
    totals = detail.groupby("order_id", as_index=False).agg(金額=("subtotal", "sum"), 購買數量=("quantity", "sum"))
    category = detail.groupby(["order_id", "category"], as_index=False).quantity.sum()
    category = category.sort_values(["quantity", "category"], ascending=[False, True]).drop_duplicates("order_id")
    data = totals.merge(category[["order_id", "category"]], on="order_id", validate="one_to_one")
    data = data.merge(valid[["order_id", "customer_id", "order_date"]], on="order_id", validate="one_to_one")
    data = data.merge(customers[["customer_id", "gender", "age", "registration_date"]], on="customer_id", validate="many_to_one")
    order_date = pd.to_datetime(data.order_date, format="mixed", errors="coerce", utc=True).dt.normalize()
    registration = pd.to_datetime(data.registration_date, format="mixed", errors="coerce", utc=True).dt.normalize()
    data["註冊天數"] = (order_date - registration).dt.days
    data["年齡"] = numeric(data.age)
    data["性別"] = data.gender.astype("string").fillna("未提供")
    data["主要商品分類"] = data.category
    usable = data["註冊天數"].ge(0) & data["年齡"].between(0, 120) & data["購買數量"].gt(0)
    return data.loc[usable].reset_index(drop=True), int((~usable).sum())


@st.cache_resource(show_spinner=False)
def train_order_model(payloads):
    data, excluded = prepare_orders(*(read_csv(payload) for payload in payloads))
    if len(data) < 20 or data.customer_id.nunique() < 8:
        raise ValueError("需至少 20 筆有效訂單及 8 位不同客戶才能訓練及驗證。")
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(data, groups=data.customer_id))
    preprocessing = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), ["性別", "主要商品分類"]),
        ("numeric", SimpleImputer(strategy="median"), ["年齡", "註冊天數", "購買數量"]),
    ])
    model = make_pipeline(preprocessing, RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=1))
    model.fit(data.iloc[train][FEATURES], data.iloc[train]["金額"])
    predicted = model.predict(data.iloc[test][FEATURES])
    metrics = {"MAE": mean_absolute_error(data.iloc[test]["金額"], predicted), "R2": r2_score(data.iloc[test]["金額"], predicted) if len(test) > 1 else None, "test_count": len(test)}
    return model, data, metrics, excluded


def render_order_page():
    st.title("訂單金額預測")
    st.caption("輸入客戶與預計購買內容，估計折扣後商品總額（不含運費）。")
    root = Path(__file__).resolve().parent
    try:
        with st.spinner("讀取歷史訂單並訓練金額預測模型…"):
            payloads = tuple((root / name).read_bytes() for name in ["客戶.csv", "訂單.csv", "訂單明細.csv", "商品.csv"])
            model, data, metrics, excluded = train_order_model(payloads)
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error(f"無法建立預測模型：{exc}")
        return
    st.caption("採已付款且未取消訂單，以每筆訂單的明細小計合計作為預測目標；主要商品分類依該訂單中件數最多的分類判定，同件數時按分類名稱排序。")
    if excluded:
        st.warning(f"已排除 {excluded} 筆日期、年齡或購買數量異常的訂單（包含訂單日期早於註冊日期）。")
    with st.expander("模型驗證結果"):
        st.write(f"有效訂單 {len(data)} 筆；依客戶分組保留 {metrics['test_count']} 筆測試訂單，避免同一客戶同時出現在訓練與測試。")
        st.write(f"平均絕對誤差（MAE）：{metrics['MAE']:,.2f}")
        if metrics["R2"] is not None:
            st.write(f"R²：{metrics['R2']:.3f}")
        st.caption("MAE 越小越好；R² 若為負數，代表測試表現比直接猜平均金額更差。")
    today = pd.Timestamp.now(tz="Asia/Taipei").date()
    with st.form("order_amount_prediction"):
        gender = st.selectbox("性別", sorted(data["性別"].unique()), key="order_gender")
        registered = st.date_input("註冊日期", value=today, min_value=pd.Timestamp("1900-01-01").date(), max_value=today, key="order_registered")
        age = st.number_input("年齡", min_value=0, max_value=120, value=30, step=1, key="order_age")
        category = st.selectbox("主要商品分類", sorted(data["主要商品分類"].unique()))
        quantity = st.number_input("預計購買總數量", min_value=1, value=1, step=1)
        submitted = st.form_submit_button("預測訂單金額", type="primary")
    if submitted:
        record = pd.DataFrame([{"性別": gender, "註冊天數": (today - registered).days, "年齡": age, "主要商品分類": category, "購買數量": quantity}])
        result = float(model.predict(record[FEATURES])[0])
        st.metric("預測訂單金額", f"{result:,.2f}")
        st.caption("金額沿用 CSV 幣別，為歷史資料的模型估計，實際金額仍依商品價格與優惠計算。")
        if any(record[c].iloc[0] < data[c].min() or record[c].iloc[0] > data[c].max() for c in ["年齡", "註冊天數", "購買數量"]):
            st.warning("部分輸入超出歷史資料範圍，預測參考性較低。")
