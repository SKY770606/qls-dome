"""Run with: uv run streamlit run main.py"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard_data import ALIASES, demo_files, guess_column, normalize, read_csv, summarize
from membership import render_membership_page
from order_prediction import render_order_page


ROOT = Path(__file__).resolve().parent
COLORS = ["#0d9488", "#2563eb", "#f59e0b", "#8b5cf6"]
LABELS = {"date": "日期 *", "amount": "銷售金額（每列小計）", "price": "單價", "quantity": "數量", "order": "訂單編號", "product": "商品名稱", "category": "商品類別", "platform": "平台／通路"}
LABELS["gender"] = "顧客性別"


@st.cache_data(show_spinner=False)
def load_csv(payload: bytes):
    return read_csv(payload)


def chart(figure):
    figure.update_layout(
        font=dict(family="sans-serif", color="#172b4d"),
        margin=dict(l=10, r=10, t=35, b=10),
        legend_title_text="", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(figure, width="stretch")


def acquire_files():
    mode = st.sidebar.radio("資料來源", ["示範資料", "上傳 4 個 CSV", "讀取 data 資料夾"])
    if mode == "示範資料":
        st.info("目前顯示 4 個平台的模擬銷售資料。請由左側切換資料來源以載入實際 CSV。")
        return demo_files()
    if mode == "上傳 4 個 CSV":
        uploads = st.sidebar.file_uploader("選擇 4 個電商 CSV", type=["csv"], accept_multiple_files=True)
        if len(uploads) != 4:
            st.info(f"請一次選擇 4 個 CSV，目前已選擇 {len(uploads)} 個。")
            st.stop()
        inputs = [(item.name, item.getvalue()) for item in uploads]
    else:
        files = sorted((ROOT / "data").glob("*.csv"))
        if len(files) != 4:
            st.info(f"請在專案的 data 資料夾放入 4 個 CSV，目前找到 {len(files)} 個。")
            st.stop()
        try:
            inputs = [(item.name, item.read_bytes()) for item in files]
        except OSError as exc:
            st.error(f"無法讀取檔案：{exc}")
            st.stop()

    result = []
    for name, payload in inputs:
        try:
            result.append((name, load_csv(payload)))
        except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            st.error(f"{name}：讀取失敗。{exc}")
            st.stop()
    return result


def map_files(files):
    mappings = []
    with st.expander("欄位對應與原始資料預覽", expanded=any(guess_column(df.columns, "date") is None for _, df in files)):
        st.caption("每列應為一筆銷售明細。金額請選每列小計；若無小計，選擇單價及數量。4 份檔案會依對應欄位合併。")
        st.caption("金額必須使用相同幣別；取消訂單、退款與稅費請先依分析需求整理。此頁保留負數金額，不自動去除重複列。")
        for index, (name, frame) in enumerate(files):
            st.markdown(f"**{index + 1}. {name}** · {len(frame):,} 列")
            platform = st.text_input("未提供平台欄位時的名稱", Path(name).stem, key=f"platform_{index}_{name}").strip() or Path(name).stem
            options = [None, *frame.columns.tolist()]
            mapping = {}
            columns = st.columns(4)
            for position, field in enumerate(ALIASES):
                guessed = guess_column(frame.columns, field)
                mapping[field] = columns[position % 4].selectbox(
                    LABELS[field], options, index=options.index(guessed),
                    format_func=lambda value: "（未指定）" if value is None else value,
                    key=f"mapping_{index}_{name}_{field}_{tuple(frame.columns)}",
                )
            st.dataframe(frame.head(5), hide_index=True, width="stretch")
            mappings.append((mapping, platform))

    normalized, reports = [], []
    for (name, frame), (mapping, platform) in zip(files, mappings):
        try:
            converted, report = normalize(frame, mapping, name, platform)
        except ValueError as exc:
            st.warning(f"{name}：{exc} 請展開上方的欄位對應設定。")
            st.stop()
        normalized.append(converted)
        reports.append(report)
    return pd.concat(normalized, ignore_index=True), pd.DataFrame(reports)


def apply_filters(data):
    st.sidebar.divider()
    st.sidebar.subheader("分析範圍")
    dates = st.sidebar.date_input(
        "日期區間", value=(data["日期"].min().date(), data["日期"].max().date()),
        min_value=data["日期"].min().date(), max_value=data["日期"].max().date(),
    )
    if not isinstance(dates, (tuple, list)) or len(dates) != 2:
        st.info("請選擇完整的起始與結束日期。")
        st.stop()
    platforms = sorted(data["平台"].unique().tolist())
    selected_platforms = st.sidebar.multiselect("平台／通路", platforms, default=platforms)
    categories = sorted(data["類別"].unique().tolist())
    selected_categories = st.sidebar.multiselect("商品類別", categories, default=categories)
    keyword = st.sidebar.text_input("搜尋商品", placeholder="輸入商品名稱")
    start, end = pd.Timestamp(dates[0]), pd.Timestamp(dates[1]) + pd.Timedelta(days=1)
    mask = (data["日期"] >= start) & (data["日期"] < end) & data["平台"].isin(selected_platforms) & data["類別"].isin(selected_categories)
    if keyword.strip():
        mask &= data["商品"].str.contains(keyword.strip(), case=False, regex=False, na=False)
    return data.loc[mask].copy()


def main():
    st.set_page_config(page_title="電商營運儀表板", page_icon="📊", layout="wide")
    st.sidebar.title("電商數據中心")
    page = st.sidebar.selectbox("頁面", ["第一頁：年度營收總覽", "第二頁：銀卡會員預測", "第三頁：訂單金額預測"])
    if page == "第三頁：訂單金額預測":
        render_order_page()
        return
    if page == "第二頁：銀卡會員預測":
        render_membership_page()
        return
    if page != "第一頁：年度營收總覽":
        st.title(page)
        st.info("此頁待後續需求確認後建立。")
        st.stop()
    st.title("電商營運儀表板")
    st.caption("整合四份電商銷售資料，掌握營收趨勢、平台表現與熱銷商品。")
    files = acquire_files()
    data, reports = map_files(files)
    excluded = int(reports["排除列數"].sum())
    if excluded:
        st.warning(f"已排除 {excluded:,} 列無效日期或金額，請查看「資料品質」。")
    with st.expander("資料品質"):
        st.dataframe(reports, hide_index=True, width="stretch")
        st.caption("同一列可能同時有無效日期與金額，排除列數只計一次。缺少數量或訂單編號的列仍保留於營收。含時區日期統一為 UTC；不含時區日期保留原時間。")
    if data.empty:
        st.warning("目前沒有可分析的有效資料，請檢查欄位對應、日期與金額格式。")
        st.stop()
    st.subheader("每年營運指標")
    for year, group in data.groupby(data["日期"].dt.year, sort=True):
        stats = summarize(group)
        st.markdown(f"**{year} 年**")
        cards = st.columns(3)
        cards[0].metric("每年總營收", f"{stats['revenue']:,.2f}")
        cards[1].metric("訂單數", f"{stats['orders']:,}" if stats["orders"] else "—")
        cards[2].metric("平均訂單營收", f"{stats['aov']:,.2f}" if stats["aov"] is not None else "—")
        if stats["missing_orders"]:
            st.caption(f"{stats['missing_orders']:,} 列缺少訂單編號，未納入訂單數及訂單平均營收。")
    st.caption("訂單以平台＋訂單編號去重；平均營收為有訂單編號明細的營收除以訂單數。金額沿用來源幣別，請先統一幣別。")
    years = sorted(data["日期"].dt.year.unique().tolist(), reverse=True)
    year = st.sidebar.selectbox("圖表分析年度", years)
    selected = data.loc[data["日期"].dt.year.eq(year)].copy()
    st.subheader(f"{year} 年每月營收趨勢")
    monthly = selected.groupby(selected["日期"].dt.to_period("M"))["銷售額"].sum().reset_index()
    monthly["月份"] = monthly["日期"].astype(str)
    figure = px.line(
        monthly, x="月份", y="銷售額", markers=True, text="銷售額",
        labels={"銷售額": "營收"}, color_discrete_sequence=COLORS,
    )
    figure.update_traces(
        texttemplate="%{y:,.2f}", textposition="top center", cliponaxis=False,
        hovertemplate="月份：%{x}<br>營收：%{y:,.2f}<extra></extra>",
    )
    figure.update_layout(xaxis_type="category", yaxis_tickformat=",.0f")
    chart(figure)
    st.caption("僅顯示有資料的月份。")
    left, right = st.columns(2)
    with left:
        st.subheader("依性別區分營收")
        gender = selected.groupby("性別", as_index=False)["銷售額"].sum().sort_values("銷售額", ascending=False)
        if selected["性別"].eq("未提供").all():
            st.info("尚未提供性別資料，請在欄位對應選擇顧客性別欄位。")
        figure = px.bar(
            gender, x="性別", y="銷售額", color="性別",
            text="銷售額", labels={"銷售額": "營收"},
            color_discrete_sequence=COLORS,
        )
        figure.update_traces(texttemplate="%{y:,.2f}", textposition="outside", cliponaxis=False,
                             hovertemplate="性別：%{x}<br>營收：%{y:,.2f}<extra></extra>")
        figure.update_layout(showlegend=False, yaxis_tickformat=",.0f")
        chart(figure)
    with right:
        st.subheader("依商品分類區分營收")
        categories = selected.groupby("類別", as_index=False)["銷售額"].sum().sort_values("銷售額")
        figure = px.bar(
            categories, x="銷售額", y="類別", orientation="h", text="銷售額",
            labels={"銷售額": "營收", "類別": "商品分類"},
            color_discrete_sequence=COLORS,
        )
        figure.update_traces(
            texttemplate="%{x:,.2f}", textposition="outside", cliponaxis=False,
            hovertemplate="商品分類：%{y}<br>營收：%{x:,.2f}<extra></extra>",
        )
        figure.update_layout(xaxis_tickformat=",.0f")
        chart(figure)


if __name__ == "__main__":
    main()
