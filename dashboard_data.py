"""CSV loading and calculations shared by the Streamlit app and tests."""

from io import BytesIO
import random

import pandas as pd


ALIASES = {
    "gender": ["gender", "sex", "customer_gender", "性別", "顧客性別"],
    "date": ["order_date", "date", "order_purchase_timestamp", "訂單日期", "日期", "交易日期", "下單時間"],
    "amount": ["sales", "revenue", "amount", "total_amount", "銷售額", "營收", "銷售金額", "金額", "小計"],
    "price": ["unit_price", "price", "單價", "商品單價"],
    "quantity": ["quantity", "qty", "數量", "銷售數量"],
    "order": ["order_id", "order_no", "訂單編號", "訂單號碼"],
    "product": ["product_name", "product", "商品名稱", "商品", "品名"],
    "category": ["category", "product_category", "商品類別", "類別", "分類"],
    "platform": ["platform", "channel", "平台", "通路"],
}


def read_csv(payload: bytes) -> pd.DataFrame:
    """Keep IDs as strings and support common Traditional Chinese encodings."""
    last_error = None
    for encoding in ("utf-8-sig", "cp950", "gb18030"):
        try:
            frame = pd.read_csv(BytesIO(payload), encoding=encoding, dtype="string")
            frame.columns = frame.columns.str.strip()
            if frame.empty or len(frame.columns) == 0:
                raise ValueError("CSV 沒有資料列。")
            if frame.columns.duplicated().any():
                raise ValueError("移除欄位名稱前後空白後，出現重複欄位，請先重新命名。")
            return frame
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError("無法辨識編碼，請將 CSV 另存為 UTF-8。") from last_error


def guess_column(columns, field: str) -> str | None:
    lookup = {str(column).strip().casefold(): column for column in columns}
    return next((lookup[name.casefold()] for name in ALIASES[field] if name.casefold() in lookup), None)


def numeric(values: pd.Series) -> pd.Series:
    clean = values.astype("string").str.strip()
    clean = clean.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    clean = clean.str.replace(r"(?i)^([+-]?)(?:NT\$|TWD|USD|RMB|CNY|[$￥¥€£])\s*", r"\1", regex=True)
    clean = clean.str.replace(",", "", regex=False)
    result = pd.to_numeric(clean, errors="coerce")
    return result.mask(result.isin([float("inf"), float("-inf")]))


def normalize(frame: pd.DataFrame, mapping: dict, source: str, platform: str):
    """Each input row is a sales line; amount must be that line's subtotal."""
    if not mapping.get("date"):
        raise ValueError("請選擇日期欄位。")
    if not mapping.get("amount") and not (mapping.get("price") and mapping.get("quantity")):
        raise ValueError("請選擇銷售金額，或同時選擇單價及數量。")

    result = pd.DataFrame(index=frame.index)
    result["日期"] = pd.to_datetime(frame[mapping["date"]], errors="coerce", format="mixed", utc=True).dt.tz_localize(None)
    if mapping.get("amount"):
        result["銷售額"] = numeric(frame[mapping["amount"]])
    else:
        result["銷售額"] = numeric(frame[mapping["price"]]) * numeric(frame[mapping["quantity"]])
    result["銷售額"] = result["銷售額"].mask(result["銷售額"].isin([float("inf"), float("-inf")]))
    result["數量"] = numeric(frame[mapping["quantity"]]) if mapping.get("quantity") else float("nan")

    for field, label, fallback in (
        ("gender", "性別", "未提供"),
        ("order", "訂單編號", pd.NA),
        ("product", "商品", "未提供商品"),
        ("category", "類別", "未分類"),
        ("platform", "平台", platform),
    ):
        values = frame[mapping[field]].astype("string").str.strip().replace("", pd.NA) if mapping.get(field) else pd.Series(pd.NA, index=frame.index, dtype="string")
        result[label] = values.fillna(fallback) if fallback is not pd.NA else values
    result["來源檔案"] = source
    invalid_date = result["日期"].isna()
    invalid_amount = result["銷售額"].isna()
    report = {
        "來源檔案": source,
        "原始列數": len(frame),
        "無效日期": int(invalid_date.sum()),
        "無效金額": int(invalid_amount.sum()),
        "排除列數": int((invalid_date | invalid_amount).sum()),
    }
    return result.loc[~(invalid_date | invalid_amount)].reset_index(drop=True), report


def summarize(frame: pd.DataFrame) -> dict:
    known_orders = frame.dropna(subset=["訂單編號"])
    orders = len(known_orders[["平台", "訂單編號"]].drop_duplicates())
    return {
        "revenue": float(frame["銷售額"].sum()),
        "orders": orders,
        "aov": float(known_orders["銷售額"].sum() / orders) if orders else None,
        "quantity": float(frame["數量"].sum()) if frame["數量"].notna().all() else None,
        "missing_orders": int(frame["訂單編號"].isna().sum()),
    }


def demo_files() -> list[tuple[str, pd.DataFrame]]:
    rng = random.Random(42)
    products = [("無線耳機", "3C 配件", 1290), ("行動電源", "3C 配件", 690), ("保溫杯", "生活用品", 490), ("收納盒", "生活用品", 250), ("運動上衣", "服飾", 590), ("帆布袋", "服飾", 350)]
    files = []
    for index, platform in enumerate(("蝦皮", "momo", "PChome", "品牌官網"), 1):
        records = []
        for number in range(160):
            product, category, price = rng.choice(products)
            quantity = rng.randint(1, 5)
            records.append({
                "order_date": (pd.Timestamp("2025-01-01") + pd.Timedelta(days=rng.randrange(545))).date().isoformat(),
                "order_id": f"{index}-{number:04d}",
                "platform": platform, "product_name": product, "category": category,
                "gender": rng.choice(["男性", "女性"]),
                "quantity": quantity, "unit_price": price, "sales": quantity * price,
            })
        files.append((f"demo_{index}.csv", pd.DataFrame(records).astype("string")))
    return files
