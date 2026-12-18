import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from prophet import Prophet
import numpy as np
import os
import re
import io
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────
TEMPLATE_HEADERS = ["date", "product", "qty_sold", "unit"]
MIN_HISTORY_DAYS = 14  # minimum distinct days of history before we trust a forecast for a product

COLUMN_SYNONYMS = {
    "date": {"date", "sale_date", "transaction_date", "sold_on", "day"},
    "product": {"product", "item", "product_name", "item_name", "sku", "product_name_"},
    "qty_sold": {"qty_sold", "qty", "quantity", "units_sold", "quantity_sold", "units", "sold_qty"},
    "unit": {"unit", "uom", "measure", "units_of_measure"},
}

AP_HOLIDAYS = pd.DataFrame({
    "holiday": ["Sankranti", "Sankranti2", "Ugadi", "Vinayaka",
                "Dussehra", "Diwali", "Karthika", "Christmas"],
    "ds": pd.to_datetime([
        "2023-01-14", "2023-01-15", "2023-03-22", "2023-08-19",
        "2023-10-24", "2023-11-12", "2023-11-27", "2023-12-25"
    ]),
    "lower_window": [0] * 8,
    "upper_window": [1] * 8,
})


# ─────────────────────────────────────
#  DEMO DATA GENERATION (unchanged logic, only used in Demo mode)
# ─────────────────────────────────────
def generate_demo_data():
    """Generate sample sales data for the demo store.
    Always ends YESTERDAY (relative to whenever this runs), so the AI
    Forecast page's "next 7 days" lines up with real upcoming dates
    instead of a date baked in at build time."""
    import random
    random.seed(42)
    np.random.seed(42)

    products = {
        "Rice (kg)":            {"base": 120, "unit": "kg"},
        "Wheat Flour (kg)":     {"base": 60,  "unit": "kg"},
        "Tomatoes (kg)":        {"base": 45,  "unit": "kg"},
        "Onions (kg)":          {"base": 55,  "unit": "kg"},
        "Green Chillies (kg)":  {"base": 20,  "unit": "kg"},
        "Sunflower Oil (L)":    {"base": 35,  "unit": "L"},
        "Sugar (kg)":           {"base": 40,  "unit": "kg"},
        "Dal (Toor) (kg)":      {"base": 30,  "unit": "kg"},
        "Potatoes (kg)":        {"base": 50,  "unit": "kg"},
        "Eggs (tray)":          {"base": 25,  "unit": "tray"},
    }
    # Same month/day each year, as a stand-in for recurring festival demand —
    # these are approximate, since several Indian festivals actually move
    # with the lunar calendar year to year.
    festivals = {
        (1, 14): 1.8, (1, 15): 1.6, (3, 25): 1.5, (4, 14): 1.4,
        (8, 19): 1.5, (10, 2): 1.6, (11, 1): 1.7, (11, 12): 1.4, (12, 25): 1.3,
    }
    end_date = datetime.combine(datetime.today().date() - timedelta(days=1), datetime.min.time())
    start_date = end_date - timedelta(days=545)  # about 18 months of history, same span as before
    records = []
    current = start_date
    while current <= end_date:
        salary_boost = 1.3 if current.day <= 7 else 1.0
        weekend_boost = 1.2 if current.weekday() >= 5 else 1.0
        festival_boost = festivals.get((current.month, current.day), 1.0)
        summer_factor = 0.85 if current.month in [4, 5, 6] else 1.0
        monsoon_factor = 1.15 if current.month in [7, 8, 9] else 1.0
        for product, info in products.items():
            combined = (info["base"] * salary_boost * weekend_boost *
                        festival_boost * summer_factor * monsoon_factor)
            noise = np.random.normal(1.0, 0.15)
            final = max(1, round(combined * noise, 1))
            records.append({"date": current.strftime("%Y-%m-%d"), "product": product,
                             "qty_sold": final, "unit": info["unit"]})
        current += timedelta(days=1)
    df = pd.DataFrame(records)
    df.to_csv("sales_data.csv", index=False)
    return df


# ─────────────────────────────────────
#  SHARED FORECAST LOGIC
#  Used by BOTH demo mode and uploaded-data mode.
#  Takes a clean sales dataframe in memory, returns results in memory.
#  Does NOT write to disk — the caller decides whether to persist.
# ─────────────────────────────────────
def compute_forecast(sales_df, min_history_days=MIN_HISTORY_DAYS):
    forecast_results = []
    skipped = []
    for product in sales_df["product"].unique():
        pdf = (sales_df[sales_df["product"] == product][["date", "qty_sold"]]
               .rename(columns={"date": "ds", "qty_sold": "y"}))
        if pdf["ds"].nunique() < min_history_days:
            skipped.append((product, pdf["ds"].nunique()))
            continue
        model = Prophet(holidays=AP_HOLIDAYS, yearly_seasonality=True,
                         weekly_seasonality=True, daily_seasonality=False,
                         changepoint_prior_scale=0.05)
        model.fit(pdf)
        future = model.make_future_dataframe(periods=7)
        forecast = model.predict(future)
        next7 = forecast.tail(7)[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        next7["product"] = product
        next7["yhat"] = next7["yhat"].clip(lower=0).round(1)
        next7["yhat_lower"] = next7["yhat_lower"].clip(lower=0).round(1)
        next7["yhat_upper"] = next7["yhat_upper"].clip(lower=0).round(1)
        forecast_results.append(next7)

    if not forecast_results:
        return pd.DataFrame(columns=["ds", "yhat", "yhat_lower", "yhat_upper", "product"]), \
               pd.DataFrame(columns=["product", "recommended_order_qty", "unit",
                                      "safety_buffer_10pct", "order_with_buffer"]), skipped

    all_f = pd.concat(forecast_results, ignore_index=True)
    units = sales_df.drop_duplicates("product")[["product", "unit"]]
    weekly_order = (all_f.groupby("product")["yhat"].sum().round(1).reset_index()
                    .rename(columns={"yhat": "recommended_order_qty"}))
    weekly_order = weekly_order.merge(units, on="product")
    weekly_order["safety_buffer_10pct"] = (weekly_order["recommended_order_qty"] * 0.10).round(1)
    weekly_order["order_with_buffer"] = (weekly_order["recommended_order_qty"] * 1.10).round(1)
    return all_f, weekly_order, skipped


def _demo_is_stale():
    """True if the cached demo data doesn't end at (today - 1 day) — e.g. the
    app has been running for a day or more since it last regenerated."""
    if not os.path.exists("sales_data.csv"):
        return True
    try:
        last = pd.to_datetime(pd.read_csv("sales_data.csv", usecols=["date"])["date"]).max()
        expected = pd.Timestamp(datetime.today().date() - timedelta(days=1))
        return last.normalize() != expected
    except Exception:
        return True


def load_demo():
    """Demo data is public/synthetic, so caching it to disk is fine and makes
    reloads instant — but it's regenerated once a day so "next 7 days" in the
    AI Forecast page always lines up with real upcoming dates."""
    if _demo_is_stale():
        with st.spinner("Refreshing the demo store's data... (~1-2 mins)"):
            sales_df_gen = generate_demo_data()
            all_f, weekly_order, _ = compute_forecast(sales_df_gen)
            all_f.to_csv("forecast_output.csv", index=False)
            weekly_order.to_csv("weekly_order.csv", index=False)
        st.rerun()
    sales = pd.read_csv("sales_data.csv")
    sales["date"] = pd.to_datetime(sales["date"], errors="coerce")
    forecast = pd.read_csv("forecast_output.csv")
    forecast["ds"] = pd.to_datetime(forecast["ds"], errors="coerce")
    orders = pd.read_csv("weekly_order.csv")
    return sales, forecast, orders


# ─────────────────────────────────────
#  TEMPLATE BUILDER
# ─────────────────────────────────────
def build_template_xlsx():
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sales Data"
    ws.append(["date", "product", "qty_sold", "unit"])
    ws.append(["2026-11-01", "Rice", 12, "kg"])
    ws.append(["2026-11-01", "Sugar", 5, "kg"])
    ws.append(["2026-11-02", "Rice", 9, "kg"])
    widths = [14, 22, 12, 10]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[chr(64 + i)].width = w

    info = wb.create_sheet("Instructions")
    lines = [
        "How to fill this sheet",
        "",
        "One row = one product sold on one day. If you sold the same product more",
        "than once in a day, you can either add one row per sale or one row with the",
        "day's total quantity — both work, the tool adds same-day same-product rows together.",
        "",
        "date      — the day of sale. Any clear format works, e.g. 2026-11-01 or 01/11/2026.",
        "product   — the product name. Use the SAME name every time for the same product",
        "            (e.g. always 'Rice', not 'Rice' one day and 'rice bag' another).",
        "qty_sold  — how many units were sold that day. Numbers only.",
        "unit      — kg, L, pcs, tray, etc. Optional — leave blank if unsure.",
        "",
        "The more days of history you provide, the better the forecast. At least",
        f"{MIN_HISTORY_DAYS} different days per product are needed before this tool will",
        "forecast that product; products with less history will still show in sales",
        "trends, just not in the AI forecast or the weekly order recommendation.",
        "",
        "Do not rename the column headers (date, product, qty_sold, unit) in Sheet 1.",
    ]
    for i, line in enumerate(lines, start=1):
        info.cell(row=i, column=1, value=line)
    info.column_dimensions["A"].width = 90

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ─────────────────────────────────────
#  UPLOAD PARSING + VALIDATION
# ─────────────────────────────────────
def _norm(h):
    return re.sub(r"[\s_]+", "_", str(h).strip().lower())


def _map_columns(cols):
    norm_cols = {c: _norm(c) for c in cols}
    mapping = {}
    for canonical, synonyms in COLUMN_SYNONYMS.items():
        for orig, norm in norm_cols.items():
            if norm in synonyms:
                mapping[canonical] = orig
                break
    return mapping


def _parse_date_cell(v):
    if isinstance(v, (pd.Timestamp, datetime)):
        return pd.Timestamp(v).normalize(), False
    if isinstance(v, (int, float)) and not pd.isna(v):
        try:
            return (pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(v))), False
        except Exception:
            return None, False
    t = str(v).strip()
    m = re.match(r"^(\d{4})[/-](\d{1,2})[/-](\d{1,2})$", t)
    if m:
        try:
            return pd.Timestamp(year=int(m[1]), month=int(m[2]), day=int(m[3])), False
        except Exception:
            return None, False
    m = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})$", t)
    if m:
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        y += 2000 if y < 100 else 0
        ambiguous = a <= 12 and b <= 12 and a != b
        day, mon = (a, b) if b <= 12 else (b, a)  # day-first, as in India
        try:
            return pd.Timestamp(year=y, month=mon, day=day), ambiguous
        except Exception:
            return None, False
    return None, False


def _parse_qty_cell(v):
    if isinstance(v, (int, float)) and not pd.isna(v):
        return float(v)
    t = re.sub(r"[^0-9.]", "", str(v))
    if t in ("", ".") or t.count(".") > 1:
        return None
    try:
        return float(t)
    except Exception:
        return None


def parse_uploaded_file(upload):
    """Returns (clean_df, report) where report has counts and warnings.
    Raises ValueError with a human-readable message if the file can't be used at all."""
    name = upload.name.lower()
    try:
        if name.endswith(".csv"):
            raw = pd.read_csv(upload, dtype=object)
        else:
            raw = pd.read_excel(upload, sheet_name=0, dtype=object)
    except Exception as e:
        raise ValueError(f"Could not open this file: {e}")

    if raw.empty:
        raise ValueError("The file has no rows.")

    mapping = _map_columns(raw.columns)
    missing = [c for c in ("date", "product", "qty_sold") if c not in mapping]
    if missing:
        raise ValueError(
            "Could not find a column for: " + ", ".join(missing) +
            ". Columns found in your file: " + ", ".join(str(c) for c in raw.columns) +
            ". Please use the template's column names (date, product, qty_sold, unit)."
        )

    total_rows = len(raw)
    dates, ambiguous_count = [], 0
    for v in raw[mapping["date"]]:
        d, amb = _parse_date_cell(v)
        dates.append(d)
        ambiguous_count += int(amb)
    qtys = [_parse_qty_cell(v) for v in raw[mapping["qty_sold"]]]
    products = [str(v).strip() if pd.notna(v) else "" for v in raw[mapping["product"]]]
    units = (raw[mapping["unit"]].astype(str).str.strip() if "unit" in mapping
             else pd.Series(["units"] * total_rows))

    clean = pd.DataFrame({"date": dates, "product": products, "qty_sold": qtys, "unit": units})
    bad_date = clean["date"].isna().sum()
    bad_qty = clean["qty_sold"].isna().sum() + (clean["qty_sold"].fillna(0) <= 0).sum()
    bad_product = (clean["product"] == "").sum()

    valid = clean.dropna(subset=["date", "qty_sold"])
    valid = valid[(valid["product"] != "") & (valid["qty_sold"] > 0)]
    valid = (valid.groupby(["date", "product"], as_index=False)
             .agg(qty_sold=("qty_sold", "sum"), unit=("unit", "first")))
    valid["unit"] = valid["unit"].replace("", "units").fillna("units")

    report = {
        "total_rows": total_rows,
        "kept_rows": len(valid),
        "dropped_rows": total_rows - len(valid),
        "bad_date": int(bad_date), "bad_qty": int(bad_qty), "bad_product": int(bad_product),
        "ambiguous_dates": ambiguous_count,
        "products": sorted(valid["product"].unique()) if len(valid) else [],
        "date_min": valid["date"].min() if len(valid) else None,
        "date_max": valid["date"].max() if len(valid) else None,
    }
    if len(valid):
        hist = valid.groupby("product")["date"].nunique()
        report["short_history"] = sorted(hist[hist < MIN_HISTORY_DAYS].index.tolist())
    else:
        report["short_history"] = []
    return valid, report


# ═════════════════════════════════════
#  PAGE CONFIG
# ═════════════════════════════════════
st.set_page_config(
    page_title="StockSense — Namburi AI Consulting",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background-color: #f5f5f0; }
  [data-testid="stSidebar"] { background-color: #1a2744; }
  [data-testid="stSidebar"] * { color: #ffffff !important; }
  .metric-card { background: white; border-radius: 10px; padding: 1.2rem 1.5rem;
      border-left: 4px solid #c9a84c; margin-bottom: 0.5rem; }
  .metric-value { font-size: 2rem; font-weight: 700; color: #1a2744; }
  .metric-label { font-size: 0.85rem; color: #666; margin-top: 2px; }
  .whatsapp-box { background: #e9fbe5; border-radius: 12px; padding: 1.2rem 1.5rem;
      border: 1px solid #b0e0a8; font-family: monospace; font-size: 0.95rem;
      line-height: 1.7; color: #1a1a1a; }
  .section-header { color: #1a2744; font-weight: 700; font-size: 1.1rem;
      border-bottom: 2px solid #c9a84c; padding-bottom: 6px; margin: 1.2rem 0 1rem 0; }
  .brand-header { background: #1a2744; color: white; padding: 1rem 1.5rem;
      border-radius: 10px; margin-bottom: 1.5rem; }
  .data-note { background:#fff8e6; border:1px solid #e8d79a; border-radius:8px;
      padding:0.8rem 1.1rem; font-size:0.85rem; color:#5a4a1a; margin-bottom:1rem; }
</style>
""", unsafe_allow_html=True)

if "data_source" not in st.session_state:
    st.session_state.data_source = "Demo store"
if "my_data" not in st.session_state:
    st.session_state.my_data = None  # holds (sales_df, forecast_df, orders_df, skipped) once uploaded + confirmed

data_ok = False
sales_df = forecast_df = orders_df = None
skipped_products = []

# ═════════════════════════════════════
#  SIDEBAR
# ═════════════════════════════════════
with st.sidebar:
    st.markdown("### 📦 StockSense")
    st.markdown("*AI Inventory Intelligence*")
    st.markdown("---")

    st.markdown("**Data source**")
    st.session_state.data_source = st.radio(
        "Data source", ["Demo store", "My own data"],
        index=0 if st.session_state.data_source == "Demo store" else 1,
        label_visibility="collapsed",
    )
    st.markdown("---")

    if st.session_state.data_source == "Demo store":
        sales_df, forecast_df, orders_df = load_demo()
        data_ok = True
        store_name_default, owner_name_default = "Sri Lakshmi Stores", "Ravi Kumar"

    else:
        st.download_button(
            "⬇️ Download the data template",
            data=build_template_xlsx(),
            file_name="stocksense_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            help="Fill this in with your own sales history, then upload it below.",
        )
        up = st.file_uploader("Upload your sales file (.xlsx or .csv)", type=["xlsx", "csv"])

        if up is not None:
            try:
                clean, report = parse_uploaded_file(up)
                st.markdown(
                    f'<div class="data-note">Read {report["total_rows"]} rows — '
                    f'{report["kept_rows"]} usable, {report["dropped_rows"]} skipped '
                    f'(bad date: {report["bad_date"]}, bad quantity: {report["bad_qty"]}, '
                    f'blank product: {report["bad_product"]}).'
                    + (f' {report["ambiguous_dates"]} dates could be read two ways — '
                       'double check a few against your records.' if report["ambiguous_dates"] else '')
                    + '</div>', unsafe_allow_html=True)
                if report["kept_rows"] == 0:
                    st.error("No usable rows were found. Please check the file matches the template.")
                else:
                    st.caption(f"Products found: {', '.join(report['products'])}")
                    if report["short_history"]:
                        st.caption(
                            f"Not enough history yet to forecast: {', '.join(report['short_history'])} "
                            f"(need at least {MIN_HISTORY_DAYS} different days each). "
                            "They'll still show up in Sales Trends."
                        )
                    if st.button("Use this data", type="primary"):
                        with st.spinner("Running the AI forecast on your data..."):
                            f_df, o_df, skipped = compute_forecast(clean)
                        st.session_state.my_data = (clean, f_df, o_df, skipped)
                        st.success("Done — your dashboard below now reflects your own data.")
            except ValueError as e:
                st.error(str(e))

        if st.session_state.my_data is not None:
            sales_df, forecast_df, orders_df, skipped_products = st.session_state.my_data
            data_ok = True
            store_name_default, owner_name_default = "", ""
        else:
            st.info("Upload your sales file above, then click **Use this data**, to see your own dashboard.")

    st.markdown("---")

    if data_ok:
        page = st.radio("Navigate", ["Overview", "Sales Trends", "AI Forecast", "WhatsApp Preview"],
                         label_visibility="collapsed")
        st.markdown("---")
        st.markdown("**Store details**")
        store_name = st.text_input("Store name", value=store_name_default)
        owner_name = st.text_input("Owner name", value=owner_name_default)
        st.markdown("---")
        all_products = sorted(sales_df["product"].unique())
        selected_product = st.selectbox("Select product", all_products)

    st.markdown("---")
    st.markdown(
        "<small>Powered by **Namburi AI Consulting**<br>"
        "linkedin.com/in/venkatanamburi</small>",
        unsafe_allow_html=True
    )
    if st.session_state.data_source == "My own data":
        st.markdown(
            "<small>Your uploaded data stays in this browser session only — "
            "it is never saved to a shared file, and disappears when you close this tab.</small>",
            unsafe_allow_html=True
        )

# ═════════════════════════════════════
#  HEADER
# ═════════════════════════════════════
st.markdown(f"""
<div class="brand-header">
  <span style="font-size:1.4rem;font-weight:700;">📦 StockSense</span>
  <span style="color:#c9a84c;margin-left:12px;font-size:0.95rem;">
      AI-Powered Inventory Intelligence
  </span>
  <span style="float:right;font-size:0.85rem;color:#aaa;">
      {datetime.today().strftime("%A, %d %B %Y")}
  </span>
</div>
""", unsafe_allow_html=True)

if not data_ok:
    st.stop()

if not store_name:
    store_name = "Your Store"
if not owner_name:
    owner_name = "Owner"

# ═════════════════════════════════════
#  PAGE 1 — OVERVIEW
# ═════════════════════════════════════
if page == "Overview":
    st.markdown(f"### Welcome, {owner_name} · {store_name}")
    st.markdown("Your AI is analysing sales patterns and preparing this week's recommendations.")

    last_30 = sales_df[sales_df["date"] >= sales_df["date"].max() - timedelta(days=30)]
    prev_30 = sales_df[(sales_df["date"] >= sales_df["date"].max() - timedelta(days=60)) &
                        (sales_df["date"] < sales_df["date"].max() - timedelta(days=30))]

    total_sales_last = round(last_30["qty_sold"].sum())
    total_sales_prev = round(prev_30["qty_sold"].sum())
    growth = round(((total_sales_last - total_sales_prev) / total_sales_prev) * 100, 1) if total_sales_prev else 0.0
    wastage_saved = round(total_sales_last * 0.28)
    weekly_items = len(orders_df)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{total_sales_last:,}</div>'
                     '<div class="metric-label">Units sold (last 30 days)</div></div>', unsafe_allow_html=True)
    with col2:
        arrow = "▲" if growth >= 0 else "▼"
        color = "#1a7a3c" if growth >= 0 else "#c0392b"
        st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:{color};">'
                     f'{arrow} {abs(growth)}%</div><div class="metric-label">vs previous 30 days</div></div>',
                     unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{wastage_saved:,}</div>'
                     '<div class="metric-label">Units wastage prevented (est.)</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{weekly_items}</div>'
                     "<div class=\"metric-label\">Products in this week's order</div></div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-header">Top products — last 30 days</div>', unsafe_allow_html=True)
    product_totals = (last_30.groupby("product")["qty_sold"].sum().round(1).reset_index()
                       .sort_values("qty_sold", ascending=True))
    fig = px.bar(product_totals, x="qty_sold", y="product", orientation="h", color="qty_sold",
                 color_continuous_scale=[[0, "#b5d4f4"], [1, "#1a2744"]], labels={"qty_sold": "Qty sold", "product": ""})
    fig.update_layout(showlegend=False, coloraxis_showscale=False, plot_bgcolor="white",
                       paper_bgcolor="white", margin=dict(l=10, r=10, t=10, b=10), height=320)
    fig.update_traces(marker_line_width=0)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-header">This week\'s AI order recommendation</div>', unsafe_allow_html=True)
    if orders_df.empty:
        st.info("No product yet has enough history for a forecast-based order recommendation.")
    else:
        display_orders = orders_df[["product", "recommended_order_qty", "safety_buffer_10pct",
                                     "order_with_buffer", "unit"]].copy()
        display_orders.columns = ["Product", "Base forecast", "+10% buffer", "Final order qty", "Unit"]
        st.dataframe(display_orders, use_container_width=True, hide_index=True)

# ═════════════════════════════════════
#  PAGE 2 — SALES TRENDS
# ═════════════════════════════════════
elif page == "Sales Trends":
    st.markdown(f"### Sales trend — {selected_product}")
    product_data = sales_df[sales_df["product"] == selected_product].copy()
    product_data["week"] = product_data["date"].dt.to_period("W").apply(lambda r: r.start_time)
    weekly = product_data.groupby("week")["qty_sold"].sum().reset_index()
    weekly.columns = ["Week", "Qty sold"]

    fig = px.line(weekly, x="Week", y="Qty sold", title=f"Weekly sales — {selected_product}",
                  color_discrete_sequence=["#1a2744"])
    fig.add_scatter(x=weekly["Week"], y=weekly["Qty sold"], mode="markers",
                     marker=dict(color="#c9a84c", size=5), showlegend=False)
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", hovermode="x unified",
                       margin=dict(l=10, r=10, t=40, b=10), height=380)
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-header">Monthly breakdown</div>', unsafe_allow_html=True)
    product_data["month"] = product_data["date"].dt.to_period("M").astype(str)
    monthly = product_data.groupby("month")["qty_sold"].agg(["sum", "mean", "max"]).round(1).reset_index()
    monthly.columns = ["Month", "Total sold", "Daily avg", "Peak day"]
    st.dataframe(monthly, use_container_width=True, hide_index=True)

# ═════════════════════════════════════
#  PAGE 3 — AI FORECAST
# ═════════════════════════════════════
elif page == "AI Forecast":
    st.markdown(f"### AI demand forecast — {selected_product}")
    st.caption("Forecast generated by Meta Prophet · trained on your sales history")

    if selected_product in [p for p, _ in skipped_products] or forecast_df[forecast_df["product"] == selected_product].empty:
        st.info(f"Not enough history for {selected_product} yet — add at least "
                f"{MIN_HISTORY_DAYS} different days of sales for this product and re-upload.")
    else:
        product_forecast = forecast_df[forecast_df["product"] == selected_product].copy()
        historical = sales_df[sales_df["product"] == selected_product][["date", "qty_sold"]].copy()
        historical.columns = ["ds", "y"]
        cutoff = historical["ds"].max()
        hist_plot = historical[historical["ds"] >= cutoff - timedelta(days=60)]
        fore_plot = product_forecast[product_forecast["ds"] > cutoff]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist_plot["ds"], y=hist_plot["y"], name="Actual sales",
                                  line=dict(color="#1a2744", width=2), mode="lines"))
        fig.add_trace(go.Scatter(
            x=pd.concat([fore_plot["ds"], fore_plot["ds"].iloc[::-1]]),
            y=pd.concat([fore_plot["yhat_upper"], fore_plot["yhat_lower"].iloc[::-1]]),
            fill="toself", fillcolor="rgba(201,168,76,0.15)", line=dict(color="rgba(255,255,255,0)"),
            name="Confidence range", showlegend=True))
        fig.add_trace(go.Scatter(x=fore_plot["ds"], y=fore_plot["yhat"], name="AI forecast",
                                  line=dict(color="#c9a84c", width=3, dash="dot"),
                                  mode="lines+markers", marker=dict(size=8, color="#c9a84c")))
        fig.add_shape(type="line", x0=cutoff, x1=cutoff, y0=0, y1=1, xref="x", yref="paper",
                      line=dict(color="#aaa", dash="dash", width=1.5))
        fig.add_annotation(x=cutoff, y=1, xref="x", yref="paper", text="Forecast starts",
                            showarrow=False, xanchor="left", font=dict(color="#888", size=11), bgcolor="white")
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", hovermode="x unified",
                           legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left"),
                           margin=dict(l=10, r=10, t=50, b=10), height=400, yaxis_title="Quantity", xaxis_title="")
        fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
        fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-header">Next 7 days — daily forecast</div>', unsafe_allow_html=True)
        daily_table = fore_plot[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        daily_table.columns = ["Date", "Expected demand", "Low estimate", "High estimate"]
        daily_table["Date"] = daily_table["Date"].dt.strftime("%a %d %b")
        st.dataframe(daily_table, use_container_width=True, hide_index=True)

# ═════════════════════════════════════
#  PAGE 4 — WHATSAPP PREVIEW
# ═════════════════════════════════════
elif page == "WhatsApp Preview":
    st.markdown("### WhatsApp order alert preview")
    st.caption("This is the exact message your retailer receives every Sunday evening at 6:00 PM.")

    if orders_df.empty:
        st.info("No order recommendation yet — upload more history to generate one.")
    else:
        next_sunday = datetime.today() + timedelta(days=(6 - datetime.today().weekday()))
        week_str = next_sunday.strftime("%d %B %Y")
        lines = [f"📦 *StockSense Weekly Order*", f"📅 Week of {week_str}", f"🏪 {store_name}",
                 "", "*Recommended order quantities:*", ""]
        for _, row in orders_df.iterrows():
            lines.append(f"• {row['product']}: *{row['order_with_buffer']} {row['unit']}*")
        lines += ["", "✅ Includes 10% safety buffer", "🤖 Generated by StockSense AI",
                  "📞 Questions? Call Namburi AI Consulting"]
        message = "\n".join(lines)
        bubble_html = re.sub(r'\*([^*]+)\*', r'<b>\1</b>', message.replace("\n", "<br>"))
        st.markdown(f'<div class="whatsapp-box">{bubble_html}</div>', unsafe_allow_html=True)
        st.markdown("---")
        with st.expander("Copy plain text version"):
            st.code(message, language=None)

    st.markdown('<div class="section-header">How this gets delivered</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Every Sunday**\n\nn8n automation triggers at 6:00 PM")
    with col2:
        st.markdown("**AI summarises**\n\nGemini converts numbers to plain language")
    with col3:
        st.markdown("**Retailer receives**\n\nWhatsApp message on their phone — no app needed")
