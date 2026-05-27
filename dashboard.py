import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from prophet import Prophet
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────
#  AUTO DATA GENERATION
#  Runs automatically on Streamlit Cloud
#  if CSV files don't exist yet
# ─────────────────────────────────────

def generate_data():
    """Generate sample sales data if not present."""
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

    festivals = {
        (1,14):1.8,(1,15):1.6,(3,25):1.5,(4,14):1.4,
        (8,19):1.5,(10,2):1.6,(11,1):1.7,(11,12):1.4,(12,25):1.3,
    }

    start_date = datetime(2023, 1, 1)
    end_date   = datetime(2024, 6, 30)
    records    = []
    current    = start_date

    while current <= end_date:
        salary_boost   = 1.3 if current.day <= 7 else 1.0
        weekend_boost  = 1.2 if current.weekday() >= 5 else 1.0
        festival_boost = festivals.get((current.month, current.day), 1.0)
        summer_factor  = 0.85 if current.month in [4,5,6] else 1.0
        monsoon_factor = 1.15 if current.month in [7,8,9] else 1.0

        for product, info in products.items():
            combined = (info["base"] * salary_boost * weekend_boost *
                        festival_boost * summer_factor * monsoon_factor)
            noise    = np.random.normal(1.0, 0.15)
            final    = max(1, round(combined * noise, 1))
            records.append({
                "date": current.strftime("%Y-%m-%d"),
                "product": product,
                "qty_sold": final,
                "unit": info["unit"],
            })
        current += timedelta(days=1)

    df = pd.DataFrame(records)
    df.to_csv("sales_data.csv", index=False)
    return df


def generate_forecast(sales_df):
    """Run Prophet forecast if not present."""
    ap_holidays = pd.DataFrame({
        "holiday": ["Sankranti","Sankranti2","Ugadi","Vinayaka",
                    "Dussehra","Diwali","Karthika","Christmas"],
        "ds": pd.to_datetime([
            "2023-01-14","2023-01-15","2023-03-22","2023-08-19",
            "2023-10-24","2023-11-12","2023-11-27","2023-12-25"
        ]),
        "lower_window": [0]*8,
        "upper_window": [1]*8,
    })

    forecast_results = []
    for product in sales_df["product"].unique():
        pdf = (sales_df[sales_df["product"]==product]
               [["date","qty_sold"]]
               .rename(columns={"date":"ds","qty_sold":"y"}))
        model = Prophet(holidays=ap_holidays, yearly_seasonality=True,
                        weekly_seasonality=True, daily_seasonality=False,
                        changepoint_prior_scale=0.05)
        model.fit(pdf)
        future   = model.make_future_dataframe(periods=7)
        forecast = model.predict(future)
        next7    = forecast.tail(7)[["ds","yhat","yhat_lower","yhat_upper"]]
        next7["product"] = product
        next7["yhat"]       = next7["yhat"].clip(lower=0).round(1)
        next7["yhat_lower"] = next7["yhat_lower"].clip(lower=0).round(1)
        next7["yhat_upper"] = next7["yhat_upper"].clip(lower=0).round(1)
        forecast_results.append(next7)

    all_f = pd.concat(forecast_results, ignore_index=True)
    all_f.to_csv("forecast_output.csv", index=False)

    units        = sales_df.drop_duplicates("product")[["product","unit"]]
    weekly_order = (all_f.groupby("product")["yhat"].sum()
                    .round(1).reset_index()
                    .rename(columns={"yhat":"recommended_order_qty"}))
    weekly_order = weekly_order.merge(units, on="product")
    weekly_order["safety_buffer_10pct"] = (weekly_order["recommended_order_qty"]*0.10).round(1)
    weekly_order["order_with_buffer"]   = (weekly_order["recommended_order_qty"]*1.10).round(1)
    weekly_order.to_csv("weekly_order.csv", index=False)
    return all_f, weekly_order


# Run auto-generation if files missing
if not os.path.exists("sales_data.csv"):
    with st.spinner("Setting up StockSense for the first time... (~2 mins)"):
        sales_df_gen = generate_data()
        generate_forecast(sales_df_gen)
    st.success("Setup complete! Loading your dashboard...")
    st.rerun()

# ─────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────
st.set_page_config(
    page_title="StockSense — Namburi AI Consulting",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────
#  CUSTOM CSS  (navy / gold theme)
# ─────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background-color: #f5f5f0; }
  [data-testid="stSidebar"] { background-color: #1a2744; }
  [data-testid="stSidebar"] * { color: #ffffff !important; }
  .metric-card {
      background: white;
      border-radius: 10px;
      padding: 1.2rem 1.5rem;
      border-left: 4px solid #c9a84c;
      margin-bottom: 0.5rem;
  }
  .metric-value { font-size: 2rem; font-weight: 700; color: #1a2744; }
  .metric-label { font-size: 0.85rem; color: #666; margin-top: 2px; }
  .whatsapp-box {
      background: #e9fbe5;
      border-radius: 12px;
      padding: 1.2rem 1.5rem;
      border: 1px solid #b0e0a8;
      font-family: monospace;
      font-size: 0.95rem;
      line-height: 1.7;
      color: #1a1a1a;
  }
  .section-header {
      color: #1a2744;
      font-weight: 700;
      font-size: 1.1rem;
      border-bottom: 2px solid #c9a84c;
      padding-bottom: 6px;
      margin: 1.2rem 0 1rem 0;
  }
  .brand-header {
      background: #1a2744;
      color: white;
      padding: 1rem 1.5rem;
      border-radius: 10px;
      margin-bottom: 1.5rem;
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────
#  LOAD DATA
# ─────────────────────────────────────
@st.cache_data
def load_data():
    sales    = pd.read_csv("sales_data.csv", parse_dates=["date"])
    forecast = pd.read_csv("forecast_output.csv", parse_dates=["ds"])
    orders   = pd.read_csv("weekly_order.csv")
    return sales, forecast, orders

try:
    sales_df, forecast_df, orders_df = load_data()
    data_ok = True
except FileNotFoundError:
    data_ok = False


# ─────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────
with st.sidebar:
    st.markdown("### 📦 StockSense")
    st.markdown("*AI Inventory Intelligence*")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["Overview", "Sales Trends", "AI Forecast", "WhatsApp Preview"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    if data_ok:
        st.markdown("**Store details**")
        store_name = st.text_input("Store name", value="Sri Lakshmi Stores")
        owner_name = st.text_input("Owner name", value="Ravi Kumar")
        st.markdown("---")
        all_products = sorted(sales_df["product"].unique())
        selected_product = st.selectbox("Select product", all_products)

    st.markdown("---")
    st.markdown(
        "<small>Powered by **Namburi AI Consulting**<br>"
        "linkedin.com/in/venkatanamburi</small>",
        unsafe_allow_html=True
    )


# ─────────────────────────────────────
#  HEADER
# ─────────────────────────────────────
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
    st.error(
        "Data files not found. Please run `create_data.py` and "
        "`forecast.py` first, then refresh this page."
    )
    st.stop()


# ─────────────────────────────────────
#  PAGE 1 — OVERVIEW
# ─────────────────────────────────────
if page == "Overview":

    st.markdown(f"### Welcome, {owner_name} · {store_name}")
    st.markdown(
        "Your AI is analysing sales patterns and preparing this week's "
        "recommendations."
    )

    # KPI metrics
    last_30 = sales_df[
        sales_df["date"] >= sales_df["date"].max() - timedelta(days=30)
    ]
    prev_30 = sales_df[
        (sales_df["date"] >= sales_df["date"].max() - timedelta(days=60)) &
        (sales_df["date"] <  sales_df["date"].max() - timedelta(days=30))
    ]

    total_sales_last = round(last_30["qty_sold"].sum())
    total_sales_prev = round(prev_30["qty_sold"].sum())
    growth = round(((total_sales_last - total_sales_prev) /
                    total_sales_prev) * 100, 1)

    top_product = (
        last_30.groupby("product")["qty_sold"].sum().idxmax()
    )
    wastage_saved = round(total_sales_last * 0.28)
    weekly_items  = len(orders_df)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_sales_last:,}</div>
            <div class="metric-label">Units sold (last 30 days)</div>
        </div>""", unsafe_allow_html=True)

    with col2:
        arrow = "▲" if growth >= 0 else "▼"
        color = "#1a7a3c" if growth >= 0 else "#c0392b"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:{color};">
                {arrow} {abs(growth)}%
            </div>
            <div class="metric-label">vs previous 30 days</div>
        </div>""", unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{wastage_saved:,}</div>
            <div class="metric-label">Units wastage prevented (est.)</div>
        </div>""", unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{weekly_items}</div>
            <div class="metric-label">Products in this week's order</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Sales by product — last 30 days bar chart
    st.markdown(
        '<div class="section-header">Top products — last 30 days</div>',
        unsafe_allow_html=True
    )

    product_totals = (
        last_30.groupby("product")["qty_sold"]
        .sum().round(1).reset_index()
        .sort_values("qty_sold", ascending=True)
    )

    fig = px.bar(
        product_totals,
        x="qty_sold", y="product",
        orientation="h",
        color="qty_sold",
        color_continuous_scale=[[0, "#b5d4f4"], [1, "#1a2744"]],
        labels={"qty_sold": "Qty sold", "product": ""},
    )
    fig.update_layout(
        showlegend=False,
        coloraxis_showscale=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=10, r=10, t=10, b=10),
        height=320,
    )
    fig.update_traces(marker_line_width=0)
    st.plotly_chart(fig, use_container_width=True)

    # Weekly order summary table
    st.markdown(
        '<div class="section-header">This week\'s AI order recommendation</div>',
        unsafe_allow_html=True
    )

    display_orders = orders_df[[
        "product", "recommended_order_qty",
        "safety_buffer_10pct", "order_with_buffer", "unit"
    ]].copy()
    display_orders.columns = [
        "Product", "Base forecast",
        "+10% buffer", "Final order qty", "Unit"
    ]

    st.dataframe(
        display_orders,
        use_container_width=True,
        hide_index=True,
    )


# ─────────────────────────────────────
#  PAGE 2 — SALES TRENDS
# ─────────────────────────────────────
elif page == "Sales Trends":

    st.markdown(f"### Sales trend — {selected_product}")

    product_data = sales_df[sales_df["product"] == selected_product].copy()

    # Weekly aggregation for cleaner chart
    product_data["week"] = product_data["date"].dt.to_period("W").apply(
        lambda r: r.start_time
    )
    weekly = product_data.groupby("week")["qty_sold"].sum().reset_index()
    weekly.columns = ["Week", "Qty sold"]

    fig = px.line(
        weekly, x="Week", y="Qty sold",
        title=f"Weekly sales — {selected_product}",
        color_discrete_sequence=["#1a2744"],
    )
    fig.add_scatter(
        x=weekly["Week"], y=weekly["Qty sold"],
        mode="markers",
        marker=dict(color="#c9a84c", size=5),
        showlegend=False,
    )
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
        margin=dict(l=10, r=10, t=40, b=10),
        height=380,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    st.plotly_chart(fig, use_container_width=True)

    # Monthly breakdown
    st.markdown(
        '<div class="section-header">Monthly breakdown</div>',
        unsafe_allow_html=True
    )

    product_data["month"] = product_data["date"].dt.to_period("M").astype(str)
    monthly = product_data.groupby("month")["qty_sold"].agg(
        ["sum", "mean", "max"]
    ).round(1).reset_index()
    monthly.columns = ["Month", "Total sold", "Daily avg", "Peak day"]

    st.dataframe(monthly, use_container_width=True, hide_index=True)


# ─────────────────────────────────────
#  PAGE 3 — AI FORECAST
# ─────────────────────────────────────
elif page == "AI Forecast":

    st.markdown(f"### AI demand forecast — {selected_product}")
    st.caption(
        "Forecast generated by Meta Prophet · "
        "Trained on 18 months of your sales history"
    )

    product_forecast = forecast_df[
        forecast_df["product"] == selected_product
    ].copy()

    historical = sales_df[
        sales_df["product"] == selected_product
    ][["date", "qty_sold"]].copy()
    historical.columns = ["ds", "y"]

    # Last 60 days historical + 7 days forecast
    cutoff    = historical["ds"].max()
    hist_plot = historical[
        historical["ds"] >= cutoff - timedelta(days=60)
    ]
    fore_plot = product_forecast[product_forecast["ds"] > cutoff]

    fig = go.Figure()

    # Historical line
    fig.add_trace(go.Scatter(
        x=hist_plot["ds"], y=hist_plot["y"],
        name="Actual sales",
        line=dict(color="#1a2744", width=2),
        mode="lines",
    ))

    # Forecast confidence band
    fig.add_trace(go.Scatter(
        x=pd.concat([fore_plot["ds"], fore_plot["ds"].iloc[::-1]]),
        y=pd.concat([fore_plot["yhat_upper"], fore_plot["yhat_lower"].iloc[::-1]]),
        fill="toself",
        fillcolor="rgba(201,168,76,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Confidence range",
        showlegend=True,
    ))

    # Forecast line
    fig.add_trace(go.Scatter(
        x=fore_plot["ds"], y=fore_plot["yhat"],
        name="AI forecast",
        line=dict(color="#c9a84c", width=3, dash="dot"),
        mode="lines+markers",
        marker=dict(size=8, color="#c9a84c"),
    ))

    # Vertical divider at forecast start — compatible with all Plotly versions
    fig.add_shape(
        type="line",
        x0=cutoff, x1=cutoff,
        y0=0, y1=1,
        xref="x", yref="paper",
        line=dict(color="#aaa", dash="dash", width=1.5),
    )
    fig.add_annotation(
        x=cutoff, y=1,
        xref="x", yref="paper",
        text="Forecast starts",
        showarrow=False,
        xanchor="left",
        font=dict(color="#888", size=11),
        bgcolor="white",
    )

    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left"),
        margin=dict(l=10, r=10, t=50, b=10),
        height=400,
        yaxis_title="Quantity",
        xaxis_title="",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    st.plotly_chart(fig, use_container_width=True)

    # Next 7 days table
    st.markdown(
        '<div class="section-header">Next 7 days — daily forecast</div>',
        unsafe_allow_html=True
    )

    daily_table = fore_plot[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    daily_table.columns = ["Date", "Expected demand", "Low estimate", "High estimate"]
    daily_table["Date"] = daily_table["Date"].dt.strftime("%a %d %b")
    daily_table["Expected demand"] = daily_table["Expected demand"].round(1)
    daily_table["Low estimate"]    = daily_table["Low estimate"].round(1)
    daily_table["High estimate"]   = daily_table["High estimate"].round(1)

    st.dataframe(daily_table, use_container_width=True, hide_index=True)


# ─────────────────────────────────────
#  PAGE 4 — WHATSAPP PREVIEW
# ─────────────────────────────────────
elif page == "WhatsApp Preview":

    st.markdown("### WhatsApp order alert preview")
    st.caption(
        "This is the exact message your retailer receives every "
        "Sunday evening at 6:00 PM."
    )

    next_sunday = datetime.today() + timedelta(
        days=(6 - datetime.today().weekday())
    )
    week_str = next_sunday.strftime("%d %B %Y")

    # Build the message
    lines = [
        f"📦 *StockSense Weekly Order*",
        f"📅 Week of {week_str}",
        f"🏪 {store_name}",
        "",
        "*Recommended order quantities:*",
        "",
    ]

    for _, row in orders_df.iterrows():
        name = row["product"]
        qty  = row["order_with_buffer"]
        unit = row["unit"]
        lines.append(f"• {name}: *{qty} {unit}*")

    lines += [
        "",
        "✅ Includes 10% safety buffer",
        "🤖 Generated by StockSense AI",
        "📞 Questions? Call Namburi AI Consulting",
    ]

    message = "\n".join(lines)

    # Render as WhatsApp bubble
    bubble_html = message.replace("\n", "<br>").replace(
        "*", "<b>"
    )
    # Pair up bold tags properly
    import re
    bubble_html = re.sub(r'\*([^*]+)\*', r'<b>\1</b>', message.replace("\n", "<br>"))

    st.markdown(
        f'<div class="whatsapp-box">{bubble_html}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # Copy-ready plain text version
    with st.expander("Copy plain text version"):
        st.code(message, language=None)

    st.markdown(
        '<div class="section-header">How this gets delivered</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Every Sunday**\n\nn8n automation triggers at 6:00 PM")
    with col2:
        st.markdown("**AI summarises**\n\nGemini converts numbers to plain language")
    with col3:
        st.markdown("**Retailer receives**\n\nWhatsApp message on their phone — no app needed")
