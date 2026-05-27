import pandas as pd
from prophet import Prophet
import warnings
warnings.filterwarnings("ignore")

print("=" * 55)
print("  StockSense AI Forecasting Engine")
print("  Namburi AI Consulting")
print("=" * 55)

# ------------------------------------
# Load the sales data
# ------------------------------------
print("\nLoading sales data...")
df = pd.read_csv("sales_data.csv")
df["date"] = pd.to_datetime(df["date"])

products = df["product"].unique()
print(f"Found {len(products)} products to forecast.\n")

# ------------------------------------
# Andhra Pradesh holidays for Prophet
# ------------------------------------
ap_holidays = pd.DataFrame({
    "holiday": [
        "Sankranti", "Sankranti2", "Ugadi",
        "Vinayaka Chavithi", "Dussehra",
        "Diwali", "Karthika Masam", "Christmas"
    ],
    "ds": pd.to_datetime([
        "2023-01-14", "2023-01-15", "2023-03-22",
        "2023-08-19", "2023-10-24",
        "2023-11-12", "2023-11-27", "2023-12-25"
    ]),
    "lower_window": [0] * 8,
    "upper_window": [1] * 8,
})

# ------------------------------------
# Forecast next 7 days for each product
# ------------------------------------
forecast_results = []

for product in products:
    product_df = (
        df[df["product"] == product][["date", "qty_sold"]]
        .rename(columns={"date": "ds", "qty_sold": "y"})
    )

    model = Prophet(
        holidays=ap_holidays,
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
    )

    model.fit(product_df)

    future = model.make_future_dataframe(periods=7)
    forecast = model.predict(future)

    next_7 = forecast.tail(7)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
    next_7["product"] = product
    next_7["yhat"] = next_7["yhat"].clip(lower=0).round(1)
    next_7["yhat_lower"] = next_7["yhat_lower"].clip(lower=0).round(1)
    next_7["yhat_upper"] = next_7["yhat_upper"].clip(lower=0).round(1)

    forecast_results.append(next_7)
    print(f"  Forecasted: {product}")

# ------------------------------------
# Build the order recommendation
# ------------------------------------
all_forecasts = pd.concat(forecast_results, ignore_index=True)
all_forecasts.to_csv("forecast_output.csv", index=False)

# Weekly totals per product
weekly_order = (
    all_forecasts.groupby("product")["yhat"]
    .sum()
    .round(1)
    .reset_index()
    .rename(columns={"yhat": "recommended_order_qty"})
)

# Add unit info
units = df.drop_duplicates("product")[["product", "unit"]]
weekly_order = weekly_order.merge(units, on="product")
weekly_order["safety_buffer_10pct"] = (weekly_order["recommended_order_qty"] * 0.10).round(1)
weekly_order["order_with_buffer"] = (weekly_order["recommended_order_qty"] * 1.10).round(1)

weekly_order.to_csv("weekly_order.csv", index=False)

# ------------------------------------
# Print the WhatsApp-style message
# ------------------------------------
print("\n" + "=" * 55)
print("  WEEKLY ORDER RECOMMENDATION")
print("  (This is what goes to the retailer on WhatsApp)")
print("=" * 55)

from datetime import datetime, timedelta
today = datetime.today()
sunday = today + timedelta(days=(6 - today.weekday()))
print(f"\n  Week of: {sunday.strftime('%d %B %Y')}\n")

for _, row in weekly_order.iterrows():
    print(f"  {row['product']:<25} {row['order_with_buffer']:>8} {row['unit']}")

print("\n" + "=" * 55)
print("  AI analysis complete!")
print("  Files saved:")
print("    forecast_output.csv  — daily forecasts")
print("    weekly_order.csv     — order recommendations")
print("=" * 55)
