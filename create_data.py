import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

random.seed(42)
np.random.seed(42)

# ------------------------------------
# Guntur grocery store product list
# ------------------------------------
products = {
    "Rice (kg)":        {"base": 120, "unit": "kg"},
    "Wheat Flour (kg)": {"base": 60,  "unit": "kg"},
    "Tomatoes (kg)":    {"base": 45,  "unit": "kg"},
    "Onions (kg)":      {"base": 55,  "unit": "kg"},
    "Green Chillies (kg)": {"base": 20, "unit": "kg"},
    "Sunflower Oil (L)":{"base": 35,  "unit": "L"},
    "Sugar (kg)":       {"base": 40,  "unit": "kg"},
    "Dal (Toor) (kg)":  {"base": 30,  "unit": "kg"},
    "Potatoes (kg)":    {"base": 50,  "unit": "kg"},
    "Eggs (tray)":      {"base": 25,  "unit": "tray"},
}

# ------------------------------------
# Andhra Pradesh festivals & events
# (month, day) -> demand multiplier
# ------------------------------------
festivals = {
    (1, 14): 1.8,   # Sankranti
    (1, 15): 1.6,   # Sankranti day 2
    (3, 25): 1.5,   # Ugadi
    (4, 14): 1.4,   # Rama Navami area
    (8, 19): 1.5,   # Vinayaka Chavithi
    (10, 2): 1.6,   # Dussehra / Navaratri
    (11, 1): 1.7,   # Diwali area
    (11, 12): 1.4,  # Karthika Masam
    (12, 25): 1.3,  # Christmas / year end
}

# ------------------------------------
# Build 18 months of daily sales data
# ------------------------------------
start_date = datetime(2023, 1, 1)
end_date   = datetime(2024, 6, 30)

records = []
current = start_date

while current <= end_date:

    # Salary week boost (1st week of every month)
    salary_boost = 1.3 if current.day <= 7 else 1.0

    # Weekend boost
    weekend_boost = 1.2 if current.weekday() >= 5 else 1.0

    # Festival boost
    festival_key = (current.month, current.day)
    festival_boost = festivals.get(festival_key, 1.0)

    # Summer heat reduces fresh vegetable sales (Apr-Jun)
    summer_factor = 0.85 if current.month in [4, 5, 6] else 1.0

    # Monsoon boost for staples (Jul-Sep)
    monsoon_factor = 1.15 if current.month in [7, 8, 9] else 1.0

    for product, info in products.items():
        base_qty = info["base"]

        # Combine all factors
        combined = (
            base_qty
            * salary_boost
            * weekend_boost
            * festival_boost
            * summer_factor
            * monsoon_factor
        )

        # Add realistic random noise (±15%)
        noise = np.random.normal(1.0, 0.15)
        final_qty = max(1, round(combined * noise, 1))

        records.append({
            "date":    current.strftime("%Y-%m-%d"),
            "product": product,
            "qty_sold": final_qty,
            "unit":    info["unit"],
        })

    current += timedelta(days=1)

# ------------------------------------
# Save to CSV
# ------------------------------------
df = pd.DataFrame(records)
df.to_csv("sales_data.csv", index=False)

print("=" * 50)
print("  Sales data created successfully!")
print(f"  Total records : {len(df):,}")
print(f"  Date range    : {df['date'].min()}  to  {df['date'].max()}")
print(f"  Products      : {df['product'].nunique()}")
print("=" * 50)
print("\nFirst 5 rows:")
print(df.head())
print("\nFile saved: sales_data.csv")
