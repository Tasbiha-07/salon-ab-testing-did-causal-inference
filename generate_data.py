import os
import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)
np.random.seed(42)

# ==============================================================================
# PART 1: 300,000 HISTORICAL APPOINTMENT, SERVICE, STYLIST & PRODUCT RECORDS
# ==============================================================================
n_rows = 300_000
outlets = [f"OUT_{i:02d}" for i in range(1, 23)]
# 14 outlets in Coimbatore (Treatment region), 8 outlets in Control region
regions = {o: ("Coimbatore" if i <= 14 else "Control_Region") for i, o in enumerate(outlets, 1)}

dates = pd.date_range("2025-07-01", "2026-03-31", freq="h")
scheduled_at = np.random.choice(dates, size=n_rows)
outlet_col = np.random.choice(outlets, size=n_rows)
region_col = [regions[o] for o in outlet_col]

# Inconsistent service names across outlets (requires cleaning/mapping)
service_variants = [
    "Men Haircut", "Gents Cut", "Basic Hair Cut",
    "Bridal Glow Facial", "Gold Facial", "Spa Facial",
    "Deep Tissue Massage", "Aroma Spa", "Keratin Hair Spa"
]
services = np.random.choice(service_variants, size=n_rows)

# Walk-ins (~22% of rows) recorded without client_id
is_walk_in = np.random.rand(n_rows) < 0.22
client_ids = np.where(
    is_walk_in,
    None,
    [f"CID_{np.random.randint(1, 45000):05d}" for _ in range(n_rows)]
)

# Statuses including late cancellations (< 2 hours before) that are actually no-shows
raw_status = np.random.choice(["Completed", "Cancelled", "No-Show"], size=n_rows, p=[0.74, 0.18, 0.08])
cancel_offset_hrs = np.where(
    raw_status == "Cancelled",
    np.random.choice([0.5, 1.0, 6.0, 24.0, 48.0], size=n_rows, p=[0.25, 0.25, 0.15, 0.20, 0.15]),
    np.nan
)
cancelled_at = pd.to_datetime(scheduled_at) - pd.to_timedelta(cancel_offset_hrs, unit="h")

# Service + retail product revenue with festive seasonality + true Q1 Coimbatore lift (~4%)
month = pd.to_datetime(scheduled_at).month
seasonal_boost = np.where(month.isin([10, 11, 12, 1]), 1.15, 1.0)
post_q1 = (pd.to_datetime(scheduled_at) >= "2026-01-01").astype(int)
is_cbe = (np.array(region_col) == "Coimbatore").astype(int)
true_lift = np.where((post_q1 == 1) & (is_cbe == 1), 1.04, 1.0)

service_revenue = np.where(
    raw_status == "Completed",
    np.random.normal(1200, 350, size=n_rows).clip(300, 5000) * seasonal_boost * true_lift,
    0.0
)
product_sales = np.where(
    (raw_status == "Completed") & (np.random.rand(n_rows) < 0.30),
    np.random.normal(450, 150, size=n_rows).clip(150, 1500),
    0.0
)

df_hist = pd.DataFrame({
    "appointment_id": [f"APT_{i:06d}" for i in range(n_rows)],
    "outlet_id": outlet_col,
    "region": region_col,
    "client_id": client_ids,
    "stylist_id": [f"STY_{np.random.randint(1, 180):03d}" for _ in range(n_rows)],
    "service_name": services,
    "scheduled_at": scheduled_at,
    "cancelled_at": cancelled_at,
    "status": raw_status,
    "service_revenue": np.round(service_revenue, 2),
    "product_revenue": np.round(product_sales, 2),
    "total_revenue": np.round(service_revenue + product_sales, 2)
})
df_hist.to_csv("data/salon_records_300k.csv", index=False)

# ==============================================================================
# PART 2: 12,000-ROW A/B EXPERIMENT DATASET (FOR NEW INITIATIVE & CUPED)
# ==============================================================================
n_exp = 12_000
treat = np.random.binomial(1, 0.5, size=n_exp)
pre_no_show = np.random.beta(2, 9, size=n_exp)
pre_spend = np.random.gamma(4, 350, size=n_exp)

# Treatment lowers no-show rate by ~3 percentage points
no_show_prob = (0.18 + 0.35 * (pre_no_show - pre_no_show.mean()) - 0.03 * treat).clip(0.02, 0.80)
is_no_show = np.random.binomial(1, no_show_prob)
revenue_per_visit = np.where(
    is_no_show == 0,
    pre_spend * np.random.normal(1.02, 0.18, size=n_exp),
    0.0
)

df_exp = pd.DataFrame({
    "client_id": [f"CID_{i:05d}" for i in range(1, n_exp + 1)],
    "outlet_id": np.random.choice(outlets[:14], size=n_exp),
    "treatment": treat,
    "segment": np.random.choice(["Repeat", "New", "High_Value_Spa"], size=n_exp, p=[0.55, 0.25, 0.20]),
    "day_type": np.random.choice(["Weekday", "Weekend"], size=n_exp, p=[0.60, 0.40]),
    "pre_exp_no_show_rate": np.round(pre_no_show, 4),
    "pre_exp_avg_spend": np.round(pre_spend, 2),
    "is_no_show": is_no_show,
    "booking_completed": 1 - is_no_show,
    "revenue_per_visit": np.round(revenue_per_visit, 2)
})
df_exp.to_csv("data/ab_experiment.csv", index=False)

print("Done! Created data/salon_records_300k.csv and data/ab_experiment.csv")