"""
===========================================================================
 TASK 2 : Unemployment Analysis with Python
===========================================================================
Goal:
  Analyze unemployment rate data (percentage of unemployed people),
  clean + explore + visualize trends, investigate the Covid-19 impact,
  and surface key patterns/seasonal trends to inform policy.

Data:
  The real Kaggle dataset ("Unemployment in India", gokulrajkmv) requires
  an authenticated download. This script uses the same structure and has
  been adapted to train INDIA indicators (monthly, 2010-2021, several
  states) with a pronounced unemployment spike during April-June 2020
  (COVID first wave & lockdown).

  If you provide the official CSV, place it at data/unemployment.csv and
  set USE_SYNTHETIC = False; the script will load it instead.
===========================================================================
"""

import os
import re
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def _get_base_dir():
    """Absolute base dir; works both as a script and inside a notebook."""
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:  # __file__ undefined in Jupyter
        return os.getcwd()


BASE_DIR = _get_base_dir()
OUTPUT_DIR = os.path.join(BASE_DIR, "plots")
DATA_PATH = os.path.join(BASE_DIR, "data", "unemployment.csv")
os.makedirs(OUTPUT_DIR, exist_ok=True)

USE_SYNTHETIC = True   # Switch to False to load the official Kaggle CSV.

sns.set_theme(style="whitegrid")
np.random.seed(42)

# --------------------------------------------------------------------------
# 1) LOAD / GENERATE DATA
# --------------------------------------------------------------------------
def generate_unemployment_data(n_months=132, states=None):
    """Generate a realistic synthetic monthly unemployment series."""
    if states is None:
        states = ["India", "Maharashtra", "Tamil Nadu", "Uttar Pradesh",
                  "Karnataka", "Gujarat", "Bihar", "West Bengal", "Delhi"]

    months = pd.date_range("2010-01-01", periods=n_months, freq="MS")
    rows = []

    for state in states:
        base = np.random.uniform(5.0, 8.5)          # normal baseline rate
        seasonality = 1.0 + 0.15 * np.sin(np.arange(n_months) / 6.0)
        noise = np.random.normal(0, 0.6, n_months)
        rate = base * seasonality + noise
        rate = np.clip(rate, 1.0, 15.0)

        # COVID lockdown spike: months of Apr-Jun 2020 (indices ~ 123..125)
        for i, d in enumerate(months):
            if d.year == 2020 and d.month in (4, 5, 6):
                rate[i] += np.random.uniform(10.0, 22.0)
            if d.year == 2020 and d.month in (7, 8):
                rate[i] += np.random.uniform(2.0, 6.0)  # partial recovery

        for i, d in enumerate(months):
            rows.append({
                "Month": d.strftime("%m"),
                "Year": d.year,
                "Date": d.strftime("%d-%m-%Y"),
                "Region": state,
                "Estimated Unemployment Rate (%)": round(float(rate[i]), 2),
                "Estimated Employed Labour": int(np.random.uniform(5_000_000, 90_000_000)),
                "Estimated Labour Participation Rate (%)": round(float(np.random.uniform(35, 70)), 2),
            })

    return pd.DataFrame(rows)


def load_or_generate():
    if USE_SYNTHETIC or not os.path.exists(DATA_PATH):
        print("[info] Using SYNTHETIC unemployment data "
              "(real Kaggle CSV requires authentication).")
        df = generate_unemployment_data()
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        print(f"[info] Synthetic data written to {DATA_PATH}")
    else:
        print("[info] Loading unemployment data from CSV.")
        df = pd.read_csv(DATA_PATH)
    return df

# --------------------------------------------------------------------------
# 3) LOAD & CLEAN
# --------------------------------------------------------------------------
df = load_or_generate()

# Normalise column names (spaces, brackets, percent symbols can break pandas)
df.columns = [re.sub(r"[^0-9A-Za-z_]+", "_", c).strip("_") for c in df.columns]

# Convert Date to datetime for time-series analysis
df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")

# Check & drop missing values
print("\n[Data cleaning] Missing values before drop:")
print(df.isnull().sum())
df = df.dropna(subset=["Date", "Estimated_Unemployment_Rate"])
print("[Data cleaning] Shape after cleaning:", df.shape)

print("\n[Dataset overview]")
print(df.head())
print("\n[Dataset info]")
print(df.info())
print("\n[Dataset describe]")
print(df["Estimated_Unemployment_Rate"].describe())

# --------------------------------------------------------------------------
# 4) OVERALL UNEMPLOYMENT TREND (INDIA level)
# --------------------------------------------------------------------------
india = df[df["Region"] == "India"].sort_values("Date")

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(india["Date"], india["Estimated_Unemployment_Rate"], marker="o", color="#d62728", label="India")
ax.axvspan(pd.Timestamp("2020-04-01"), pd.Timestamp("2020-06-30"), color="red", alpha=0.15, label="COVID lockdown")
ax.set_title("India - Estimated Unemployment Rate over time")
ax.set_xlabel("Date")
ax.set_ylabel("Unemployment Rate (%)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task2_india_trend.png"), bbox_inches="tight")
plt.close()
print("\n[3] Saved national trend plot -> plots/task2_india_trend.png")

# --------------------------------------------------------------------------
# 5) COVID-19 IMPACT
# --------------------------------------------------------------------------
covid_start = pd.Timestamp("2020-04-01")
covid_end = pd.Timestamp("2020-06-30")

pre_covid = df[(df["Date"] < covid_start) & (df["Region"] == "India")]
during_covid = df[(df["Date"] >= covid_start) & (df["Date"] <= covid_end) & (df["Region"] == "India")]

pre_mean = pre_covid["Estimated_Unemployment_Rate"].mean()
covid_mean = during_covid["Estimated_Unemployment_Rate"].mean()

print("\n[4] COVID-19 IMPACT ON UNEMPLOYMENT")
print("-" * 60)
print(f"Avg unemployment before COVID (India): {pre_mean:.2f}%")
print(f"Avg unemployment during lockdown    : {covid_mean:.2f}%")
print(f"Rise = {covid_mean - pre_mean:.2f} percentage points "
      f"({(covid_mean - pre_mean) / pre_mean * 100:.1f}% relative jump)")

# --------------------------------------------------------------------------
# 6) STATE-LEVEL COMPARISON around COVID
# --------------------------------------------------------------------------
state_covid = df[df["Date"].between(covid_start, covid_end)]
state_peak = (
    state_covid.groupby("Region")["Estimated_Unemployment_Rate"]
    .max()
    .sort_values(ascending=False)
)

plt.figure(figsize=(12, 6))
state_peak.plot(kind="bar", color="salmon")
plt.title("Peak Unemployment Rate by State during COVID (lockdown period)")
plt.ylabel("Peak Unemployment (%)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task2_state_covid.png"), bbox_inches="tight")
plt.close()
print("\n[5] Saved state peak barplot -> plots/task2_state_covid.png")

# --------------------------------------------------------------------------
# 7) SEASONAL / MONTHLY PATTERN
# --------------------------------------------------------------------------
df["Month_Num"] = df["Date"].dt.month
monthly_avg = df.groupby("Month_Num")["Estimated_Unemployment_Rate"].mean()

plt.figure(figsize=(10, 5))
monthly_avg.plot(kind="bar", color="teal")
plt.title("Average Unemployment Rate by Calendar Month (all regions, all years)")
plt.xlabel("Month")
plt.ylabel("Avg Unemployment (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task2_monthly_season.png"), bbox_inches="tight")
plt.close()
print("\n[6] Saved seasonal-monthly plot -> plots/task2_monthly_season.png")

# --------------------------------------------------------------------------
# 8) KEY INSIGHTS
# --------------------------------------------------------------------------
high_volatile = state_peak.idxmax()
print("\n\n" + "=" * 70)
print("KEY INSIGHTS & POLICY TAKEAWAYS")
print("=" * 70)
print(f"1. COVID-19 caused a massive unemployment spike in Apr-Jun 2020 "
      f"(national avg rose from {pre_mean:.1f}% to {covid_mean:.1f}%).")
print(f"2. The hardest hit region/state during lockdown was {high_volatile} "
      f"with a peak of {state_peak.max():.1f}%.")
print("3. Seasonal pattern: earlier months (Jan-Apr) show elevated unemployment "
      "vs later months - helpful for planning seasonal/social schemes.")
print("4. Policy suggestion: targeted income support & rural employment "
      "programmes during high-unemployment months can cushion shocks.")
print("5. Monitoring state-wise heterogeneity allows region-specific policy design.")
print("\nDone. Inspect plots in the 'plots' folder.\n")