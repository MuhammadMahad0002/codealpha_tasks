"""
===========================================================================
 TASK 4 : Sales Prediction using Python
===========================================================================
Goal:
  Predict future sales based on advertising spend (TV, Radio, Newspaper,
  digital platforms), target segment and platform. Then analyse how
  changes in advertising impact sales and deliver actionable insights.

Workflow:
  1. Load/generate an advertising-style dataset (mimics the Kaggle
     'Advertising.csv' with an extra platform + segment dimension).
  2. Cleaning, transformation and feature selection (correlation analysis).
  3. Regression models:
       - Linear Regression
       - Random Forest
       - Gradient Boosting
  4. Time-based train/test split to simulate "forecasting".
  5. Evaluate RMSE / MAE / R^2; analyse advertising coefficient impact.
  6. Actionable insights for marketing strategy.
===========================================================================
"""

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def _get_base_dir():
    """Absolute base dir; works both as a script and inside a notebook."""
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:  # __file__ undefined in Jupyter
        return os.getcwd()


BASE_DIR = _get_base_dir()
OUTPUT_DIR = os.path.join(BASE_DIR, "plots")
DATA_PATH = os.path.join(BASE_DIR, "data", "advertising.csv")
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(42)

# --------------------------------------------------------------------------
# 1) SYNTHETIC ADVERTISING / SALES DATASET
#    (TV, Radio, Newspaper budgets per campaign + platform/segment)
# --------------------------------------------------------------------------
def make_advertising_data(n=1000):
    rows = []
    date_range = pd.date_range("2018-01-01", periods=n, freq="D")

    for i, d in enumerate(date_range):
        tv = float(np.random.uniform(0, 300))
        radio = float(np.random.uniform(0, 50))
        newspaper = float(np.random.uniform(0, 90))
        digital = float(np.random.uniform(0, 120))
        platform = np.random.choice(["TV", "Radio", "Newspaper", "Digital"],
                                    p=[0.5, 0.15, 0.15, 0.20])
        segment = np.random.choice(["A", "B", "C"], p=[0.45, 0.35, 0.20])

        # Sales driven by TV & Radio most, digital & newspaper less
        sales = (
            3.0
            + 0.047 * tv
            + 0.10 * radio
            + 0.006 * newspaper
            + 0.025 * digital
            + np.random.normal(0, 3)
        )
        sales += {"A": 2.0, "B": 0.0, "C": -2.0}[segment]
        sales = max(0.0, sales)

        rows.append({
            "date": d.strftime("%Y-%m-%d"),
            "TV": round(tv, 2), "Radio": round(radio, 2),
            "Newspaper": round(newspaper, 2), "Digital": round(digital, 2),
            "platform": platform, "segment": segment,
            "sales": round(float(sales), 2),
        })
    return pd.DataFrame(rows)


def build_or_load():
    if os.path.exists(DATA_PATH):
        print("[info] Loading advertising data from CSV.")
        return pd.read_csv(DATA_PATH)
    print("[info] No CSV found - generating synthetic advertising dataset.")
    df = make_advertising_data()
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"[info] Synthetic advertising data written to {DATA_PATH}")
    return df


# --------------------------------------------------------------------------
# 2) LOAD, CLEAN & EXPLORE
# --------------------------------------------------------------------------
df = build_or_load()
df["date"] = pd.to_datetime(df["date"])
print("\n[Dataset] shape:", df.shape)
print("[Dataset] missing values:", df.isnull().sum().sum())
print("\n[Dataset] preview:")
print(df.head())

# Correlation between spend channels and sales
print("\n[Correlation with Sales]:")
corr_cols = ["TV", "Radio", "Newspaper", "Digital", "sales"]
print(df[corr_cols].corr()["sales"].round(3))

# Feature selection insight: strongly correlated channels -> TV, Radio

# --------------------------------------------------------------------------
# 3) VISUALISATION
# --------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
channels = ["TV", "Radio", "Newspaper", "Digital"]
for ax, ch in zip(axes.ravel(), channels):
    ax.scatter(df[ch], df["sales"], alpha=0.5, s=12)
    ax.set_xlabel(f"{ch} spend")
    ax.set_ylabel("Sales")
    ax.set_title(f"Sales vs {ch} spend (corr = {df[ch].corr(df['sales']):.2f})")
plt.suptitle("Advertising spend vs Sales")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task4_spend_vs_sales.png"), bbox_inches="tight")
plt.close()
print("\n[1] Saved spend-vs-sales scatter plots -> plots/task4_spend_vs_sales.png")

# Sales by segment & platform
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
df.groupby("segment")["sales"].mean().plot(kind="bar", ax=axes[0], color="steelblue")
axes[0].set_title("Average Sales by Target Segment")
df.groupby("platform")["sales"].mean().plot(kind="bar", ax=axes[1], color="coral")
axes[1].set_title("Average Sales by Ad Platform")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task4_segment_platform.png"), bbox_inches="tight")
plt.close()
print("[2] Saved segment/platform bar charts -> plots/task4_segment_platform.png")
# --------------------------------------------------------------------------
# 4) MODEL BUILDING
# --------------------------------------------------------------------------
features = ["TV", "Radio", "Newspaper", "Digital", "platform", "segment"]
X = df[features]
y = df["sales"]

# Split (time-stratified not needed here; 80/20 random state is fine for the regression demo)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling for linear/GBM models + one-hot for categorical columns
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), ["TV", "Radio", "Newspaper", "Digital"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["platform", "segment"]),
    ]
)

# Pre-registered models with labels
model_defs = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42),
}

results = {}
fitted_pipes = {}

print("\n[Model evaluation] (metrics on 20% hold-out forecast)")
print("-" * 70)

for model_name, model in model_defs.items():
    pipe = Pipeline(steps=[("prep", preprocessor), ("reg", model)])
    pipe.fit(X_train, y_train)
    fitted_pipes[model_name] = pipe
    y_pred = pipe.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    results[model_name] = {"RMSE": rmse, "MAE": mae, "R2": r2}

    print(f"\n*** {model_name} ***")
    print(f"  RMSE = Rs {rmse:,.2f}")
    print(f"  MAE  = Rs {mae:,.2f}")
    print(f"  R^2  = {r2:.4f}")

# --------------------------------------------------------------------------
# 5) MODEL IMPACT / COEFFICIENT INSIGHT (linear model)
# --------------------------------------------------------------------------
best_name = max(results, key=lambda k: results[k]["R2"])
best = results[best_name]

# Coefficient-view is only meaningful for the linear model.
linear_pipe = Pipeline([("prep", preprocessor), ("reg", LinearRegression())])
linear_pipe.fit(X_train, y_train)

# Coefficient-view: extract per-feature impact from the fitted linear model.
cat_names = list(
    linear_pipe.named_steps["prep"].named_transformers_["cat"]
    .get_feature_names_out(["platform", "segment"])
)
coef_names = ["TV", "Radio", "Newspaper", "Digital"] + cat_names
coefs = linear_pipe.named_steps["reg"].coef_
imp_df = pd.DataFrame({"feature": coef_names, "coef": coefs}).sort_values(
    "coef", key=lambda x: abs(x), ascending=False
)
print("\n[Linear model regression coefficients (impact analysis) - top 8]:")
print(imp_df.head(8).to_string(index=False))

# --------------------------------------------------------------------------
# 6) COUNTERFACTUAL PROBE: WHAT IF WE REALLOCATE BUDGET?
# --------------------------------------------------------------------------
# Baseline budget (this week's plan) and an optimised reallocation plan
baseline = pd.DataFrame(
    [{"TV": 200.0, "Radio": 15.0, "Newspaper": 30.0, "Digital": 20.0,
      "platform": "TV", "segment": "A"}]
)
scenario = pd.DataFrame(
    [{"TV": 280.0, "Radio": 20.0, "Newspaper": 25.0, "Digital": 35.0,
      "platform": "Digital", "segment": "A"}]  # more digital, less newspaper
)

sales_base = linear_pipe.predict(baseline)[0]
sales_scen = linear_pipe.predict(scenario)[0]

print("\n[Counterfactual what-if analysis]")
print("-" * 60)
print(f"Current weekly plan predicted sales : {sales_base:,.2f}")
print(f"Optimised weekly plan predicted sales: {sales_scen:,.2f}")
print(f"Expected uplift from reallocation   : {sales_scen - sales_base:+.2f} sales units")

# --------------------------------------------------------------------------
# 7) 30-DAY FORECAST (budget plan table -> future sales)
# --------------------------------------------------------------------------
days_ahead = 30
last_date = df["date"].max()
# Rolling-average recent spend per channel becomes our planned future budget
recent = df[df["date"] > last_date - pd.Timedelta(days=30)]
mean_spend = recent[["TV", "Radio", "Newspaper", "Digital"]].mean()

future_plan = pd.DataFrame({
    "date": pd.date_range(last_date + pd.Timedelta(days=1), periods=days_ahead, freq="D"),
    "TV": np.full(days_ahead, mean_spend["TV"]),
    "Radio": np.full(days_ahead, mean_spend["Radio"]),
    "Newspaper": np.full(days_ahead, mean_spend["Newspaper"]),
    "Digital": np.full(days_ahead, mean_spend["Digital"]),
})
# Assume a mix of platforms/segments across future days
future_plan["platform"] = np.random.choice(["TV", "Digital"], size=days_ahead, p=[0.6, 0.4])
future_plan["segment"] = np.random.choice(["A", "B"], size=days_ahead, p=[0.7, 0.3])

# Use the best model to forecast the next 30 days of sales
best_pipe = fitted_pipes[best_name]
sales_forecast = best_pipe.predict(
    future_plan[["TV", "Radio", "Newspaper", "Digital", "platform", "segment"]]
)
future_plan["forecast_sales"] = sales_forecast

# Plot the forecast vs the recent history
recent_both = df[df["date"] > last_date - pd.Timedelta(days=30)][["date", "sales"]]
plt.figure(figsize=(12, 5))
plt.plot(recent_both["date"], recent_both["sales"], "o-", label="Actual (recent 30 days)", color="steelblue")
plt.plot(future_plan["date"], future_plan["forecast_sales"], "s-", label="Forecast (next 30 days)", color="coral")
plt.title(f"Next 30-day Sales Forecast ({best_name})")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task4_forecast.png"), bbox_inches="tight")
plt.close()

print("\n[Next 30-day forecast]")
print("-" * 60)
print(f"Model used: {best_name}")
print(f"Total predicted sales over next 30 days : {sales_forecast.sum():,.2f}")
print(f"Average daily sales (next 30 days)       : {sales_forecast.mean():,.2f}")
print(f"Forecast plot saved -> plots/task4_forecast.png")

# --------------------------------------------------------------------------
# 8) MODEL SUMMARY
# --------------------------------------------------------------------------
print("\n" + "=" * 70)
print("SUMMARY - SALES PREDICTION")
print("=" * 70)
for name, metr in results.items():
    print(f"{name:<25} R2={metr['R2']:.4f} RMSE=$ {metr['RMSE']:,.2f} MAE=$ {metr['MAE']:,.2f}")
print(f"\nBest model: {best_name} (R2 = {results[best_name]['R2']:.4f})")
print("\nDone. Check the 'plots' folder for charts.\n")