"""
===========================================================================
 TASK 3 : Car Price Prediction with Machine Learning
===========================================================================
Goal:
  Train a regression model to predict used-car prices from features such
  as brand/goodwill, year(age), km driven, engine power, mileage, seats,
  transmission, owner type, and seller type.

Workflow:
  1. Load/generate a car-price CSV (mimics the Kaggle 'used car' dataset).
  2. Data cleaning + preprocessing (handle numeric + categorical features).
  3. Feature engineering (age from year, price per km, etc.).
  4. Train regression models (Linear, Ridge, Random Forest, XGBoost-like GBM).
  5. Evaluate with RMSE, MAE, R^2 on hold-out test data.
  6. Visualize actual-vs-predicted and feature importance.
===========================================================================
"""

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def _get_base_dir():
    """Absolute base dir; works both as a script and inside a notebook."""
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:  # __file__ undefined in Jupyter
        return os.getcwd()


BASE_DIR = _get_base_dir()
OUTPUT_DIR = os.path.join(BASE_DIR, "plots")
DATA_PATH = os.path.join(BASE_DIR, "data", "car_price.csv")
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(42)

# --------------------------------------------------------------------------
# 1) BUILD A REALISTIC SYNTHETIC CAR DATASET (matches Kaggle used-car CSV)
# --------------------------------------------------------------------------
brands = {
    "Maruti": {"goodwill": 0.9}, "Hyundai": {"goodwill": 0.85},
    "Tata": {"goodwill": 0.75}, "Honda": {"goodwill": 0.88},
    "Toyota": {"goodwill": 0.92}, "Mahindra": {"goodwill": 0.78},
    "Ford": {"goodwill": 0.8}, "Renault": {"goodwill": 0.7},
    "Volkswagen": {"goodwill": 0.68}, "Skoda": {"goodwill": 0.72},
}


def make_car_data(n=800):
    rows = []
    for _ in range(n):
        brand = np.random.choice(list(brands.keys()))
        goodwill = brands[brand]["goodwill"]
        year = int(np.random.randint(2000, 2024))
        age = 2024 - year
        km_driven = int(np.random.uniform(10_000, 200_000))
        fuel = np.random.choice(["Petrol", "Diesel", "CNG", "LPG", "Electric"],
                                p=[0.5, 0.3, 0.12, 0.05, 0.03])
        transmission = np.random.choice(["Manual", "Automatic"], p=[0.7, 0.3])
        owner = np.random.choice(["First", "Second", "Third", "Fourth & Above"],
                                 p=[0.6, 0.25, 0.10, 0.05])
        seller = np.random.choice(["Individual", "Dealer", "Trustmark Dealer"],
                                  p=[0.5, 0.3, 0.2])
        mileage = float(np.clip(np.random.normal(loc={"Petrol": 19, "Diesel": 22, "CNG": 28, "LPG": 22, "Electric": 5}[fuel],
                                                 scale=3), 5, 35))
        engine_cc = float(np.random.uniform(800, 3500))
        max_power = float(np.clip(np.random.normal({"Petrol": 88, "Diesel": 95, "CNG": 80, "LPG": 90, "Electric": 90}[fuel] +
                                                   (engine_cc - 1400) * 0.015, 30), 40, 250))
        torque = float(np.clip(engine_cc * 0.055 + np.random.normal(0, 15), 60, 220))
        seats = int(np.clip(2 + (max_power / 100), 2, 7))
        condition = np.random.random()

        # Synthetic price depends on brand goodwill, age, km, horsepower, seats
        base = 4_500_000 * goodwill
        base -= age * 85_000
        base -= km_driven * 2.0
        base += (max_power - 70) * 2_000
        base += seats * 60_000
        base *= (1.0 if owner == "First" else 0.85 if owner == "Second"
                 else 0.7 if owner == "Third" else 0.55)
        base *= (0.9 if seller == "Dealer" else 1.0 if seller == "Individual" else 1.05)
        base *= (0.95 if fuel == "Diesel" else 1.0 if fuel == "Petrol"
                 else 0.9 if fuel == "CNG" else 0.8)
        base *= (1.15 if transmission == "Automatic" else 1.0)
        base += np.random.normal(0, 90_000)
        price = max(60_000, int(base))

        rows.append({
            "brand": brand, "year": year, "km_driven": km_driven,
            "fuel_type": fuel, "transmission": transmission, "owner": owner,
            "seller_type": seller, "mileage": round(mileage, 2),
            "engine": round(engine_cc, 2), "max_power": round(max_power, 2),
            "torque": round(torque, 2), "seats": seats, "price": price,
        })
    return pd.DataFrame(rows)


def build_or_load():
    if os.path.exists(DATA_PATH):
        print("[info] Loading car data from CSV.")
        return pd.read_csv(DATA_PATH)
    print("[info] No CSV found - generating synthetic used-car dataset.")
    df = make_car_data()
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"[info] Synthetic car data written to {DATA_PATH}")
    return df
# --------------------------------------------------------------------------
# 2) LOAD, CLEAN & FEATURE ENGINEERING
# --------------------------------------------------------------------------
df = build_or_load()
print("\n[Dataset] shape:", df.shape)
print("[Dataset] missing values:")
print(df.isnull().sum())

# Drop missing
df = df.dropna()

# Feature engineering: car age (more intuitive than year)
df["car_age"] = 2024 - df["year"]

# Price per km driven & power density (engine capacity dependent)
df["price_per_km"] = df["price"] / (df["km_driven"] + 1)

print("\n[Dataset] preview:")
print(df.head())
print("\n[Dataset] describe:")
print(df[["year", "km_driven", "mileage", "engine", "max_power", "seats", "price"]].describe())

# --------------------------------------------------------------------------
# 3) PREPROCESSING PIPELINE (transformers + encoders)
# --------------------------------------------------------------------------
X = df.drop(columns=["price"])
y = df["price"]

numeric_features = ["year", "km_driven", "mileage", "engine", "max_power", "torque", "seats"]
categorical_features = ["brand", "fuel_type", "transmission", "owner", "seller_type"]

# Keep only available numeric columns
numeric_features = [c for c in numeric_features if c in X.columns]

numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
categorical_transformer = Pipeline(steps=[("onehot", OneHotEncoder(handle_unknown="ignore"))])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

# --------------------------------------------------------------------------
# 4) TRAIN / TEST SPLIT
# --------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n[Split] Train: {X_train.shape[0]} rows, Test: {X_test.shape[0]} rows")

# --------------------------------------------------------------------------
# 5) REGRESSION MODELS
# --------------------------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=10.0),
    "Lasso Regression": Lasso(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
}


def evaluate(name, pipe, X_test, y_test):
    y_pred = pipe.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return y_pred, rmse, mae, r2


print("\n[Model evaluation] (metrics in INR)")
print("-" * 70)
results = {}
preds = {}

for name, model in models.items():
    pipe = Pipeline(steps=[("prep", preprocessor), ("reg", model)])
    pipe.fit(X_train, y_train)
    y_pred, rmse, mae, r2 = evaluate(name, pipe, X_test, y_test)
    results[name] = {"RMSE": rmse, "MAE": mae, "R2": r2}
    preds[name] = y_pred
    print(f"\n*** {name} ***")
    print(f"   RMSE : Rs {rmse:,.0f}")
    print(f"   MAE  : Rs {mae:,.0f}")
    print(f"   R^2  : {r2:.4f}")

# --------------------------------------------------------------------------
# 6) BEST MODEL VISUALISATION (Actual vs Predicted)
# --------------------------------------------------------------------------
best_name = max(results, key=lambda k: results[k]["R2"])
best = results[best_name]

plt.figure(figsize=(7, 7))
plt.scatter(y_test / 1e5, preds[best_name] / 1e5, alpha=0.6)
lim = [0, max(y_test.max(), preds[best_name].max()) * 1.05 / 1e5]
plt.plot(lim, lim, "--r", label="Perfect fit")
plt.xlabel("Actual Price (Lakh INR)")
plt.ylabel("Predicted Price (Lakh INR)")
plt.title(f"Actual vs Predicted — Best model: {best_name}")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task3_actual_vs_pred.png"), bbox_inches="tight")
plt.close()
print(f"\n[6] Saved actual-vs-predicted plot -> plots/task3_actual_vs_pred.png")

# --------------------------------------------------------------------------
# 7) FEATURE IMPORTANCE (Random Forest)
# --------------------------------------------------------------------------
rf_pipe = Pipeline(steps=[("prep", preprocessor), ("reg", models["Random Forest"])])
rf_pipe.fit(X_train, y_train)

# Feature names from the one-hot encoder
cat_names = rf_pipe.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(categorical_features)
all_names = list(numeric_features) + list(cat_names)
imp = rf_pipe.named_steps["reg"].feature_importances_

imp_df = pd.DataFrame({"feature": all_names, "importance": imp}).sort_values("importance", ascending=False).head(15)

plt.figure(figsize=(10, 6))
sns.barplot(data=imp_df, x="importance", y="feature", hue="feature", palette="viridis", legend=False)
plt.title("Top Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task3_feature_importance.png"), bbox_inches="tight")
plt.close()
print("[7] Saved feature-importance plot -> plots/task3_feature_importance.png")

# --------------------------------------------------------------------------
# 8) SUMMARY
# --------------------------------------------------------------------------
print("\n\n" + "=" * 70)
print("SUMMARY — CAR PRICE PREDICTION")
print("=" * 70)
for name, m in results.items():
    print(f"{name:<20} R2={m['R2']:.4f}  RMSE=Rs {m['RMSE']:,.0f}  MAE=Rs {m['MAE']:,.0f}")
print(f"\nBest model: {best_name} (R^2 = {best['R2']:.4f})")
print("Key drivers per Random Forest feature importance:")
print(imp_df.head(5).to_string(index=False))
print("\nDone. Inspect plots in the 'plots' folder.\n")