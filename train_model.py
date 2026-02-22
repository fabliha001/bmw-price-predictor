# train_model.py
# Run this ONCE to train and save your Random Forest model
# Usage: python train_model.py

import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import os

print("📦 Loading dataset...")

# ─────────────────────────────────────────────
# LOAD YOUR DATA
# Download BMW dataset from Kaggle:
# https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-bmw
# Save the 'bmw.csv' file in the same folder as this script
# ─────────────────────────────────────────────

CSV_FILE = "bmw.csv"  # <-- put your CSV file name here

if not os.path.exists(CSV_FILE):
    print(f"❌ File '{CSV_FILE}' not found!")
    print("Please download the BMW dataset from Kaggle and place bmw.csv here.")
    print("Link: https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-bmw")
    exit()

df = pd.read_csv(CSV_FILE)
print(f"✅ Loaded {len(df)} records")
print(f"   Columns: {list(df.columns)}")

# ─────────────────────────────────────────────
# CLEAN DATA
# ─────────────────────────────────────────────
df = df.drop_duplicates()
df = df.dropna()
print(f"✅ After cleaning: {len(df)} records")

# ─────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────
current_year = 2024
df["age"]              = current_year - df["year"]
df["age"]              = df["age"].clip(lower=1)
df["mileage_per_year"] = df["mileage"] / df["age"]
df["price_per_year"]   = df["price"]   / df["age"]
df["depreciation"]     = df["mileage"] * 0.05

# Encode categorical variables
fuel_map  = {"Diesel": 0, "Petrol": 1, "Hybrid": 2, "Electric": 3}
trans_map = {"Manual": 0, "Semi-Automatic": 1, "Automatic": 2}

df["fuel_encoded"]  = df["fuelType"].map(fuel_map).fillna(0).astype(int)
df["trans_encoded"] = df["transmission"].map(trans_map).fillna(0).astype(int)
df["model_encoded"] = pd.factorize(df["model"])[0]

df["is_luxury"] = df["model"].isin(["7 Series","8 Series","M5","X7","i8"]).astype(int)
df["is_suv"]    = df["model"].str.startswith("X").astype(int)

df["mileage_group"] = pd.cut(df["mileage"], bins=[0,20000,60000,999999], labels=[0,1,2]).astype(int)
df["mpg_group"]     = pd.cut(df["mpg"],     bins=[0,40,60,999],          labels=[0,1,2]).astype(int)

# ─────────────────────────────────────────────
# SELECT FEATURES
# ─────────────────────────────────────────────
FEATURES = [
    "year", "mileage", "tax", "mpg", "engineSize",
    "age", "mileage_per_year", "price_per_year", "depreciation",
    "fuel_encoded", "trans_encoded", "model_encoded",
    "is_luxury", "is_suv", "mileage_group", "mpg_group"
]

# Rename engineSize if needed
if "engineSize" not in df.columns and "engine_size" in df.columns:
    df.rename(columns={"engine_size": "engineSize"}, inplace=True)

X = df[FEATURES]
y = df["price"]

# ─────────────────────────────────────────────
# TRAIN / TEST SPLIT  (70 / 15 / 15)
# ─────────────────────────────────────────────
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
X_val,   X_test, y_val,   y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)

print(f"✅ Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# ─────────────────────────────────────────────
# TRAIN RANDOM FOREST
# ─────────────────────────────────────────────
print("🌲 Training Random Forest...")
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# ─────────────────────────────────────────────
# EVALUATE
# ─────────────────────────────────────────────
y_pred = model.predict(X_test)
r2  = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"\n📊 Test Results:")
print(f"   R²  Score : {r2:.4f}")
print(f"   MAE       : £{mae:,.0f}")

# ─────────────────────────────────────────────
# SAVE MODEL
# ─────────────────────────────────────────────
with open("random_forest_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n✅ Model saved as 'random_forest_model.pkl'")
print("   Now run: streamlit run app.py")
