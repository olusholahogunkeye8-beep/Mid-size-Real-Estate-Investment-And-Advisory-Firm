
# ==============================
# REAL ESTATE MODELING SCRIPT
# ==============================

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error
)

# ==============================
# 1. LOAD DATA
# ==============================

df = pd.read_csv(
    "../data/processed/cleaned_real_estate_sales.csv",
    low_memory=False
)

print("Original shape:", df.shape)

# ==============================
# 2. SAMPLE DATA (FOR SPEED)
# ==============================

df_model = df.sample(n=200_000, random_state=42)

# Clean categorical column
df_model["Residential Type"] = (
    df_model["Residential Type"]
    .astype(str)
    .replace("nan", "Unknown")
)


print("Modeling rows:", df_model.shape[0])

# ==============================
# 3. SELECT FEATURES
# ==============================

target = "Sale Amount"

numeric_features = [
    "Assessed Value",
    "List Year",
    "month"
]

categorical_features = [
    "Residential Type"
]

features = numeric_features + categorical_features

X = df_model[features]
y = df_model[target]

# ==============================
# 4. TRAIN / TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ==============================
# 5. PREPROCESSOR
# ==============================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# =========================================================
# MODEL 1: LINEAR REGRESSION
# =========================================================

linear_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)

linear_pipeline.fit(X_train, y_train)

y_pred_linear = linear_pipeline.predict(X_test)

rmse_linear = root_mean_squared_error(y_test, y_pred_linear)
mae_linear = mean_absolute_error(y_test, y_pred_linear)
r2_linear = r2_score(y_test, y_pred_linear)

print("\n===== Linear Regression Results =====")
print(f"RMSE: {rmse_linear:,.2f}")
print(f"MAE: {mae_linear:,.2f}")
print(f"R²: {r2_linear:.3f}")

# =========================================================
# MODEL 2: RANDOM FOREST
# =========================================================

rf_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            random_state=42,
            n_jobs=-1
        ))
    ]
)

rf_pipeline.fit(X_train, y_train)

y_pred_rf = rf_pipeline.predict(X_test)

rmse_rf = root_mean_squared_error(y_test, y_pred_rf)
mae_rf = mean_absolute_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print("\n===== Random Forest Results =====")
print(f"RMSE: {rmse_rf:,.2f}")
print(f"MAE: {mae_rf:,.2f}")
print(f"R²: {r2_rf:.3f}")

# =========================================================
# 6. MODEL COMPARISON
# =========================================================

comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "RMSE": [rmse_linear, rmse_rf],
    "MAE": [mae_linear, mae_rf],
    "R²": [r2_linear, r2_rf]
})

print("\n===== Model Comparison =====")
print(comparison.sort_values(by="R²", ascending=False))





# Get feature names after encoding
ohe = rf_pipeline.named_steps["preprocessor"].named_transformers_["cat"]
encoded_cat_features = ohe.get_feature_names_out(categorical_features)

all_features = numeric_features + list(encoded_cat_features)

importances = rf_pipeline.named_steps["regressor"].feature_importances_

feature_importance_df = pd.DataFrame({
    "Feature": all_features,
    "Importance": importances
}).sort_values(by="Importance", ascending=False).head(10)

print("\nTop 10 Important Features:")
print(feature_importance_df)

#
# Plot
plt.figure()
plt.barh(feature_importance_df["Feature"], feature_importance_df["Importance"])
plt.xlabel("Importance")
plt.title("Top 10 Feature Importances (Random Forest)")
plt.gca().invert_yaxis()
plt.show()





