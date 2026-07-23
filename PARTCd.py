import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==========================================================
# Step 1: Select and Load Dataset
# ==========================================================
df = pd.read_csv("student_sleep_mental_health_2026.csv")

print("--- 1. Dataset Successfully Loaded ---")
print(f"Dataset Shape: {df.shape}\n")

# ==========================================================
# Step 2: Exploratory Data Analysis (EDA)
# ==========================================================
print("--- 2. Exploratory Data Analysis (EDA) ---")

print("\nFirst 5 Rows:")
print(df.head())

print("\nSummary Statistics:")
print(df.describe().T)

print("\nMissing Values Count:")
print(df.isnull().sum())

# Drop identifier
df_clean = df.drop(columns=["student_id"])

# Encode categorical variables for correlation heatmap
df_encoded = pd.get_dummies(
    df_clean, 
    columns=["gender", "education_level", "uses_sleep_app", "feels_burned_out"], 
    drop_first=True
)

# Plot Heatmap & Save (non-blocking)
plt.figure(figsize=(10, 8))
sns.heatmap(df_encoded.corr(), cmap="coolwarm", annot=False)
plt.title("Correlation Matrix - Student Health & Academic Performance")
plt.tight_layout()
plt.savefig("correlation_matrix.png")
plt.close()

# ==========================================================
# Step 3: Data Preprocessing
# ==========================================================
print("\n--- 3. Preprocessing ---")

X = df_encoded.drop(columns=["gpa"])
y = df_encoded["gpa"]

X = X.fillna(X.median())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✔ Categorical features encoded.")
print("✔ Train/Test split completed.")
print("✔ Features scaled with StandardScaler.")

# ==========================================================
# Step 4: Model Training
# ==========================================================
print("\n--- 4. Model Training ---")

rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
rf_model.fit(X_train_scaled, y_train)

print("✔ RandomForestRegressor trained successfully.")

# ==========================================================
# Step 5: Model Evaluation
# ==========================================================
print("\n--- 5. Model Evaluation ---")

y_pred = rf_model.predict(X_test_scaled)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE)     : {mae:.4f}")
print(f"Mean Squared Error (MSE)      : {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R² Score                      : {r2:.4f}")

# Plot Feature Importance & Save (non-blocking)
feature_importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(9, 5))
sns.barplot(x=feature_importances.values, y=feature_importances.index, palette="viridis")
plt.title("Feature Importance - Predictors for GPA")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

# ==========================================================
# PART D: Model Saving & Deployment Artifacts
# ==========================================================
print("\n--- Part D: Saving Model Artifacts ---")

joblib.dump(rf_model, "final_student_gpa_model.joblib")
joblib.dump(scaler, "gpa_scaler.joblib")

print("✔ Final model saved as: 'final_student_gpa_model.joblib'")
print("✔ Scaler saved as: 'gpa_scaler.joblib'")