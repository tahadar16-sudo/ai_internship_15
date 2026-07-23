## 🛠️ Pipeline Overview

1. **Exploratory Data Analysis (EDA):** Performed feature analysis, checked for missing data, and plotted the correlation matrix.
2. **Data Preprocessing:**
   * Removed irrelevant feature (`student_id`).
   * Performed One Hot Encoding on the categorical features (`gender`, `education_level`, `uses_sleep_app`, `feels_burned_out`).
   * Conducted an 80/20 train/test split (`random_state=42`).
   * Performed standardization of the predictors using `StandardScaler`.
3. **Training and Evaluation of Model:** Fitted a `RandomForestRegressor` (`n_estimators=50`) on `gpa`.
4. **Model Artifact Persistence:** Exported trained model and scaler objects using `joblib`.
---

## 📊 Key Findings & Model Performance

* **Model Performance Metrics (Test Set):**
  * **Mean Absolute Error (MAE):** `0.2374`
  * **Root Mean Squared Error (RMSE):** `0.2924`
  * **R^2 Score:** `0.3544`
* **Top GPA Features:** `stress_level` (~25.2%), `avg_sleep_hours` (~15.4%), and `social_media_hours` (~13.6%).

---

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib