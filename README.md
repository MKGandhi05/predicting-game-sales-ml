# 🎮 Predicting Mobile Game Sales 
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge">
  <img src="https://img.shields.io/badge/Framework-Scikit--Learn%20%7C%20XGBoost-orange?style=for-the-badge">
  <img src="https://img.shields.io/badge/Explainability-SHAP-green?style=for-the-badge">

</p>

<p align="center">
  <b>📊 End-to-End Machine Learning Project: Predicting Mobile Game Sales</b>  
  <br>
  <i>Exploring how metadata, publisher performance, and genre patterns drive global game success.</i>
</p>

---



> **Author:** Medishetty Manikanta Gandhi  
> **Goal:** Build, tune, and explain models that predict global mobile game sales using historical sales and game attributes.

---

## 🧭 1. Project Overview

**Objective:**  
Predict `sales_total` (global sales) for mobile games and explain what drives sales.

**Approach:**

1. **Exploratory Data Analysis (EDA)** — inspect, clean, and understand the dataset.  
2. **Feature Engineering** — create useful variables and encode categories.  
3. **Model Building** — train several models and detect data leakage.  
4. **Model Tuning** — tune XGBoost for best generalization.  
5. **Ensemble & Explainability** — combine models and interpret predictions with SHAP.  
6. **Deliverables** — cleaned datasets, trained models, and interpretability outputs.

**Artifacts Created:**

| File | Description |
|------|--------------|
| `cleaned_game_sales1.csv` | Cleaned dataset after EDA and basic feature engineering |
| `cleaned_game_sales2.csv` | Enriched dataset with advanced engineered features |
| `xgb_tuned_model.joblib` | Tuned XGBoost regression model |
| `final_xgb_rf_ensemble.joblib` | Ensemble of XGBoost + RandomForest |
| `shap_feature_importance.csv` | Feature importances derived from SHAP |

---

## 🗃️ 2. Dataset Description

**Columns:**
- `title_name`: Game title (string)  
- `device_type`: Platform (e.g., Wii, NES, DS)  
- `launch_year`: Year of release  
- `game_genre`: Genre (e.g., Sports, Platform)  
- `publisher_name`: Publisher or studio  
- `sales_usa`, `sales_europe`, `sales_asia`, `sales_misc`: Regional sales  
- `sales_total`: Global sales (target)

⚠️ **Note:**  
Regional sales sum to total (`sales_total = sum(regional)`), so using them as features causes **data leakage** and must be avoided.

---

## 🔍 3. Exploratory Data Analysis (EDA)

### 3.1 Loading & Inspection
```python
import pandas as pd
df = pd.read_csv('mobile_game_sales.csv')
df.info()
df.describe()
```

### 3.2 Handling Missing Values
Found:
- `launch_year`: 271 missing (~1.6%)  
- `publisher_name`: 58 missing (~0.35%)

Fix:
```python
df['launch_year'].fillna(df['launch_year'].median(), inplace=True)
df['publisher_name'].fillna('Unknown', inplace=True)
```

### 3.3 Target Transformation
`log_sales_total = np.log1p(sales_total)`  
→ reduces skew and stabilizes regression performance.

### 3.4 Key Insights
- Top-performing genres: Platform, Shooter, Role-Playing.  
- `publisher_name` and `device_type` strongly influence total sales.  
- Regional sales perfectly correlate with total → leakage confirmed.

---

## 🧹 4. Data Cleaning Summary

- Fixed data types.  
- Filled missing values.  
- Added `log_sales_total`.  
- Exported cleaned dataset:
```python
df.to_csv('cleaned_game_sales1.csv', index=False)
```

---

## 🧠 5. Feature Engineering

**Goal:** Create predictive features from historical and contextual information.

### Core Features
- `years_since_launch = current_year - launch_year`
- `publisher_grouped`: grouped rare publishers as `"Other"`

### Publisher/Genre Aggregates
| Feature | Meaning |
|----------|----------|
| `pub_mean_sales` | Mean past sales per publisher |
| `pub_median_sales` | Median past sales per publisher |
| `pub_count` | Number of titles published |
| `genre_mean_sales` | Mean sales per genre |
| `genre_median_sales` | Median sales per genre |
| `genre_count` | Number of games per genre |

### Interaction Features
- `platform_genre = device_type + '__' + game_genre`
- `release_decade = (launch_year // 10) * 10`
- `is_classic = (years_since_launch > 15).astype(int)`
- `pub_mean_over_genre_mean = pub_mean_sales / (genre_mean_sales + eps)`
- `years_times_genre_mean = years_since_launch * genre_mean_sales`

### Encoding
```python
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['device_type_encoded'] = le.fit_transform(df['device_type'])
# same for game_genre, publisher_grouped, etc.
```

**Export enriched dataset:**
```python
df.to_csv('cleaned_game_sales2.csv', index=False)
```

---

## ⚙️ 6. Model Building

### Baseline Models
Tried: `LinearRegression`, `Ridge`, `Lasso`, `RandomForest`, `XGBoost`

Leakage lesson:  
If regional sales are included → R² ≈ **0.99 (invalid)**.  
With clean metadata → R² ≈ **0.15–0.25 (realistic)**.

---

## 🔧 7. Model Tuning (XGBoost)

### 7.1 Train/Test Split
```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

### 7.2 Hyperparameter Search
Used `RandomizedSearchCV` (n_iter=40, cv=4).  
Best parameters:
```text
{'colsample_bytree': 0.6, 'gamma': 0.1, 'learning_rate': 0.03,
 'max_depth': 4, 'min_child_weight': 7, 'n_estimators': 800,
 'reg_lambda': 2.0, 'subsample': 0.8}
```

### 7.3 Results
| Model | RMSE | MAE | R² |
|--------|------|-----|----|
| XGBoost (tuned) | 0.3415 | 0.2110 | **0.3012** |
| RandomForest | 0.376 | 0.228 | 0.152 |

✅ Tuning improved generalization and consistency.

---

## 🤝 8. Ensemble (XGBoost + RandomForest)

- Combined via `VotingRegressor([('xgb', best_xgb), ('rf', rf)])`.  
- Ensemble R² ≈ **0.307**, slightly below XGBoost but more robust.

---

## 📊 9. Explainability with SHAP

### Why SHAP?
SHAP = *SHapley Additive exPlanations* → consistent, interpretable feature attributions.

### Implementation
```python
import shap
explainer = shap.Explainer(best_xgb.predict, X_test)
shap_values = explainer(X_test)
shap.summary_plot(shap_values.values, X_test, feature_names=X_test.columns)
```

### Insights
| Rank | Feature | Insight |
|------|----------|----------|
| 1️⃣ | `pub_mean_sales` | Publisher’s past success drives future sales |
| 2️⃣ | `pub_median_sales` | Consistent publisher quality matters |
| 3️⃣ | `device_type_encoded` | Platform (Android/iOS/Wii) influences reach |
| 4️⃣ | `platform_genre_encoded` | Certain genre-platform combos outperform |
| 5️⃣ | `years_times_genre_mean` | Timing × genre trend effects |

Saved importance:
```python
mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
```

---

## 🏁 10. Final Results

- **Best Model:** Tuned XGBoost  
  R² = **0.30**, RMSE = 0.34, MAE = 0.21  
- **Ensemble Model:** R² = **0.31** (robust, stable)  
- **Top Features:** Publisher stats, device type, and platform-genre interaction.  

💡 *R² ≈ 0.3 is expected given limited metadata.*  
To reach **0.6–0.8**, include player engagement, ad spend, or temporal download features.

---

## 🧩 11. Essential Code Blocks

### A — Cleaning
```python
df['launch_year'].fillna(df['launch_year'].median(), inplace=True)
df['publisher_name'].fillna('Unknown', inplace=True)
df['log_sales_total'] = np.log1p(df['sales_total'])
```

### B — Model Training
```python
from xgboost import XGBRegressor
model = XGBRegressor(objective='reg:squarederror', random_state=42)
model.fit(X_train, y_train)
```

### C — Save Models
```python
import joblib
joblib.dump(model, 'xgb_tuned_model.joblib')
```

### D — Explainability
```python
explainer = shap.Explainer(model.predict, X_test)
shap_values = explainer(X_test)
shap.summary_plot(shap_values.values, X_test)
```

---

## ⚠️ 12. Troubleshooting & Best Practices

- Avoid **data leakage** (never use components of the target as features).  
- Prefer **`df[col] = df[col].fillna()`** instead of `inplace=True`.  
- Always **log-transform skewed targets** for regression stability.  
- For SHAP errors with XGBoost ≥ 2.x → use callable form:  
  `shap.Explainer(model.predict, X_test)`

---

🖋️ *Prepared by:* **Medishetty Manikanta Gandhi**  
