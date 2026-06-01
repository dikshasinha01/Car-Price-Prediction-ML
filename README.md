# 🚗 Car Price Prediction Using Machine Learning

## 📌 Project Overview

The price of a car depends on multiple factors such as its current market value, age, fuel type, transmission type, ownership history, and kilometers driven. Predicting car prices accurately is an important application of Machine Learning in the automobile industry.

This project uses a **Random Forest Regressor** to predict the selling price of used cars based on various vehicle attributes. The model is trained on historical car data and achieves high prediction accuracy.

---

## 🎯 Objective

- Analyze used car data.
- Perform data preprocessing and feature engineering.
- Train a Machine Learning model for price prediction.
- Evaluate model performance.
- Generate visual insights using data visualization.
- Predict the selling price of a car based on user-provided features.

---

## 📂 Dataset Information

The dataset contains information about used cars with the following attributes:

| Feature       | Description               |
| ------------- | ------------------------- |
| Car_Name      | Name of the car           |
| Year          | Manufacturing year        |
| Selling_Price | Selling price of the car  |
| Present_Price | Current market price      |
| Driven_kms    | Total kilometers driven   |
| Fuel_Type     | Petrol, Diesel or CNG     |
| Selling_type  | Dealer or Individual      |
| Transmission  | Manual or Automatic       |
| Owner         | Number of previous owners |

### Dataset Size

- Rows: 301
- Columns: 9

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn

---

## ⚙️ Program Structure

### 1. Import Required Libraries

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```

### 2. Load Dataset

```python
df = pd.read_csv("car data.csv")
```

### 3. Data Preprocessing

Create a new feature called Car_Age.

```python
df["Car_Age"] = 2025 - df["Year"]
```

Remove unnecessary columns.

```python
df.drop(["Car_Name", "Year"], axis=1, inplace=True)
```

Encode categorical columns.

```python
LabelEncoder()
```

### 4. Feature Selection

```python
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]
```

### 5. Train-Test Split

```python
train_test_split(X, y, test_size=0.2)
```

### 6. Model Training

```python
RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
```

### 7. Prediction and Evaluation

```python
model.predict(X_test)
```

Performance Metrics:

- R² Score
- MAE
- RMSE

### 8. Visualization

The project generates multiple graphs to analyze data and model performance.

---

## 📊 Model Performance

| Metric   | Value  |
| -------- | ------ |
| R² Score | 0.9593 |
| MAE      | 0.6389 |
| RMSE     | 0.9686 |

### Performance Summary

✅ 95.93% Prediction Accuracy

✅ Low Prediction Error

✅ Reliable Predictions

✅ Strong Model Performance

---

## 📈 Feature Importance

| Feature       | Importance |
| ------------- | ---------- |
| Present_Price | 88.45%     |
| Car_Age       | 6.05%      |
| Driven_kms    | 3.49%      |
| Transmission  | 1.00%      |
| Fuel_Type     | 0.65%      |
| Selling_type  | 0.35%      |
| Owner         | 0.01%      |

### Key Findings

- Present Price is the most influential feature.
- Car Age significantly affects resale value.
- Cars with higher mileage generally have lower selling prices.
- Ownership count has minimal impact on prediction.

---

## 📁 Project Structure

```text
Oasis_CarPricePrediction/
│
├── output/
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   ├── heatmap.png
│   ├── price_scatter.png
│   └── selling_price_distribution.png
│
├── car data.csv
├── carprice.py
├── app1.py
├── README.md
└── requirement.txt
```

---

## 📊 Generated Outputs

The project automatically generates and saves the following visualizations.

### 🔥 Correlation Heatmap

Shows relationships between numerical features.

Output File:

```text
output/heatmap.png
```

![Heatmap](output/heatmap.png)

---

### 📈 Selling Price Distribution

Shows how car selling prices are distributed.

Output File:

```text
output/selling_price_distribution.png
```

![Distribution](output/selling_price_distribution.png)

---

### 🚗 Present Price vs Selling Price

Shows the relationship between current market price and selling price.

Output File:

```text
output/price_scatter.png
```

![Scatter Plot](output/price_scatter.png)

---

### 🎯 Actual vs Predicted Prices

Compares actual prices with model predictions.

Output File:

```text
output/actual_vs_predicted.png
```

![Actual vs Predicted](output/actual_vs_predicted.png)

---

### ⭐ Feature Importance

Displays the importance of each feature used by the model.

Output File:

```text
output/feature_importance.png
```

![Feature Importance](output/feature_importance.png)

---

## 🚀 How to Run

### Install Dependencies

```bash
pip install -r requirement.txt
```

### Run the Project

```bash
python carprice.py
```

---

## 🎯 Conclusion

The Car Price Prediction system successfully predicts the selling price of used vehicles using Machine Learning techniques. The Random Forest Regressor achieved an R² Score of 0.9593, indicating excellent predictive performance. The generated visualizations provide valuable insights into the factors influencing car prices and the effectiveness of the trained model.

---

## 👩‍💻 Author

**Diksha Sinha**

B.Tech – Computer Science & Engineering

Data Science & Machine Learning Enthusiast
