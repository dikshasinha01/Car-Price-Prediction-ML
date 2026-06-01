
# CAR PRICE PREDICTION USING MACHINE LEARNING


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# LOAD DATASET


df = pd.read_csv("car data.csv")

print("\n===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== DATASET SHAPE =====")
print(df.shape)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())


# PREPROCESSING


df["Car_Age"] = 2025 - df["Year"]

df.drop(["Car_Name", "Year"], axis=1, inplace=True)

le = LabelEncoder()

df["Fuel_Type"] = le.fit_transform(df["Fuel_Type"])
df["Selling_type"] = le.fit_transform(df["Selling_type"])
df["Transmission"] = le.fit_transform(df["Transmission"])

print("\n===== PROCESSED DATASET =====")
print(df.head())


# VISUALIZATION


plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("heatmap.png")
plt.close()

plt.figure(figsize=(8,5))
sns.histplot(df["Selling_Price"], kde=True)
plt.title("Selling Price Distribution")
plt.savefig("selling_price_distribution.png")
plt.close()

plt.figure(figsize=(8,5))
sns.scatterplot(
    x="Present_Price",
    y="Selling_Price",
    data=df
)
plt.title("Present Price vs Selling Price")
plt.savefig("price_scatter.png")
plt.close()


# FEATURES & TARGET


X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]


# TRAIN TEST SPLIT


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# MODEL TRAINING


model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)


# PREDICTION


y_pred = model.predict(X_test)


# EVALUATION


r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n===== MODEL PERFORMANCE =====")
print("R² Score :", round(r2, 4))
print("MAE      :", round(mae, 4))
print("RMSE     :", round(rmse, 4))


# ACTUAL VS PREDICTED GRAPH


plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Price")
plt.savefig("actual_vs_predicted.png")
plt.close()


# FEATURE IMPORTANCE


importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(importance)

plt.figure(figsize=(8,5))
sns.barplot(
    x="Importance",
    y="Feature",
    data=importance
)
plt.title("Feature Importance")
plt.savefig("feature_importance.png")
plt.close()


# SAMPLE PREDICTION


sample_car = pd.DataFrame([{
    "Present_Price": 8.5,
    "Driven_kms": 30000,
    "Fuel_Type": 2,
    "Selling_type": 0,
    "Transmission": 1,
    "Owner": 0,
    "Car_Age": 5
}])

prediction = model.predict(sample_car)

print("\n===== SAMPLE PREDICTION =====")
print("Predicted Car Price:", round(prediction[0], 2), "Lakhs")


# COMPARISON TABLE


comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\n===== ACTUAL VS PREDICTED (TOP 10) =====")
print(comparison.head(10))

print("\nProject Executed Successfully!")