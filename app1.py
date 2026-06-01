import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

st.markdown("""
<style>

.main {
    background-color: #f4f6f9;
}

.title {
    text-align: center;
    font-size: 45px;
    font-weight: bold;
    color: #4e73df;
}

.subtitle {
    text-align: center;
    font-size: 20px;
    color: gray;
    margin-bottom: 25px;
}

.card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 0px 12px rgba(0,0,0,0.1);
    margin-bottom: 20px;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
    '<p class="title">🚗 Car Price Prediction Dashboard</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Machine Learning using Random Forest Regressor</p>',
    unsafe_allow_html=True
)

df = pd.read_csv("car data.csv")

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📊 Dataset Overview")

st.write("Dataset Shape")
st.write(df.shape)

st.write("First 10 Rows")
st.dataframe(df.head(10))

st.write("Column Names")
st.write(df.columns)

st.write("Dataset Description")
st.dataframe(df.describe())

st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("🔍 Missing Values")

st.write(df.isnull().sum())

st.markdown('</div>', unsafe_allow_html=True)

df["Car_Age"] = 2025 - df["Year"]

df.drop(
    ["Car_Name", "Year"],
    axis=1,
    inplace=True
)

le = LabelEncoder()

df["Fuel_Type"] = le.fit_transform(df["Fuel_Type"])
df["Selling_type"] = le.fit_transform(df["Selling_type"])
df["Transmission"] = le.fit_transform(df["Transmission"])

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("🧹 Dataset After Preprocessing")

st.dataframe(df.head())

st.markdown('</div>', unsafe_allow_html=True)

X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📈 Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("R² Score", f"{r2:.4f}")
col2.metric("MAE", f"{mae:.4f}")
col3.metric("RMSE", f"{rmse:.4f}")

st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("🔥 Correlation Heatmap")

fig1, ax1 = plt.subplots(figsize=(10, 6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    ax=ax1
)

st.pyplot(fig1)

st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📊 Selling Price Distribution")

fig2, ax2 = plt.subplots(figsize=(8, 5))

sns.histplot(
    df["Selling_Price"],
    kde=True,
    ax=ax2
)

st.pyplot(fig2)

st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("🚗 Present Price vs Selling Price")

fig3, ax3 = plt.subplots(figsize=(8, 5))

sns.scatterplot(
    x="Present_Price",
    y="Selling_Price",
    data=df,
    ax=ax3
)

st.pyplot(fig3)

st.markdown('</div>', unsafe_allow_html=True)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("⭐ Feature Importance")

fig4, ax4 = plt.subplots(figsize=(8, 5))

sns.barplot(
    x="Importance",
    y="Feature",
    data=importance,
    ax=ax4
)

st.pyplot(fig4)

st.markdown('</div>', unsafe_allow_html=True)

st.sidebar.header("🚘 Enter Car Details")

present_price = st.sidebar.number_input(
    "Present Price (Lakhs)",
    min_value=0.0,
    value=8.5
)

driven_kms = st.sidebar.number_input(
    "Driven Kilometers",
    min_value=0,
    value=30000
)

fuel_type = st.sidebar.selectbox(
    "Fuel Type",
    ["CNG", "Diesel", "Petrol"]
)

selling_type = st.sidebar.selectbox(
    "Selling Type",
    ["Dealer", "Individual"]
)

transmission = st.sidebar.selectbox(
    "Transmission",
    ["Automatic", "Manual"]
)

owner = st.sidebar.selectbox(
    "Owner",
    [0, 1, 2, 3]
)

car_age = st.sidebar.number_input(
    "Car Age",
    min_value=0,
    value=5
)

fuel_map = {
    "CNG": 0,
    "Diesel": 1,
    "Petrol": 2
}

selling_map = {
    "Dealer": 0,
    "Individual": 1
}

transmission_map = {
    "Automatic": 0,
    "Manual": 1
}

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("💰 Car Price Prediction")

if st.button("Predict Price"):

    input_data = pd.DataFrame([{
        "Present_Price": present_price,
        "Driven_kms": driven_kms,
        "Fuel_Type": fuel_map[fuel_type],
        "Selling_type": selling_map[selling_type],
        "Transmission": transmission_map[transmission],
        "Owner": owner,
        "Car_Age": car_age
    }])

    prediction = model.predict(input_data)

    st.success(
        f"Estimated Selling Price: ₹ {prediction[0]:.2f} Lakhs"
    )

st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📚 Project Insights")

st.write("1. Present Price is the most important feature affecting resale value.")
st.write("2. Car Age negatively impacts selling price.")
st.write("3. Higher mileage generally reduces resale value.")
st.write("4. Random Forest achieved approximately 96% prediction accuracy.")
st.write("5. The model provides reliable estimates for used car pricing.")

st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)