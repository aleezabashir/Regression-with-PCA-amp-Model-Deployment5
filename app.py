import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import joblib  # for saving model, scaler, PCA

# =========================
# Page config & professional theme
# =========================
st.set_page_config(
    page_title="🏠 California Housing Predictor",
    page_icon="🏡",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {background-color: #f7f7f7;}
.big-font {font-size:40px !important; color: #2c3e50; font-weight:bold; text-align:center;}
div.stButton > button {background-color: #3498db; color: white; height:3em; width:100%; border-radius:10px; font-size:18px;}
.stNumberInput input {border-radius: 5px; height:2em;}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="big-font">🏠 California Housing Price Prediction</h1>', unsafe_allow_html=True)

# =========================
# Load dataset
# =========================
data = fetch_california_housing(as_frame=True)
df = data.frame
X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]

# =========================
# EDA Section
# =========================
st.subheader("📊 Dataset Exploration")
st.write("**Shape of Features (X):**", X.shape)
st.write("**Shape of Target (y):**", y.shape)
st.write("**First 5 rows of the dataset:**")
st.dataframe(df.head())
st.write("**Summary statistics:**")
st.dataframe(df.describe())
st.write("**Missing values in dataset:**")
st.dataframe(df.isnull().sum())

# =========================
# Preprocessing & Train-Test Split
# =========================
scaler = StandardScaler()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# PCA Analysis
# =========================
pca_95 = PCA(n_components=0.95)
X_train_pca = pca_95.fit_transform(X_train_scaled)
X_test_pca = pca_95.transform(X_test_scaled)

pca_99 = PCA(n_components=0.99)
pca_99.fit(X_train_scaled)

st.subheader("🔹 PCA Analysis")
st.write("Number of components for 95% variance:", pca_95.n_components_)
st.write("Number of components for 99% variance:", pca_99.n_components_)
st.write("Explained variance ratio (95% PCA):")
st.dataframe(np.round(pca_95.explained_variance_ratio_, 4))

# =========================
# Model Training & Evaluation
# =========================
model = LinearRegression()
model.fit(X_train_pca, y_train)
y_pred = model.predict(X_test_pca)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

st.subheader("📈 Model Evaluation")
st.write("R² Score on Test Set:", round(r2, 4))
st.write("Mean Absolute Error (MAE) on Test Set:", round(mae, 4))

# =========================
# Save trained objects with joblib
# =========================
joblib.dump(model, "linear_reg_pca_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(pca_95, "pca.pkl")
st.success("✅ Model, Scaler, and PCA saved successfully!")

# =========================
# Streamlit User Input & Prediction
# =========================
st.subheader("💡 Predict Median House Value")
st.markdown("Enter the housing feature values below:")

# Sidebar Inputs
st.sidebar.header("Enter Features")
MedInc = st.sidebar.number_input("Median Income (in $10,000s)", value=3.0, step=0.1)
HouseAge = st.sidebar.number_input("House Age (years)", value=20.0, step=1.0)
AveRooms = st.sidebar.number_input("Average Rooms", value=5.0, step=0.1)
AveBedrms = st.sidebar.number_input("Average Bedrooms", value=1.0, step=0.1)
Population = st.sidebar.number_input("Population", value=1000.0, step=1.0)
AveOccup = st.sidebar.number_input("Average Occupancy", value=3.0, step=0.1)
Latitude = st.sidebar.number_input("Latitude", value=34.0, step=0.01)
Longitude = st.sidebar.number_input("Longitude", value=-118.0, step=0.01)

if st.button("Predict House Value"):
    input_data = np.array([[MedInc, HouseAge, AveRooms, AveBedrms,
                            Population, AveOccup, Latitude, Longitude]])
    input_scaled = scaler.transform(input_data)
    input_pca = pca_95.transform(input_scaled)
    prediction = model.predict(input_pca)
    st.success(f"🏡 Predicted Median House Value: ${prediction[0]*100000:.2f}")
