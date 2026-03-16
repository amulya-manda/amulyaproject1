import streamlit as st
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder

st.title("🛍️ E-Shop Clothing Customer Prediction")

# Load trained model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Load dataset
df = pd.read_csv("e-shop clothing 2008.csv", delimiter=';')

# Create encoders
month_encoder = LabelEncoder()
colour_encoder = LabelEncoder()
model_encoder = LabelEncoder()

# Fit encoders using dataset
month_encoder.fit(df['month'])
colour_encoder.fit(df['colour'])
model_encoder.fit(df['page 2 (clothing model)'])

st.header("Enter Customer Details")

year = st.number_input("Year", value=2008)

month = st.selectbox("Month", month_encoder.classes_)

day = st.number_input("Day")

order = st.number_input("Order")

country = st.number_input("Country Code")

session_id = st.number_input("Session ID")

page1 = st.number_input("Page 1 Category")

# Colour entered in alphabets
colour = st.selectbox("Colour", colour_encoder.classes_)

location = st.number_input("Location")

model_photo = st.number_input("Model Photography")

price = st.number_input("Price")

price2 = st.number_input("Price 2")

page2_model = st.selectbox(
    "Page 2 Clothing Model",
    model_encoder.classes_
)

# Encode categorical values
month_encoded = month_encoder.transform([month])[0]
colour_encoded = colour_encoder.transform([colour])[0]
page2_model_encoded = model_encoder.transform([page2_model])[0]

if st.button("Predict"):

    features = np.array([[year, month_encoded, day, order,
                          country, session_id,
                          page1, colour_encoded, location,
                          model_photo, price, price2,
                          month_encoded, page2_model_encoded]])

    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)

    st.success(f"Predicted Page Value: {prediction[0]}")
    