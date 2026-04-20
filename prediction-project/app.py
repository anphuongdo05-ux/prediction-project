import streamlit as st
import joblib

# load model
model = joblib.load("model.pkl")

st.title("House Price Prediction")

area = st.number_input("Area")
bedrooms = st.number_input("Bedrooms")

if st.button("Predict"):
    result = model.predict([[area, bedrooms]])
    st.success(f"Estimated price: {result[0]}")