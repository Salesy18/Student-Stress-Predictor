#Importing libraries and setting page layout
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Student Stress Predictor",
    page_icon="🧠",
    layout="wide"
)

#Loading the trained model
model = joblib.load('best_model.pkl')

#Adding the app title and introduction
st.title("🧠 Student Stress Risk Predictor")

st.markdown("""
This tool estimates the **likelihood of higher stress** based on student lifestyle, study habits, and personal factors.

Adjust the inputs below to explore how different factors may influence stress likelihood.
""")

#Increasing text size for readability
st.markdown("""
<style>
html, body, [class*="css"]  {
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

#Creating a two-column layout
col1, col2 = st.columns(2)

