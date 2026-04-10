# importing libraries

import streamlit as st
import pandas as pd
import joblib

# loading model

model = joblib.load('best_model.pkl')

# app title

st.title('Student Stress Risk Predictor')
st.write('Enter details to estimate stress level')

# numerical inputs

age = st.slider('Age', 16, 40, 20)
study_hours = st.slider('Study Hours Per Day', 0.0, 12.0, 3.0)
sleep_hours = st.slider('Sleep Hours', 0.0, 12.0, 7.0)
social_media = st.slider('Social Media Hours', 0.0, 12.0, 2.0)
gaming = st.slider('Gaming Hours', 0.0, 12.0, 1.0)
exercise = st.slider('Exercise Hours Per Week', 0.0, 20.0, 3.0)
screen_time = st.slider('Screen Time Hours', 0.0, 12.0, 5.0)
coffee = st.slider('Coffee Per Day', 0, 10, 1)
exam_prep = st.slider('Exam Preparation Days', 0, 60, 10)
extracurricular = st.slider('Extracurricular Hours Per Week', 0.0, 20.0, 2.0)

# categorical inputs

gender = st.selectbox('Gender', ['Male', 'Female'])
year = st.selectbox('University Year', [1, 2, 3, 4])
part_time = st.selectbox('Part-Time Job', ['Yes', 'No'])
relationship = st.selectbox('Relationship Status', ['Single', 'In a Relationship'])
income = st.selectbox('Family Income Level', ['Low', 'Middle', 'High'])
internet = st.selectbox('Internet Quality', ['Poor', 'Average', 'Good'])

# engineered feature

total_screen_time = screen_time + social_media + gaming

# creating dataframe

input_data = pd.DataFrame([{
    'age': age,
    'gender': gender,
    'university_year': year,
    'study_hours_per_day': study_hours,
    'class_attendance_percent': 80,
    'sleep_hours': sleep_hours,
    'screen_time_hours': screen_time,
    'social_media_hours': social_media,
    'gaming_hours': gaming,
    'exercise_hours_per_week': exercise,
    'part_time_job': part_time,
    'relationship_status': relationship,
    'family_income_level': income,
    'internet_quality': internet,
    'AI_tool_usage_hours': 1,
    'exam_preparation_days': exam_prep,
    'coffee_consumption_per_day': coffee,
    'extracurricular_hours_per_week': extracurricular,
    'total_screen_time': total_screen_time
}])

# prediction

if st.button('Predict Stress Level'):

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if probability < 0.33:
        level = "Lower Stress"
    elif probability < 0.66:
        level = "Moderate Stress"
    else:
        level = "Higher Stress"

    st.subheader(f'Prediction: {level}')
    st.write(f'Confidence: {probability:.2%}')

    st.caption("This is not a medical diagnosis.")