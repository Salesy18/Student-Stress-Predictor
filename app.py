#Importing libraries and setting page layout
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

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

st.divider()

#Increasing text size for readability
st.markdown("""
<style>
html, body, [class*="css"]  {
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

st.divider()

#Creating a two-column layout
col1, col2 = st.columns(2)

# adding the input section heading

with col1:
    st.header("📊 Student Inputs")

#Adding academic factors
with col1:
    st.subheader("🎓 Academic Factors")
    year = st.selectbox('University Year', [1, 2, 3, 4])
    study_hours = st.slider('Study Hours Per Day', 0.0, 12.0, 3.0)
    class_attendance_percent = st.slider('Class Attendance (%)', 0.0, 100.0, 80.0)
    exam_prep = st.slider('Exam Preparation Days', 0, 60, 10)

#Adding lifestyle factors
with col1:
    st.subheader("🛌 Lifestyle Factors")
    sleep_hours = st.slider('Sleep Hours Per Day', 0.0, 12.0, 7.0)
    social_media = st.slider('Social Media Hours Per Day', 0.0, 12.0, 2.0)
    gaming = st.slider('Gaming Hours Per Day', 0.0, 12.0, 1.0)
    screen_time = st.slider('Other Screen Time (non-social/gaming) Hours Per Day', 0.0, 12.0, 5.0)
    exercise = st.slider('Exercise Hours Per Week', 0.0, 20.0, 3.0)
    coffee = st.slider('Coffee Consumption Per Day', 0, 10, 1)
    extracurricular = st.slider('Extracurricular Hours Per Week', 0.0, 20.0, 2.0)

#Adding personal factors
with col1:
    st.subheader("👤 Personal Factors")
    age = st.slider('Age', 16, 40, 20)
    gender = st.selectbox('Gender', ['Male', 'Female'])
    part_time = st.selectbox('Part-Time Job', ['Yes', 'No'])
    relationship = st.selectbox('Relationship Status', ['Single', 'In a Relationship'])
    income = st.selectbox('Family Income Level', ['Low', 'Middle', 'High'])
    internet = st.selectbox('Internet Quality', ['Poor', 'Average', 'Good'])

#Creating engineered feature
total_screen_time = screen_time + social_media + gaming

# Creating the input dataframe
input_data = pd.DataFrame([{
    'age': age,
    'gender': gender,
    'university_year': year,
    'study_hours_per_day': study_hours,
    'class_attendance_percent': class_attendance_percent,
    'sleep_hours': sleep_hours,
    'screen_time_hours': screen_time,
    'social_media_hours': social_media,
    'gaming_hours': gaming,
    'exercise_hours_per_week': exercise,
    'part_time_job': part_time,
    'relationship_status': relationship,
    'family_income_level': income,
    'internet_quality': internet,
    'exam_preparation_days': exam_prep,
    'coffee_consumption_per_day': coffee,
    'extracurricular_hours_per_week': extracurricular,
    'total_screen_time': total_screen_time
}])

#Adding the results section and prediction logic
with col2:
    st.header("📈 Prediction Result")

    if st.button('Predict Stress Level'):

        #Making prediction
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        #Displaying result category
        if probability < 0.33:
            st.success("🟢 Lower Risk Of Stress")
        elif probability < 0.66:
            st.warning("🟡 Moderate Risk Of Stress")
        else:
            st.error("🔴 Higher Risk Of Stress")

        #Showing probability
        st.metric(label="Probability of Higher Stress", value=f"{probability:.2%}")

        #Progress bar visual
        st.progress(float(probability))

        st.divider()

        #Lifestyle comparison chart (only shown after prediction)
        st.subheader("📊 Lifestyle Comparison")
        st.caption("Comparison of your entered values against typical student values.")

        factors = ['Study\n(hrs/day)', 'Sleep\n(hrs/day)', 'Social Media\n(hrs/day)', 'Exercise\n(hrs/week)']
        your_values = [study_hours, sleep_hours, social_media, exercise]
        typical_values = [3.0, 7.0, 2.0, 3.0]

        x = np.arange(len(factors))
        width = 0.35

        fig, ax = plt.subplots(figsize=(5, 2.5))
        ax.bar(x - width/2, your_values, width, label='Your Input')
        ax.bar(x + width/2, typical_values, width, label='Typical Student')

        ax.set_xticks(x)
        ax.set_xticklabels(factors)
        ax.set_ylabel('Hours')
        ax.set_ylim(0, 10)
        ax.legend()

        plt.tight_layout()

        st.pyplot(fig)

        st.caption("Values above the typical range may contribute to higher stress depending on the factor.")
        
        st.divider()

        #Key inputs summary
        st.subheader("🔍 Key Inputs Summary")

        st.markdown(f"**Study Hours:** {study_hours} hrs/day")
        st.markdown(f"**Sleep Hours:** {sleep_hours} hrs/day")
        st.markdown(f"**Social Media:** {social_media} hrs/day")
        st.markdown(f"**Exercise:** {exercise} hrs/week")

        st.divider()

        #Insight explanation
        st.markdown("""
            **Insight:**  
            Higher social media use and lower sleep and exercise levels are associated with increased stress likelihood.
         """)

        #Disclaimer
        st.caption("This prediction is based on patterns learned from the dataset and should not be considered a medical or psychological diagnosis.")

