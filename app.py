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

#Adding the input section heading
with col1:
    st.header("📊 Student Inputs")

#Adding numerical input sliders
with col1:
    age = st.slider('Age', 16, 40, 20)
    class_attendance_percent = st.slider('Class Attendance (%)', 0.0, 100.0, 80.0)
    study_hours = st.slider('Study Hours Per Day', 0.0, 12.0, 3.0)
    sleep_hours = st.slider('Sleep Hours Per Day', 0.0, 12.0, 7.0)
    social_media = st.slider('Social Media Hours Per Day', 0.0, 12.0, 2.0)
    gaming = st.slider('Gaming Hours Per Day', 0.0, 12.0, 1.0)
    exercise = st.slider('Exercise Hours Per Week', 0.0, 20.0, 3.0)
    screen_time = st.slider('Screen Time Hours Per Day', 0.0, 12.0, 5.0)
    coffee = st.slider('Coffee Consumption Per Day', 0, 10, 1)
    exam_prep = st.slider('Exam Preparation Days', 0, 60, 10)
    extracurricular = st.slider('Extracurricular Hours Per Week', 0.0, 20.0, 2.0)

#Adding categorical input boxes
with col1:
    gender = st.selectbox('Gender', ['Male', 'Female'])
    year = st.selectbox('University Year', [1, 2, 3, 4])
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
            st.success("🟢 Lower Stress Likelihood")
        elif probability < 0.66:
            st.warning("🟡 Moderate Stress Likelihood")
        else:
            st.error("🔴 Higher Stress Likelihood")

        #Showing probability
        st.metric(label="Probability of Higher Stress", value=f"{probability:.2%}")

        #Progress bar visual
        st.progress(float(probability))

        st.divider()

        #Lifestyle comparison chart
        st.subheader("📊 Lifestyle Comparison")

        chart_data = pd.DataFrame({
            'Factor': ['Study Hours', 'Sleep Hours', 'Social Media Hours', 'Exercise Hours'],
            'Your Input': [study_hours, sleep_hours, social_media, exercise],
            'Typical Value': [3.0, 7.0, 2.0, 3.0]
        }).set_index('Factor')

        st.bar_chart(chart_data)

        st.divider()

        #Key inputs summary
        st.subheader("🔍 Key Inputs Summary")

        st.write(f"**Study Hours:** {study_hours}")
        st.write(f"**Sleep Hours:** {sleep_hours}")
        st.write(f"**Social Media Hours:** {social_media}")
        st.write(f"**Exercise Hours Per Week:** {exercise}")

        st.divider()

        #Insight explanation
        st.markdown("""
        **Insight:**  
        Higher social media use and lower sleep and exercise levels are associated with increased stress likelihood.
        """)

        #Disclaimer
        st.caption("This prediction is based on patterns in the dataset and is not a medical or psychological diagnosis.")

