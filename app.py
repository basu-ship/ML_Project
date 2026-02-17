import streamlit as st
import numpy as np
import joblib
import pandas as pd

# Load model and scaler
model = joblib.load('exam_score_model.pkl')
scaler = joblib.load('scaler.pkl')

st.set_page_config(page_title="Student Exam Score Predictor")

st.title("📘 Student Exam Score Prediction App")
st.write("Predict student exam performance based on academic and lifestyle factors.")

# Sidebar Inputs
st.sidebar.header("Input Student Details")

age = st.sidebar.slider("Age", 17, 25, 20)
study_hours = st.sidebar.slider("Study Hours per Day", 0.0, 10.0, 3.5)
social_media = st.sidebar.slider("Social Media Hours", 0.0, 8.0, 2.5)
netflix = st.sidebar.slider("Netflix Hours", 0.0, 6.0, 1.8)
attendance = st.sidebar.slider("Attendance Percentage", 50, 100, 85)
sleep = st.sidebar.slider("Sleep Hours", 3.0, 10.0, 6.5)
exercise = st.sidebar.slider("Exercise Frequency (per week)", 0, 7, 3)
mental_health = st.sidebar.slider("Mental Health Rating", 1, 10, 5)

gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])
part_time = st.sidebar.selectbox("Part-Time Job", ["Yes", "No"])
diet = st.sidebar.selectbox("Diet Quality", ["Poor", "Fair", "Good"])
parent_edu = st.sidebar.selectbox("Parental Education", ["High School", "Bachelor", "Master"])
internet = st.sidebar.selectbox("Internet Quality", ["Poor", "Average", "Good"])
extra = st.sidebar.selectbox("Extracurricular Participation", ["Yes", "No"])

# Convert input to DataFrame
input_data = pd.DataFrame({
    'age': [age],
    'study_hours_per_day': [study_hours],
    'social_media_hours': [social_media],
    'netflix_hours': [netflix],
    'attendance_percentage': [attendance],
    'sleep_hours': [sleep],
    'exercise_frequency': [exercise],
    'mental_health_rating': [mental_health],
    'gender_Male': [1 if gender == "Male" else 0],
    'gender_Other': [1 if gender == "Other" else 0],
    'part_time_job_Yes': [1 if part_time == "Yes" else 0],
    'diet_quality_Fair': [1 if diet == "Fair" else 0],
    'diet_quality_Good': [1 if diet == "Good" else 0],
    'parental_education_level_High School': [1 if parent_edu == "High School" else 0],
    'parental_education_level_Master': [1 if parent_edu == "Master" else 0],
    'internet_quality_Good': [1 if internet == "Good" else 0],
    'internet_quality_Average': [1 if internet == "Average" else 0],
    'extracurricular_participation_Yes': [1 if extra == "Yes" else 0]
})

# Scale data
input_scaled = scaler.transform(input_data)

# Prediction
if st.button("Predict Exam Score"):
    prediction = model.predict(input_scaled)
    st.success(f"🎯 Predicted Exam Score: **{prediction[0]:.2f}**")
