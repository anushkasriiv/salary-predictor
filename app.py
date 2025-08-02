import streamlit as st
import pickle
import pandas as pd

# Load the trained model
with open('salary_predictor.pkl', 'rb') as f:
    model = pickle.load(f)

st.title("💼 Employee Salary Prediction App")

# User Inputs
job_title = st.selectbox("Job Title", ["Engineer", "Executive", "Intern", "Analyst"])
experience = st.slider("Years of Experience", 0, 40, 1)
education = st.selectbox("Education Level", ["Bachelor", "Master", "PhD"])
location = st.selectbox("Location", ["Austin", "Seattle", "New York"])

# Predict
if st.button("Predict Salary"):
    input_data = pd.DataFrame([{
        "Job Title": job_title,
        "Experience_Years": experience,
        "Education_Level": education,
        "Location": location
    }])
    
    predicted_salary = model.predict(input_data)[0]
    st.success(f"💰 Predicted Salary: Rupees {int(predicted_salary):,}")
