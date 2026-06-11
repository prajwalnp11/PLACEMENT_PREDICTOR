import streamlit as st
import pickle
import numpy as np

# 1. Load the saved model and scaler
with open('student_placement_model.pkl', 'rb') as file:
    model = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

# 2. Build the Web App UI
st.title("Student Placement Predictor 🎓")
st.write("Enter a student's data to predict if they will be placed!")

# Create input sliders/boxes for the user
study_hours = st.number_input("Study Hours", min_value=0, max_value=24, value=8)
exam_score = st.number_input("Exam Score", min_value=0.0, max_value=100.0, value=85.0)

# 3. Create a Predict Button
if st.button("Predict Placement"):
    
    # Format the input exactly like our training data
    input_data = np.array([[study_hours, exam_score]])
    
    # Scale the data using our saved scaler
    scaled_data = scaler.transform(input_data)
    
    # Make the prediction
    prediction = model.predict(scaled_data)
    
    # Display the result
    if prediction[0] == "Placed":
        st.success("The model predicts: **Placed** 🎉")
    else:
        st.error("The model predicts: **Not Placed** 😔")