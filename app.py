
import streamlit as st
import joblib
import pandas as pd

# STEP 1: PAGE CONFIGURATION

st.set_page_config(
    page_title="Salary Prediction",
    page_icon="💼",
    layout="centered"
)

# STEP 2: LOAD MODEL

model = joblib.load("salary_training_model.pkl")

# STEP 3: APP TITLE

st.title("Salary Prediction App")

st.write(
    "Predict Salary based on Hours Studied"
)

st.divider()

# STEP 4: SIDEBAR INPUT

st.sidebar.header("Employee Information")

hours = st.sidebar.number_input(
    "Hours Studied",
    min_value=0,
    max_value=24,
    value=5,
    step=1
)

# STEP 5: PREDICTION

if st.button("Predict Salary"):

    input_data = pd.DataFrame({
        "Hours_Studied": [hours]
    })

    prediction = model.predict(input_data)

    st.subheader("Prediction Result")

    st.success(
        f"Predicted Salary: {prediction[0]:,.2f}"
    )

    st.write("Hours Studied:", hours)
