import streamlit as st
import pandas as pd
import numpy as np
import joblib


pipeline=joblib.load("pipeline.pkl")



st.title("Heart Disease Prediction App")

gender=st.selectbox("Gender",["Male","Female"],index=0)

user_age=st.number_input("Age",min_value=1.0,max_value=100.0,value=18.0)

user_smoker=st.selectbox("CurrentSmoker",["Yes","No"],index=1)

user_cigs=st.number_input("CigsPerDay",min_value=0.0,max_value=60.0,value=0.0)

user_bpmeds=st.selectbox("BPMeds",["Yes","No"],index=1)

user_stroke=st.selectbox("PrevalentStroke",["Yes","No"],index=1)

user_hyp=st.selectbox("PrevalentHyp",["Yes","No"],index=1)

user_diabetic=st.selectbox("Diabetes",["Yes","No"],index=1)

user_tochol=st.number_input("TotChol",min_value=100.0,max_value=400.0,value=200.0)

userbp=st.number_input("SysBP",min_value=80.0,max_value=200.0,value=120.0)

userdiabp=st.number_input("DiaBP", min_value=50.0,max_value=120.0,value=80.0)

userbmi=st.number_input("BMI", min_value=10.0,max_value=50.0,value=22.0)

user_heart=st.number_input("heartRate", min_value=40.0,max_value=180.0,value=70.0)

user_glucose=st.number_input("glucose", min_value=50.0,max_value=300.0,value=100.0)


gendr_value=1 if gender=="Male" else 0

user_smoke=1 if user_smoker=="Yes" else 0

user_bpmedsss=1 if user_bpmeds=="Yes" else 0

stroke=1 if user_stroke=="Yes" else 0
hyp=1 if user_hyp=="Yes" else 0
diabetessss=1 if user_diabetic=="Yes" else 0



all_columns={
    "male": gendr_value,
    "age": user_age,
    "currentSmoker":user_smoke,
    "cigsPerDay":user_cigs,
    "BPMeds":user_bpmedsss,
    "prevalentStroke":stroke,
    "prevalentHyp":hyp,
    "diabetes":diabetessss,
    "totChol":user_tochol,
    "sysBP":userbp,
    "diaBP":userdiabp,
    "BMI":userbmi,
    "heartRate":user_heart,
    "glucose":user_glucose
}


df=pd.DataFrame([all_columns])


if st.button("Predict"):
    prediction = pipeline.predict(df)
    if prediction[0] == 1:
        st.success("🩺 The model predicts: **High Risk of Heart Disease** 💔")
        st.markdown("Please consult a healthcare professional for further evaluation.")
    else:
        st.balloons()
        st.success("The model predicts: **Low Risk of Heart Disease!** 🎉")
        st.markdown("Keep maintaining a healthy lifestyle great job!")
