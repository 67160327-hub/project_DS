import streamlit as st
import numpy as np
import pandas as pd
import joblib

# =========================
# Page config
# =========================
st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="🩺",
    layout="centered"
)

# =========================
# Load model
# =========================
@st.cache_resource
def load_model():
    model = joblib.load("model_artifacts/diabetes_pipeline.pkl")
    features = joblib.load("model_artifacts/features.pkl")
    return model, features

model, features = load_model()

# =========================
# Title
# =========================
st.title("🩺 ระบบทำนายความเสี่ยงโรคเบาหวาน")
st.write("กรอกข้อมูลเพื่อประเมินความเสี่ยง")

st.divider()

# =========================
# Input UI
# =========================
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("อายุ", min_value=1, max_value=120, value=30)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
    hbA1c = st.number_input("HbA1c Level", min_value=0.0, max_value=20.0, value=5.5)

with col2:
    glucose = st.number_input("Blood Glucose Level", min_value=0, max_value=500, value=120)
    hypertension = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    heart_disease = st.selectbox("Heart Disease", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

# categorical
gender = st.selectbox("Gender", ["Male", "Female"])
smoking = st.selectbox(
    "Smoking History",
    ["never", "former", "current", "not current", "ever", "No Info"]
)

st.divider()

# =========================
# Predict button
# =========================
if st.button("🔍 Predict"):

    # สร้าง input ตาม feature ที่ train ไว้
    input_data = pd.DataFrame([{
        "age": age,
        "bmi": bmi,
        "hbA1c_level": hbA1c,
        "blood_glucose_level": glucose,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "gender": gender,
        "smoking_history": smoking
    }])

    # เรียง column ให้ตรง
    input_data = input_data[features]

    # predict
    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0]

    st.subheader("📊 ผลลัพธ์")

    if prediction == 1:
        st.error(f"⚠️ มีความเสี่ยงเป็นเบาหวาน ({proba[1]*100:.2f}%)")
    else:
        st.success(f"✅ ไม่มีความเสี่ยง ({proba[0]*100:.2f}%)")

    # probability bar
    st.progress(float(proba[1]), text=f"ความเสี่ยง: {proba[1]*100:.2f}%")

    # show input summary
    with st.expander("📋 ข้อมูลที่กรอก"):
        st.dataframe(input_data)