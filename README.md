# 🧠 Diabetes Prediction Machine Learning Project

## 📌 Project Overview
โปรเจคนี้เป็นระบบ Machine Learning สำหรับทำนายความเสี่ยงของโรคเบาหวาน (Diabetes) โดยใช้ข้อมูลด้านสุขภาพของผู้ใช้งาน เช่น อายุ ค่าดัชนีมวลกาย (BMI) ระดับน้ำตาลในเลือด และประวัติทางการแพทย์

โมเดลที่ใช้คือ **Random Forest Classifier** ซึ่งเป็นอัลกอริทึมแบบ Ensemble Learning ที่สามารถจัดการกับข้อมูลที่มีความซับซ้อนได้ดี และให้ผลลัพธ์ที่มีความแม่นยำสูง

โปรเจคนี้ถูกพัฒนาโดยใช้แนวคิด **Machine Learning Pipeline** เพื่อรวมขั้นตอนการเตรียมข้อมูล (Preprocessing) และการสร้างโมเดลไว้ในกระบวนการเดียว ทำให้สะดวกต่อการใช้งานและ deployment ในอนาคต

---

## 🎯 Objectives
- สร้างโมเดลสำหรับทำนายความเสี่ยงโรคเบาหวาน
- ศึกษาและฝึกการใช้ Machine Learning Pipeline
- จัดการข้อมูลทั้งแบบตัวเลข (numerical) และ categorical
- ประเมินประสิทธิภาพของโมเดลด้วย metrics ต่าง ๆ
- บันทึกโมเดลเพื่อนำไปใช้งานจริง (model deployment)

---

## 📊 Dataset
Dataset ที่ใช้ประกอบด้วยข้อมูลสุขภาพ เช่น:

### 🔢 Numerical Features
- age (อายุ)
- bmi (ดัชนีมวลกาย)
- hbA1c_level (ระดับน้ำตาลสะสม)
- blood_glucose_level (ระดับน้ำตาลในเลือด)

### 🧾 Categorical Features
- gender (เพศ)
- smoking_history (ประวัติการสูบบุหรี่)

### ✅ Binary Features
- hypertension (ความดันโลหิตสูง)
- heart_disease (โรคหัวใจ)

### 🎯 Target Variable
- diabetes (0 = ไม่มีเบาหวาน, 1 = มีเบาหวาน)

---

## ⚙️ Data Preprocessing
เพื่อให้โมเดลสามารถเรียนรู้ข้อมูลได้อย่างมีประสิทธิภาพ มีการเตรียมข้อมูลดังนี้:

- **StandardScaler** ใช้กับข้อมูลตัวเลข เพื่อปรับให้อยู่ใน scale เดียวกัน
- **OneHotEncoder** ใช้แปลงข้อมูล categorical ให้เป็นตัวเลข
- **Passthrough** ใช้กับ binary features ที่เป็น 0/1 อยู่แล้ว

การใช้ `ColumnTransformer` ช่วยให้สามารถ preprocess แต่ละประเภทของข้อมูลได้อย่างเหมาะสมใน pipeline เดียว

---

## 🏗️ Model Architecture
โมเดลที่ใช้:
- RandomForestClassifier
- จำนวนต้นไม้ (n_estimators) = 100
- ใช้ random_state เพื่อให้ผลลัพธ์ reproducible

ข้อดีของ Random Forest:
- ลด overfitting
- รองรับข้อมูลหลากหลายรูปแบบ
- ไม่ต้อง normalize มากนัก (แต่ยังใช้ร่วมกับ preprocessing ได้)

---

## 🔄 Machine Learning Pipeline
โปรเจคนี้ใช้ `Pipeline` เพื่อรวม:
1. Data Preprocessing
2. Model Training

ข้อดี:
- ลดความผิดพลาดในการ preprocess ซ้ำ
- ใช้งานง่ายตอน predict
- เหมาะสำหรับ deployment

---

## 📈 Model Evaluation
ใช้ metrics ดังนี้:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Confusion Matrix ใช้เพื่อดู:
- True Positive
- True Negative
- False Positive
- False Negative

---

## 💾 Model Saving & Loading
ใช้ `joblib` ในการบันทึกโมเดล:

- `diabetes_pipeline.pkl` → pipeline ทั้งหมด (preprocessing + model)
- `features.pkl` → รายชื่อ feature ที่ใช้

การบันทึกช่วยให้สามารถนำโมเดลไปใช้งานภายหลังได้โดยไม่ต้อง train ใหม่

---

## 🧪 Example Prediction
ตัวอย่างการใช้งานโมเดล:

- รับ input ข้อมูลผู้ใช้
- แปลงเป็น DataFrame
- เรียง column ให้ตรงกับ feature
- ส่งเข้า model เพื่อ predict

ผลลัพธ์:
- 0 → ไม่มีความเสี่ยง
- 1 → มีความเสี่ยงเป็นเบาหวาน

---

## 📁 Project Structure