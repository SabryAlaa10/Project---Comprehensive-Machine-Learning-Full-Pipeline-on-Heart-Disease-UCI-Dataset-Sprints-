import streamlit as st
import joblib
import pandas as pd
import numpy as np

def load_data_from_uci():
    """تحميل مجموعة بيانات أمراض القلب من مستودع UCI (Cleveland processed)"""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    
    column_names = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]
    
    df = pd.read_csv(url, names=column_names, na_values='?')
    df['target'] = (df['target'] > 0).astype(int)
    return df

# تحميل النموذج
@st.cache_resource
def load_model():
    try:
        return joblib.load('final_model.pkl')
    except FileNotFoundError:
        try:
            return joblib.load('models/optimized_model.pkl')
        except FileNotFoundError:
            try:
                return joblib.load('models/best_model.pkl')
            except FileNotFoundError:
                st.error("No trained model found. Please run the training notebooks first.")
                return None

st.title("Heart Disease Prediction")
st.write("Enter patient information to predict heart disease risk")

# تحميل النموذج
model = load_model()

if model is not None:
    # إدخال البيانات
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.slider('Age', 20, 80, 50)
        sex = st.selectbox('Sex', ['Female', 'Male'])
        cp = st.selectbox('Chest Pain Type', ['Typical Angina', 'Atypical Angina', 'Non-Anginal Pain', 'Asymptomatic'])
        trestbps = st.slider('Resting Blood Pressure', 90, 200, 120)
        chol = st.slider('Cholesterol', 100, 400, 200)
        fbs = st.selectbox('Fasting Blood Sugar > 120', ['No', 'Yes'])
        
    with col2:
        restecg = st.selectbox('Resting ECG', ['Normal', 'ST-T Abnormality', 'LV Hypertrophy'])
        thalach = st.slider('Max Heart Rate', 60, 220, 150)
        exang = st.selectbox('Exercise Induced Angina', ['No', 'Yes'])
        oldpeak = st.slider('ST Depression', 0.0, 6.0, 1.0, 0.1)
        slope = st.selectbox('ST Slope', ['Upsloping', 'Flat', 'Downsloping'])
        ca = st.selectbox('Number of Major Vessels', [0, 1, 2, 3])
        thal = st.selectbox('Thalassemia', ['Normal', 'Fixed Defect', 'Reversible Defect'])
    
    if st.button('Predict'):
        # تحضير البيانات
        input_data = {
            'age': age,
            'sex': 1 if sex == 'Male' else 0,
            'cp': ['Typical Angina', 'Atypical Angina', 'Non-Anginal Pain', 'Asymptomatic'].index(cp),
            'trestbps': trestbps,
            'chol': chol,
            'fbs': 1 if fbs == 'Yes' else 0,
            'restecg': ['Normal', 'ST-T Abnormality', 'LV Hypertrophy'].index(restecg),
            'thalach': thalach,
            'exang': 1 if exang == 'Yes' else 0,
            'oldpeak': oldpeak,
            'slope': ['Upsloping', 'Flat', 'Downsloping'].index(slope),
            'ca': ca,
            'thal': ['Normal', 'Fixed Defect', 'Reversible Defect'].index(thal)
        }
        
        # تحويل إلى DataFrame
        input_df = pd.DataFrame([input_data])
        
        try:
            # التنبؤ
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0, 1]
            
            # عرض النتائج
            if prediction == 1:
                st.error(f"⚠️ High Risk of Heart Disease (Probability: {probability:.2%})")
            else:
                st.success(f"✅ Low Risk of Heart Disease (Probability: {probability:.2%})")
                
        except Exception as e:
            st.error(f"Error in prediction: {str(e)}")
    
    # إضافة معلومات إضافية
    with st.expander("About this model"):
        st.write("""
        This model was trained on the UCI Heart Disease dataset using machine learning techniques.
        The model considers various factors including:
        - Age, sex, and chest pain type
        - Blood pressure and cholesterol levels
        - ECG results and exercise stress test results
        - Other cardiac indicators
        
        **Note**: This is for educational purposes only and should not replace professional medical advice.
        """)
else:
    st.error("Model not found. Please train the model first by running the notebooks.")