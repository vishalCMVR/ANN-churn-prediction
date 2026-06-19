import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler,OneHotEncoder,LabelEncoder
import pickle
import streamlit as st

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🏦",
    layout="wide"
)

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1 {
    text-align: center;
    color: white;
    font-weight: 700;
}

.stButton>button {
    width: 100%;
    background: linear-gradient(90deg,#2563eb,#7c3aed);
    color: white;
    border-radius: 12px;
    height: 3.5em;
    border: none;
    font-size: 18px;
    font-weight: 600;
}

.stButton>button:hover {
    transform: scale(1.02);
}

div[data-testid="stMetric"] {
    background-color: #1E293B;
    padding: 15px;
    border-radius: 12px;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

</style>
""", unsafe_allow_html=True)

#importing pickle files
model=tf.keras.models.load_model('model.h5')

with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender=pickle.load(file)

with open('ohe_geo.pkl','rb') as file:
    ohe_geo=pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler=pickle.load(file)


#streamlit app
st.markdown("""
<h1>🏦 Customer Churn Intelligence Platform</h1>
<p style='text-align:center;color:gray;font-size:18px'>
AI-powered customer retention prediction system by VishalCMVR
</p>
""", unsafe_allow_html=True)

#sidebar
with st.sidebar:

    st.image(
        "https://cdn-icons-png.flaticon.com/512/3135/3135715.png",
        width=120
    )

    st.title("Model Info")

    st.write("""
    Neural Network Architecture

    • Input Layer

    • Dense(64, ReLU)

    • Dense(32, ReLU)

    • Dense(1, Sigmoid)

    """)

#user input

col1, col2 = st.columns(2)

with col1:
    geography = st.selectbox(
        "🌍 Geography",
        ohe_geo.categories_[0]
    )

    gender = st.selectbox(
        "👤 Gender",
        label_encoder_gender.classes_
    )

    age = st.slider("🎂 Age",18,100)

    credit_score = st.number_input(
        "💳 Credit Score",
        value=650
    )

    balance = st.number_input(
        "💰 Balance",
        value=50000.0
    )

with col2:
    tenure = st.slider(
        "📅 Tenure",
        0,
        10
    )

    num_products = st.slider(
        "📦 Products",
        1,
        4
    )

    estimated_salary = st.number_input(
        "💵 Estimated Salary",
        value=50000.0
    )

    has_cr_card = st.selectbox(
        "💳 Credit Card",
        [0,1]
    )

    is_active_member = st.selectbox(
        "🔥 Active Member",
        [0,1]
    )


#encoding geoggraphy
geo_encoded = ohe_geo.transform([[geography]]).toarray()

geo_encoded_df = pd.DataFrame(geo_encoded,columns=ohe_geo.get_feature_names_out(['Geography']))

#input dataframe
input_data = pd.DataFrame({
    'CreditScore':[credit_score],
    'Gender':[label_encoder_gender.transform([gender])[0]],
    'Age':[age],
    'Tenure':[tenure],
    'Balance':[balance],
    'NumOfProducts':[num_products],
    'HasCrCard':[has_cr_card],
    'IsActiveMember':[is_active_member],
    'EstimatedSalary':[estimated_salary]
})

input_data = pd.concat([input_data, geo_encoded_df],axis=1)

#scale the input data
input_scaled=scaler.transform(input_data)

#predict churn
if st.button("Predict"):

    prediction = model.predict(input_scaled)
    prediction_prob = prediction[0][0]

    st.metric(
    label="Churn Probability",
    value=f"{prediction_prob:.2%}"
)

    if prediction_prob > 0.5:

        st.error(
            f"⚠️ High Risk Customer\n\n"
            f"Predicted Churn Probability: {prediction_prob:.2%}"
        )

    else:

        st.success(
            f"✅ Customer Likely To Stay\n\n"
            f"Predicted Churn Probability: {prediction_prob:.2%}"
        )

