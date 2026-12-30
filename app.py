import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Insurance Response Predictor", page_icon="🚗", layout="centered")

st.title("🚗 Insurance Customer Response Prediction")
st.markdown("Predict whether a customer will accept a vehicle insurance policy offer using our **Random Forest Model (ROC-AUC: 0.8544)**.")

@st.cache_resource
def train_model():
    df = pd.read_csv('data.csv')
    df_clean = df.drop(columns=['id']).copy()
    
    # Feature Engineering
    df_clean['Age_License_Score'] = df_clean['Age'] * df_clean['Driving_License']
    df_clean['Premium_per_Vintage'] = df_clean['Annual_Premium'] / (df_clean['Vintage'] + 1)
    df_clean['Uninsured_Damaged_Flag'] = np.where(
        (df_clean['Previously_Insured'] == 0) & (df_clean['Vehicle_Damage'] == 'Yes'), 1, 0
    )
    
    # Encoding
    df_clean['Gender'] = df_clean['Gender'].map({'Male': 1, 'Female': 0})
    df_clean['Vehicle_Damage'] = df_clean['Vehicle_Damage'].map({'Yes': 1, 'No': 0})
    df_clean['Vehicle_Age'] = df_clean['Vehicle_Age'].map({'< 1 Year': 0, '1-2 Year': 1, '> 2 Years': 2})
    
    X = df_clean.drop(columns=['Response'])
    y = df_clean['Response']
    
    num_cols = ['Age', 'Region_Code', 'Annual_Premium', 'Policy_Sales_Channel', 
                'Vintage', 'Age_License_Score', 'Premium_per_Vintage']
    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])
    
    model = RandomForestClassifier(n_estimators=50, max_depth=10, class_weight='balanced', n_jobs=-1, random_state=42)
    model.fit(X, y)
    return model, scaler

with st.spinner("Loading AI Model..."):
    model, scaler = train_model()

st.subheader("📋 Enter Customer & Vehicle Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.slider("Customer Age", 18, 85, 38)
    driving_license = st.selectbox("Has Driving License?", ["Yes", "No"])
    region_code = st.number_input("Region Code", min_value=0.0, max_value=60.0, value=28.0)
    previously_insured = st.selectbox("Previously Insured?", ["No", "Yes"])

with col2:
    vehicle_age = st.selectbox("Vehicle Age", ["< 1 Year", "1-2 Year", "> 2 Years"])
    vehicle_damage = st.selectbox("Past Vehicle Damage?", ["Yes", "No"])
    annual_premium = st.number_input("Annual Premium (₹)", min_value=2000.0, max_value=500000.0, value=35000.0)
    policy_channel = st.number_input("Policy Sales Channel", min_value=1.0, max_value=200.0, value=26.0)
    vintage = st.slider("Vintage (Days Associated)", 10, 300, 150)

if st.button("🔍 Predict Customer Response", use_container_width=True):
    gender_val = 1 if gender == "Male" else 0
    dl_val = 1 if driving_license == "Yes" else 0
    prev_ins_val = 1 if previously_insured == "Yes" else 0
    dmg_val = 1 if vehicle_damage == "Yes" else 0
    veh_age_map = {"< 1 Year": 0, "1-2 Year": 1, "> 2 Years": 2}
    veh_age_val = veh_age_map[vehicle_age]

    age_license_score = age * dl_val
    premium_per_vintage = annual_premium / (vintage + 1)
    uninsured_damaged_flag = 1 if (prev_ins_val == 0 and dmg_val == 1) else 0

    input_df = pd.DataFrame([{
        'Gender': gender_val,
        'Age': age,
        'Driving_License': dl_val,
        'Region_Code': region_code,
        'Previously_Insured': prev_ins_val,
        'Vehicle_Age': veh_age_val,
        'Vehicle_Damage': dmg_val,
        'Annual_Premium': annual_premium,
        'Policy_Sales_Channel': policy_channel,
        'Vintage': vintage,
        'Age_License_Score': age_license_score,
        'Premium_per_Vintage': premium_per_vintage,
        'Uninsured_Damaged_Flag': uninsured_damaged_flag
    }])

    num_cols = ['Age', 'Region_Code', 'Annual_Premium', 'Policy_Sales_Channel', 
                'Vintage', 'Age_License_Score', 'Premium_per_Vintage']
    input_df[num_cols] = scaler.transform(input_df[num_cols])

    prob = model.predict_proba(input_df)[0][1] * 100

    st.markdown("---")
    if prob >= 70:
        st.success(f"🔥 **High Potential Lead!** Buying Probability: **{prob:.2f}%** (Recommended for immediate sales call)")
    elif prob >= 40:
        st.warning(f"⚡ **Medium Potential Lead.** Buying Probability: **{prob:.2f}%** (Send email/SMS offer)")
    else:
        st.error(f"❄️ **Low Potential Lead.** Buying Probability: **{prob:.2f}%** (Do not prioritize outbound call)")
