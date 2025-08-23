import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime

# Load models with error handling
try:
    xgb_model = joblib.load('xgboost_model.pkl')
    lgbm_model = joblib.load('lightgbm_model.pkl')
    ensemble_model = joblib.load('best_model.pkl')
    st.success("✅ Models loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading models: {str(e)}")
    st.stop()

# Preprocessor configuration (must match notebook)
num_features = ['age', 'educational-num', 'capital-gain', 'capital-loss', 
               'hours-per-week', 'capital-net', 'hours-age-ratio',
               'capital-ratio', 'work-experience']

cat_features = ['workclass', 'education', 'marital-status', 'occupation', 
               'relationship', 'race', 'gender', 'native-country', 
               'age-group', 'hours-group', 'education-occupation',
               'high-education', 'managerial-role', 'married']

# Feature metadata
with st.sidebar:
    st.header("Model Information")
    st.markdown("""
    **Model Architecture:**
    - Stacking Ensemble (XGBoost + LightGBM)
    - Optimized hyperparameters
    - Advanced feature engineering
    
    **Performance Metrics:**
    - Accuracy: 83.04%
    - Recall (High Income): 86.26%
    - ROC AUC: 0.841
    """)
    st.caption("Last updated: " + datetime.now().strftime("%Y-%m-%d %H:%M"))

# UI Configuration
st.set_page_config(page_title="Income Prediction App", layout="wide")
st.title("💰 Income Prediction Dashboard")
st.subheader("Predict whether income exceeds $50K/yr based on census data")

# Input sections
col1, col2 = st.columns(2)

with col1:
    st.header("Personal Information")
    age = st.slider("Age", 17, 90, 35)
    workclass = st.selectbox("Workclass", ['Private', 'Self-emp-not-inc', 'Local-gov', 
                                          'State-gov', 'Self-emp-inc', 'Federal-gov'])
    education = st.selectbox("Education", ['HS-grad', 'Some-college', 'Bachelors', 
                                          'Masters', 'Assoc-voc', 'Assoc-acdm', 
                                          'Doctorate', 'Prof-school'])
    marital_status = st.selectbox("Marital Status", ['Never-married', 'Married-civ-spouse', 
                                                    'Divorced', 'Separated', 'Widowed'])
    relationship = st.selectbox("Relationship", ['Husband', 'Wife', 'Not-in-family', 
                                                'Own-child', 'Unmarried', 'Other-relative'])
    race = st.selectbox("Race", ['White', 'Black', 'Asian-Pac-Islander', 
                                'Amer-Indian-Eskimo', 'Other'])
    gender = st.radio("Gender", ['Male', 'Female'])
    native_country = st.selectbox("Native Country", ['United-States', 'Mexico', 'Philippines', 
                                                    'Germany', 'Canada', 'India', 'England'])

with col2:
    st.header("Employment & Finances")
    occupation = st.selectbox("Occupation", ['Prof-specialty', 'Craft-repair', 'Exec-managerial', 
                                            'Adm-clerical', 'Sales', 'Other-service', 
                                            'Machine-op-inspct', 'Tech-support'])
    education_num = st.slider("Education Level (1-16)", 1, 16, 9,
                             help="Numerical representation of education level")
    capital_gain = st.number_input("Capital Gain ($)", 0, 100000, 0)
    capital_loss = st.number_input("Capital Loss ($)", 0, 5000, 0)
    hours_per_week = st.slider("Hours per Week", 1, 100, 40)
    
    # Auto-calculated engineered features
    st.subheader("Engineered Features")
    capital_net = capital_gain - capital_loss
    hours_age_ratio = hours_per_week / age if age > 0 else 0
    capital_ratio = (capital_gain + 1) / (capital_loss + 1) if capital_loss >= 0 else capital_gain + 1
    work_experience = age - education_num - 5
    high_education = 1 if education in ['Bachelors', 'Masters', 'Doctorate'] else 0
    managerial_role = 1 if occupation in ['Exec-managerial'] else 0
    married = 1 if 'Married' in marital_status else 0
    
    # Display calculated features
    st.write(f"• **Capital Net:** ${capital_net}")
    st.write(f"• **Work Experience:** {work_experience} years")
    st.write(f"• **Managerial Role:** {'Yes' if managerial_role else 'No'}")
    st.write(f"• **Higher Education:** {'Yes' if high_education else 'No'}")

# Create input data function
def create_input_df():
    # Create age group
    age_bins = [0, 25, 35, 45, 55, 65, 100]
    age_labels = ['<25', '25-35', '35-45', '45-55', '55-65', '65+']
    age_group = pd.cut([age], bins=age_bins, labels=age_labels)[0]
    
    # Create hours group
    hours_bins = [0, 30, 40, 50, 100]
    hours_labels = ['part-time', 'full-time', 'overtime', 'excessive']
    hours_group = pd.cut([hours_per_week], bins=hours_bins, labels=hours_labels)[0]
    
    # Create education-occupation
    education_occupation = f"{education}_{occupation}"
    
    return pd.DataFrame({
        'age': [age],
        'workclass': [workclass],
        'fnlwgt': [0],  # Not used in model but required
        'education': [education],
        'educational-num': [education_num],
        'marital-status': [marital_status],
        'occupation': [occupation],
        'relationship': [relationship],
        'race': [race],
        'gender': [gender],
        'capital-gain': [capital_gain],
        'capital-loss': [capital_loss],
        'hours-per-week': [hours_per_week],
        'native-country': [native_country],
        'capital-net': [capital_net],
        'age-group': [age_group],
        'hours-group': [hours_group],
        'education-occupation': [education_occupation],
        'hours-age-ratio': [hours_age_ratio],
        'capital-ratio': [capital_ratio],
        'work-experience': [work_experience],
        'high-education': [high_education],
        'managerial-role': [managerial_role],
        'married': [married]
    })

# Prediction function
def predict_income(input_df):
    try:
        # Preprocess data using pipeline from models
        processed_data = xgb_model.named_steps['preprocessor'].transform(input_df)
        
        # Get predictions from all models
        xgb_pred = xgb_model.named_steps['classifier'].predict_proba(processed_data)[0]
        lgbm_pred = lgbm_model.named_steps['classifier'].predict_proba(processed_data)[0]
        ensemble_pred = ensemble_model.predict_proba(processed_data)[0]
        
        return {
            'xgb': xgb_pred,
            'lgbm': lgbm_pred,
            'ensemble': ensemble_pred
        }
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None

# Predict button
if st.button("Predict Income Level", type="primary"):
    input_df = create_input_df()
    
    with st.spinner("Analyzing data and making prediction..."):
        predictions = predict_income(input_df)
    
    if predictions:
        ensemble_prob = predictions['ensemble'][1] * 100
        income_class = "> $50K/year" if predictions['ensemble'][1] > 0.5 else "≤ $50K/year"
        
        # Display results
        st.success("### Prediction Results")
        st.metric("Predicted Income", income_class, delta=f"{ensemble_prob:.1f}% confidence")
        
        # Model comparison
        st.subheader("Model Confidence Levels")
        col1, col2, col3 = st.columns(3)
        col1.metric("XGBoost", f"{predictions['xgb'][1]*100:.1f}%")
        col2.metric("LightGBM", f"{predictions['lgbm'][1]*100:.1f}%")
        col3.metric("Ensemble", f"{ensemble_prob:.1f}%", delta="Best")
        
        # Key factors
        st.subheader("Key Influencing Factors")
        if income_class == "> $50K/year":
            st.info("""
            Factors contributing to high-income prediction:
            - **Education level**: Higher education increases earning potential
            - **Occupation type**: Managerial/professional roles pay more
            - **Capital investments**: Gains from investments indicate wealth
            - **Work experience**: More years in workforce
            """)
        else:
            st.info("""
            Factors contributing to lower-income prediction:
            - **Limited education**: Lower education levels limit opportunities
            - **Occupation type**: Service/labor jobs typically pay less
            - **Work hours**: Part-time or reduced hours
            - **Younger age**: Less work experience
            """)

# Add raw data display
with st.expander("View Raw Input Data"):
    input_df = create_input_df()
    st.dataframe(input_df)
    st.download_button(
        label="Download Input Data",
        data=input_df.to_csv(index=False).encode('utf-8'),
        file_name='income_prediction_input.csv',
        mime='text/csv'
    )

# Footer
st.markdown("---")
st.caption("Advanced Income Prediction Model | Stacking Ensemble with Feature Engineering")