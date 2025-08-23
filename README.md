# 💰 Advanced Income Prediction App

This application predicts whether a person's income exceeds $50K/year based on demographic and employment information using a state-of-the-art machine learning model. The model achieves **83.04% accuracy** with **86.26% recall** for high-income prediction through advanced ensemble techniques and feature engineering.

## Features
- **Stacking Ensemble Model**: Combines XGBoost and LightGBM predictions
- **Advanced Feature Engineering**: 8 engineered features capturing complex relationships
- **Interactive Interface**: User-friendly input form with real-time calculations
- **Explainable AI**: Shows key factors influencing predictions
- **Performance Metrics**: 83% accuracy with 86% recall for high-income class

##  Why This Model Achieves Superior Accuracy

Our model outperforms conventional approaches through:

1. **Ensemble Stacking Architecture**:
   - Base models: Optimized XGBoost and LightGBM
   - Meta-model: Logistic regression with balanced class weighting
   - Captures complementary patterns from different algorithms

2. **Advanced Feature Engineering**:
   ```python
   # Key engineered features
   df['capital-net'] = df['capital-gain'] - df['capital-loss']
   df['education-occupation'] = df['education'] + "_" + df['occupation']
   df['hours-age-ratio'] = df['hours-per-week'] / df['age']
   df['managerial-role'] = df['occupation'].str.contains('Exec|Managerial').astype(int)
   df['work-experience'] = df['age'] - df['educational-num'] - 5