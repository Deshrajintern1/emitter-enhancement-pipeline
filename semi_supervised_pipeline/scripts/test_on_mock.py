import pandas as pd
import joblib
import numpy as np

# Load mock data (update filename as needed)
mock_df = pd.read_csv('semi_supervised_pipeline/data/MockUp-Dist-1.csv')

# Use same features as training
feature_cols = ['Freq(MHz)', 'PRI(usec)', 'PW(usec)', 'Angle', 'DF_Q']

# Load scaler and model
scaler = joblib.load('results/feature_scaler.joblib')
clf = joblib.load('results/rf_classifier.joblib')

# Preprocess features
X_mock = mock_df[feature_cols].values
X_mock_scaled = scaler.transform(X_mock)

# Predict radar_id for mock data
mock_df['predicted_radar_id'] = clf.predict(X_mock_scaled)

# Save predictions
mock_df.to_csv('results/mock_with_predictions.csv', index=False)
print('Predictions saved to results/mock_with_predictions.csv')

# Show prediction distribution
print('Prediction counts:')
print(mock_df['predicted_radar_id'].value_counts())
