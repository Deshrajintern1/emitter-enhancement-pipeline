import pandas as pd
import joblib

# Load mock data
mock_df = pd.read_csv('semi_supervised_pipeline/data/MockUp-Dist-1.csv')
feature_cols = ['PRI(usec)', 'PW(usec)', 'Angle', 'DF_Q']

# Load updated scaler and model
scaler = joblib.load('semi_supervised_pipeline/results/feature_scaler_incremental.joblib')
clf = joblib.load('semi_supervised_pipeline/results/rf_classifier_incremental.joblib')

# Preprocess features
X_mock = mock_df[feature_cols].values
X_mock_scaled = scaler.transform(X_mock)

# Predict radar_id for mock data
mock_df['predicted_radar_id'] = clf.predict(X_mock_scaled)

# Save predictions
mock_df.to_csv('semi_supervised_pipeline/results/mock_with_incremental_predictions.csv', index=False)
print('Predictions saved to semi_supervised_pipeline/results/mock_with_incremental_predictions.csv')

# Show prediction distribution
print('Prediction counts:')
print(mock_df['predicted_radar_id'].value_counts())
