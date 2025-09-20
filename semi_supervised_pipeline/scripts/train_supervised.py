import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import joblib

# Load labeled data

# Load updated labeled data
train_df = pd.read_csv('semi_supervised_pipeline/data/obs1_with_radar_id.csv')

# Select features and label column
feature_cols = ['PRI', 'frequency', 'pulse_width', 'aoa', 'df_quality']
label_col = 'radar_id'

X = train_df[feature_cols].values
y = train_df[label_col].values

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split for validation
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# Train classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_val)
print(classification_report(y_val, y_pred))

# Save model and scaler
joblib.dump(clf, 'results/rf_classifier.joblib')
joblib.dump(scaler, 'results/feature_scaler.joblib')
print('Model and scaler saved to results/.')
