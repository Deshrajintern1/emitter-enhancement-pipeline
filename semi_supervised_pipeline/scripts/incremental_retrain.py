import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# Load labeled data
train_df = pd.read_csv('semi_supervised_pipeline/data/obs1_with_radar_id.csv')
train_feature_cols = ['PRI', 'pulse_width', 'aoa', 'df_quality']
train_label_col = 'radar_id'

# Load pseudo-labeled mock clusters
mock_df = pd.read_csv('semi_supervised_pipeline/results/mock_clustered.csv')
cluster_assignments = pd.read_csv('semi_supervised_pipeline/results/mock_cluster_matching.csv')
mock_df = mock_df.merge(cluster_assignments, on='cluster', how='left')

# Only use clusters with assigned_radar_id not starting with 'new_' (optional: or use all for adaptation)
# Here, we use all clusters as new emitters
mock_df['radar_id'] = mock_df['assigned_radar_id']
mock_feature_cols = ['PRI(usec)', 'PW(usec)', 'Angle', 'DF_Q']

# Prepare combined dataset
X_train = train_df[train_feature_cols].values
X_mock = mock_df[mock_feature_cols].values
X = np.vstack([X_train, X_mock])
y = np.concatenate([train_df[train_label_col].astype(str).values, mock_df['radar_id'].astype(str).values])

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Retrain classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_scaled, y)

# Save updated model and scaler
joblib.dump(clf, 'semi_supervised_pipeline/results/rf_classifier_incremental.joblib')
joblib.dump(scaler, 'semi_supervised_pipeline/results/feature_scaler_incremental.joblib')
print('Incrementally retrained model and scaler saved to semi_supervised_pipeline/results/.')
