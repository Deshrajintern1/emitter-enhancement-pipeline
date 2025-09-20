import pandas as pd
import numpy as np
from scipy.spatial.distance import mahalanobis
import pickle

# Load training data with radar_id
train_df = pd.read_csv('semi_supervised_pipeline/data/obs1_with_radar_id.csv')

# Use only geometry-based features for prototype computation
train_feature_cols = ['PRI', 'pulse_width', 'aoa', 'df_quality']

# Compute prototypes for each radar_id
prototypes = {}
for rid, group in train_df.groupby('radar_id'):
    feats = group[train_feature_cols].values
    mu = np.mean(feats, axis=0)
    cov = np.cov(feats.T)
    prototypes[rid] = {'mean': mu, 'cov': cov}

# Save prototypes for later use
with open('semi_supervised_pipeline/results/train_prototypes.pkl', 'wb') as f:
    pickle.dump(prototypes, f)
print('Training prototypes saved to semi_supervised_pipeline/results/train_prototypes.pkl')

# Load clustered mock data
mock_df = pd.read_csv('semi_supervised_pipeline/results/mock_clustered.csv')

# Use only geometry-based features for mock data
mock_feature_cols = ['PRI(usec)', 'PW(usec)', 'Angle', 'DF_Q']

# Compute prototype for each mock cluster and match to training prototypes
results = []
for cluster_id, group in mock_df[mock_df['cluster'] != -1].groupby('cluster'):
    feats = group[mock_feature_cols].values
    mu_C = np.mean(feats, axis=0)
    best_id = None
    best_dist = np.inf
    for rid, proto in prototypes.items():
        # Align features: PRI, PW, Angle, DFQ (no frequency)
        try:
            dist = mahalanobis(mu_C, proto['mean'], np.linalg.inv(proto['cov']))
        except np.linalg.LinAlgError:
            continue
        if dist < best_dist:
            best_dist = dist
            best_id = rid
    # Threshold for matching (tune as needed)
    T_match = 50.0  # Less strict threshold to allow more matches
    if best_dist < T_match:
        assigned = best_id
    else:
        assigned = f'new_{cluster_id}'
    results.append({'cluster': cluster_id, 'assigned_radar_id': assigned, 'distance': best_dist})
    print(f"Cluster {cluster_id}: matched to {assigned} (distance={best_dist:.2f})")

# Save matching results
pd.DataFrame(results).to_csv('semi_supervised_pipeline/results/mock_cluster_matching.csv', index=False)
print('Cluster matching results saved to semi_supervised_pipeline/results/mock_cluster_matching.csv')
