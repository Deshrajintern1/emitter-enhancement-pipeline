import pandas as pd
import numpy as np
import hdbscan
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# Load mock data
mock_df = pd.read_csv('semi_supervised_pipeline/data/MockUp-Dist-1.csv')


# Select geometry-based features for clustering (ignore frequency)
feature_cols = ['PRI(usec)', 'PW(usec)', 'Angle', 'DF_Q']
X = mock_df[feature_cols].values

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Run HDBSCAN clustering (tune min_cluster_size as needed)
clusterer = hdbscan.HDBSCAN(min_cluster_size=20, min_samples=5, metric='euclidean')
labels = clusterer.fit_predict(X_scaled)
mock_df['cluster'] = labels

# Show cluster counts
print('Cluster label counts:')
print(mock_df['cluster'].value_counts())

# Plot clusters (Angle vs PRI)
plt.figure(figsize=(8,6))
plt.scatter(mock_df['PRI(usec)'], mock_df['Angle'], c=labels, cmap='tab10', s=10)
plt.xlabel('PRI(usec)')
plt.ylabel('Angle')
plt.title('HDBSCAN Clusters (Angle vs PRI)')
plt.colorbar(label='Cluster')
plt.tight_layout()

plt.savefig('semi_supervised_pipeline/results/mock_hdbscan_clusters.png')
# plt.show() removed to avoid blocking

# Save clustered data
mock_df.to_csv('semi_supervised_pipeline/results/mock_clustered.csv', index=False)
print('Clustered data saved to semi_supervised_pipeline/results/mock_clustered.csv')
