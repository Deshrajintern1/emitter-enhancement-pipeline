import pandas as pd
import matplotlib.pyplot as plt

# Load clustered mock data
df = pd.read_csv('semi_supervised_pipeline/results/mock_clustered.csv')

# Count cluster sizes
cluster_sizes = df['cluster'].value_counts().sort_index()

# Plot cluster size distribution
plt.figure(figsize=(10,6))
plt.bar(cluster_sizes.index.astype(str), cluster_sizes.values)
plt.xlabel('Cluster Label')
plt.ylabel('Number of Pulses')
plt.title('Cluster Size Distribution (Mock Data)')
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig('semi_supervised_pipeline/results/mock_cluster_size_distribution.png')
print('Cluster size distribution plot saved to semi_supervised_pipeline/results/mock_cluster_size_distribution.png')

# Print summary statistics
print('Cluster size summary:')
print(cluster_sizes.describe())
print('\nCluster sizes:')
print(cluster_sizes)
