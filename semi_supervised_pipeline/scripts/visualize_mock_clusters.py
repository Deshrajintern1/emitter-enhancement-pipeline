import pandas as pd
import folium
from folium.plugins import MarkerCluster

# Load clustered mock data and cluster assignments
df = pd.read_csv('semi_supervised_pipeline/results/mock_clustered.csv')
cluster_assignments = pd.read_csv('semi_supervised_pipeline/results/mock_cluster_matching.csv')

# Merge assignments into mock data
df = df.merge(cluster_assignments, on='cluster', how='left')

# Center map on mean location
center_lat = df['Lat'].mean()
center_lon = df['Lon'].mean()

# Create Folium map
m = folium.Map(location=[center_lat, center_lon], zoom_start=7)
marker_cluster = MarkerCluster().add_to(m)

for _, row in df.iterrows():
    folium.Marker(
        location=[row['Lat'], row['Lon']],
        popup=f"Cluster: {row['cluster']}<br>Assigned: {row['assigned_radar_id']}<br>Lat: {row['Lat']:.4f}<br>Lon: {row['Lon']:.4f}",
        icon=folium.Icon(color='purple', icon='info-sign')
    ).add_to(marker_cluster)

# Save HTML map
m.save('semi_supervised_pipeline/results/mock_cluster_map.html')
print('Cluster map saved to semi_supervised_pipeline/results/mock_cluster_map.html')
