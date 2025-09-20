import pandas as pd
import folium
from folium.plugins import MarkerCluster

# Load predictions
df = pd.read_csv('semi_supervised_pipeline/results/mock_with_incremental_predictions.csv')

# Center map on mean location
center_lat = df['Lat'].mean()
center_lon = df['Lon'].mean()

# Create Folium map
m = folium.Map(location=[center_lat, center_lon], zoom_start=7)
marker_cluster = MarkerCluster().add_to(m)

for _, row in df.iterrows():
    folium.Marker(
        location=[row['Lat'], row['Lon']],
        popup=f"Predicted Radar ID: {row['predicted_radar_id']}<br>Lat: {row['Lat']:.4f}<br>Lon: {row['Lon']:.4f}",
        icon=folium.Icon(color='blue', icon='info-sign')
    ).add_to(marker_cluster)

# Save HTML map
m.save('semi_supervised_pipeline/results/mock_incremental_predictions_map.html')
print('Interactive map saved to semi_supervised_pipeline/results/mock_incremental_predictions_map.html')
