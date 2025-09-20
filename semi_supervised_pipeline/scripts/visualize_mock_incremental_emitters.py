import pandas as pd
import folium
from folium.plugins import MarkerCluster

# Load predictions
df = pd.read_csv('semi_supervised_pipeline/results/mock_with_incremental_predictions.csv')

# Group by predicted emitter and compute mean location for each
emitter_centers = df.groupby('predicted_radar_id').agg({'Lat': 'mean', 'Lon': 'mean', 'Sno': 'count'}).reset_index()

# Center map on mean location
center_lat = emitter_centers['Lat'].mean()
center_lon = emitter_centers['Lon'].mean()

# Create Folium map
m = folium.Map(location=[center_lat, center_lon], zoom_start=7)

for _, row in emitter_centers.iterrows():
    folium.Marker(
        location=[row['Lat'], row['Lon']],
        popup=f"Emitter ID: {row['predicted_radar_id']}<br>Lat: {row['Lat']:.4f}<br>Lon: {row['Lon']:.4f}<br>Pulses: {row['Sno']}",
        icon=folium.Icon(color='red', icon='info-sign')
    ).add_to(m)

# Save HTML map
m.save('semi_supervised_pipeline/results/mock_incremental_emitters_map.html')
print('Emitter center map saved to semi_supervised_pipeline/results/mock_incremental_emitters_map.html')
