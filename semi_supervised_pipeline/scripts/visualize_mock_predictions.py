import pandas as pd
import folium
from folium.plugins import MarkerCluster

# Load mock data with predictions
mock_df = pd.read_csv('results/mock_with_predictions.csv')

# Center map on mean location
center_lat = mock_df['Lat'].mean()
center_lon = mock_df['Lon'].mean()

# Create Folium map
m = folium.Map(location=[center_lat, center_lon], zoom_start=7)
marker_cluster = MarkerCluster().add_to(m)

for _, row in mock_df.iterrows():
    folium.Marker(
        location=[row['Lat'], row['Lon']],
        popup=f"Predicted Radar ID: {row['predicted_radar_id']}\nLat: {row['Lat']:.4f}\nLon: {row['Lon']:.4f}",
        icon=folium.Icon(color='green', icon='info-sign')
    ).add_to(marker_cluster)

# Save HTML map
m.save('results/mock_predictions_map.html')
print('Interactive map saved to results/mock_predictions_map.html')
