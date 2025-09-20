import pandas as pd
import numpy as np
import folium
from folium.plugins import MarkerCluster

def triangulate_lobs(receiver_positions, aoas_deg, weights=None):
    # Weighted least squares intersection of LOBs
    A = []
    b = []
    W = []
    for (rx, ry), aoa, w in zip(receiver_positions, aoas_deg, weights):
        theta = np.deg2rad(aoa)
        a = np.array([-np.sin(theta), np.cos(theta)])
        A.append(a)
        b.append(a @ np.array([rx, ry]))
        W.append(w)
    A = np.vstack(A)
    b = np.array(b)
    W = np.diag(W)
    x = np.linalg.inv(A.T @ W @ A) @ (A.T @ W @ b)
    return x

# Load predictions
df = pd.read_csv('semi_supervised_pipeline/results/mock_with_incremental_predictions.csv')

# For each predicted emitter, triangulate location
emitter_locs = []
for emitter_id, group in df.groupby('predicted_radar_id'):
    if len(group) < 5:
        continue  # skip small clusters
    receiver_positions = list(zip(group['Lat'], group['Lon']))
    aoas = group['Angle'].values
    dfqs = group['DF_Q'].values
    weights = 1 / (dfqs + 1e-6)
    try:
        loc = triangulate_lobs(receiver_positions, aoas, weights)
        emitter_locs.append({'emitter_id': emitter_id, 'lat': loc[0], 'lon': loc[1], 'n_pulses': len(group)})
    except Exception as e:
        print(f"Emitter {emitter_id}: Triangulation failed: {e}")

# Create map of triangulated emitter locations
center_lat = np.mean([e['lat'] for e in emitter_locs])
center_lon = np.mean([e['lon'] for e in emitter_locs])
m = folium.Map(location=[center_lat, center_lon], zoom_start=7)
for e in emitter_locs:
    folium.Marker(
        location=[e['lat'], e['lon']],
        popup=f"Emitter ID: {e['emitter_id']}<br>Lat: {e['lat']:.4f}<br>Lon: {e['lon']:.4f}<br>Pulses: {e['n_pulses']}",
        icon=folium.Icon(color='green', icon='star')
    ).add_to(m)

m.save('semi_supervised_pipeline/results/mock_triangulated_emitters_map.html')
print('Triangulated emitter map saved to semi_supervised_pipeline/results/mock_triangulated_emitters_map.html')
