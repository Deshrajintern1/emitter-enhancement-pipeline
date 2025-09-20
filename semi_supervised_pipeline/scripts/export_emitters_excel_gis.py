import pandas as pd
import numpy as np
import simplekml
import geopandas as gpd
from shapely.geometry import box

# Load triangulated emitter locations
emitters = pd.read_csv('semi_supervised_pipeline/results/mock_with_incremental_predictions.csv')


# Helper to format as min–max or comma-separated if discrete
def format_range_or_list(series, decimals=0):
    unique = np.unique(series)
    if len(unique) == 1:
        return f"{unique[0]:.{decimals}f}" if decimals else str(int(unique[0]))
    elif len(unique) <= 4:
        return ', '.join(f"{v:.{decimals}f}" if decimals else str(int(v)) for v in unique)
    else:
        return f"{unique.min():.{decimals}f}–{unique.max():.{decimals}f}" if decimals else f"{int(unique.min())}–{int(unique.max())}"

def calc_probable_area(latitudes, longitudes):
    # Calculate bounding box in km
    lat_km = 111  # 1 deg latitude ~111 km
    lon_km = 111 * np.cos(np.deg2rad(np.mean(latitudes)))
    dlat = (max(latitudes) - min(latitudes)) * lat_km
    dlon = (max(longitudes) - min(longitudes)) * lon_km
    # Minimum size 1x1 km for single point
    dlat = max(dlat, 1)
    dlon = max(dlon, 1)
    return f"{dlon:.1f} km × {dlat:.1f} km"

summary_rows = []
for rid, group in emitters.groupby('predicted_radar_id'):
    freq = format_range_or_list(group['Freq(MHz)'])
    pri = format_range_or_list(group['PRI(usec)'])
    pw = format_range_or_list(group['PW(usec)'], decimals=1)
    lat = group['Lat'].mean()
    lon = group['Lon'].mean()
    area = calc_probable_area(group['Lat'], group['Lon'])
    summary_rows.append({
        'Target': rid,
        'Frequency': freq,
        'PRI': pri,
        'PW': pw,
        'Latitude': lat,
        'Longitude': lon,
        'Size of Probable Area': area
    })
summary = pd.DataFrame(summary_rows)

# Save to Excel
excel_path = 'semi_supervised_pipeline/Estimated_Emitters.xlsx'
summary.to_excel(excel_path, index=False)
print(f'Excel file saved to {excel_path}')

# Create polygons (15km x 15km squares) for each emitter
polygons = []
for _, row in summary.iterrows():
    lat, lon = row['Latitude'], row['Longitude']
    # Approximate 15km in degrees (1 deg lat ~ 111km, 1 deg lon ~ 111km*cos(lat))
    dlat = 15 / 111 / 2
    dlon = 15 / (111 * np.cos(np.deg2rad(lat))) / 2
    poly = box(lon - dlon, lat - dlat, lon + dlon, lat + dlat)
    polygons.append(poly)

# Save as GeoJSON
gdf = gpd.GeoDataFrame(summary, geometry=polygons, crs='EPSG:4326')
gdf.to_file('semi_supervised_pipeline/GIS_Layer/emitters.geojson', driver='GeoJSON')
print('GeoJSON file saved to semi_supervised_pipeline/GIS_Layer/emitters.geojson')

# Save as KML
kml = simplekml.Kml()
for _, row in summary.iterrows():
    lat, lon = row['Latitude'], row['Longitude']
    pol = kml.newpolygon(name=row['Target'], outerboundaryis=[
        (lon - dlon, lat - dlat),
        (lon + dlon, lat - dlat),
        (lon + dlon, lat + dlat),
        (lon - dlon, lat + dlat),
        (lon - dlon, lat - dlat)
    ])
    pol.description = f"Freq: {row['Frequency']}, PRI: {row['PRI']}, PW: {row['PW']}"
kml.save('semi_supervised_pipeline/GIS_Layer/emitters.kml')
print('KML file saved to semi_supervised_pipeline/GIS_Layer/emitters.kml')
