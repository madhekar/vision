import pandas as pd

# Sample DataFrame
df = pd.DataFrame({
    'lat': [32.7157, 95.0, 'invalid', None, 0.0],
    'lon': [-117.1611, -120.0, -118.0, -115.0, 0.0]
})

# Convert to numeric (non-numeric values become NaN)
lat = pd.to_numeric(df['lat'], errors='coerce')
lon = pd.to_numeric(df['lon'], errors='coerce')

# Create a boolean mask for valid coordinates
not_null_island = ~((lat == 0) & (lon == 0))
df['is_valid'] = lat.between(-90, 90) & lon.between(-180, 180) & not_null_island

# Keep only valid rows
valid_df = df[df['is_valid']].copy()

# Inspect invalid rows to see what went wrong
invalid_df = df[~df['is_valid']]

print(invalid_df)