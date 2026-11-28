import pandas as pd
from pathlib import Path

def validate_lat_lon(df):
    # Convert to numeric (non-numeric values become NaN)
    lat = pd.to_numeric(df['latitude'], errors='coerce')
    lon = pd.to_numeric(df['longitude'], errors='coerce')

    # Create a boolean mask for valid coordinates
    not_null_island = ~((lat == 0) & (lon == 0))
    valid_lat_lon = lat.between(-90, 90, inclusive='both') & lon.between(-180, 180, inclusive='both') & not_null_island

    valid_name = df['name'].notna()

    valid_state = df['state'].notna()

    valid_country = df['country'].notna()

    #df['is_valid'] = (valid_lat_lon & valid_name & valid_state & valid_country).all()
    valid_mask = (valid_lat_lon & valid_name & valid_state & valid_country)

    invalid_df = df[~valid_mask]

    if invalid_df.empty:
        print("  No invalid rows found")
    else:    
        print("  *** Invalid Rows found ***")
        print(invalid_df)


def sort_locations(loc_folder):

  folder = Path(loc_folder)

  # Get all CSV files in the folder (non-recursive)
  csv_files = list(folder.glob("*.csv"))

  print("*** Validation & Sort Location Data Files Tool ***")

  for i, lfile in enumerate(csv_files):

        df = pd.read_csv(lfile, names=['name', 'state', 'country', 'latitude', 'longitude'])

        print(f"\n{i + 1}. {lfile.name}:")

        validate_lat_lon(df)

        df_sorted = df.sort_values(by=['country', 'state', 'name'], ascending=[False, True,False])

        df_sorted.to_csv(lfile.name, header=False, index=False)

  print("**************************************************")
if __name__=="__main__":
    sort_locations("/users/bhal/work/vision/research/code/test/zm/schema/base_data/locations")
    sort_locations("/users/bhal/work/vision/research/code/test/zm/schema/base_data/user-specific")
