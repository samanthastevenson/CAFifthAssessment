import elevation
import rasterio
import numpy as np
import geopandas as gpd
import xarray as xr

# Define bounding box for California: [west, south, east, north]
bounds = [-125, 32, -113.5, 42.5]  # generous padding around CA

# Download and clip elevation (SRTM ~90m)
elevation.clip(bounds=bounds, output='california_dem.tif', product='SRTM1')  # or 'SRTM3'

# Read the DEM with rasterio
with rasterio.open("california_dem.tif") as src:
    elev = src.read(1)  # 2D array (y, x)
    transform = src.transform
    lon, lat = np.meshgrid(
        np.arange(src.width) * transform.a + transform.c,
        np.arange(src.height) * transform.e + transform.f
    )
    lat = lat[::-1]  # flip y-axis for latitude

# Convert to xarray
da = xr.DataArray(
    elev,
    coords={'lat': lat[:, 0], 'lon': lon[0, :]},
    dims=['lat', 'lon'],
    name='elevation'
)