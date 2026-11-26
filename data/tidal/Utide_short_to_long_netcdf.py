"""Extend a short CMEMS 1.5 km depth-average current record to a longer period.

"""

import numpy as np
import xarray as xr
from utide import solve, reconstruct


# Settings. The period must start at 00:00 on the 1st of a month as SCORES needs.
input_path = "w:/scores-data/tidal stream ben/NetCDF/Pentland/cmems_pentland_firth_1.5km_depth_average_2024_2026.nc"
output_path = "w:/scores-data/tidal stream ben/NetCDF/Pentland_reconstructed/cmems_pentland_firth_1.5km_depth_average_2016_2018.nc"
start_time = "2016-01-01T00"
end_time = "2018-12-31T23"
# Skip cells whose mean speed in the short record is below this (m/s), to save
# time and disk space. Set to 0 to reconstruct every cell with data.
min_mean_speed = 1.0


data = xr.open_dataset(input_path)

# Every hour from start_time to end_time inclusive.
times = np.arange(
    np.datetime64(start_time),
    np.datetime64(end_time) + np.timedelta64(1, "h"),
    np.timedelta64(1, "h"),
)

# create placeholder arrays.
ubar = np.full((len(times), data.sizes["latitude"], data.sizes["longitude"]), np.nan, dtype="float32")
vbar = np.full((len(times), data.sizes["latitude"], data.sizes["longitude"]), np.nan, dtype="float32")

for i in range(data.sizes["latitude"]):
    for j in range(data.sizes["longitude"]):
        latitude = float(data.latitude.values[i])
        observed_u = data["ubar"].values[:, i, j]
        observed_v = data["vbar"].values[:, i, j]

        # Fit only to the hours that have data (land cells have none).
        valid = np.isfinite(observed_u) & np.isfinite(observed_v)
        if valid.sum() == 0:
            continue
        if np.mean(np.hypot(observed_u[valid], observed_v[valid])) < min_mean_speed:
            continue

        coefficients = solve(
            data.time.values[valid],
            observed_u[valid],
            observed_v[valid],
            lat=latitude,
            trend=False,
            method="ols",
            conf_int="none",
            verbose=False,
        )
        # min_SNR=0 and min_PE=0 keep every fitted constituent.
        reconstruction = reconstruct(
            times, coefficients, min_SNR=0, min_PE=0, verbose=False
        )
        ubar[:, i, j] = reconstruction["u"]
        vbar[:, i, j] = reconstruction["v"]
        print("fitted cell", i, j, "latitude", latitude, "constituents", len(coefficients["name"]))

#%%
# Missing values are written as -999 so that netCDF4 reads them as masked.
encoding = {"_FillValue": -999.0, "dtype": "float32"}
output = xr.Dataset(
    {
        "ubar": (("time", "latitude", "longitude"), ubar, {"units": "m s-1"}),
        "vbar": (("time", "latitude", "longitude"), vbar, {"units": "m s-1"}),
    },
    coords={"time": times, "latitude": data.latitude, "longitude": data.longitude},
    attrs={
        "title": "UTide reconstruction of CMEMS 1.5 km depth-average current",
        "source": input_path,
        "reconstructed_period": start_time + " to " + end_time,
        "note": "tidal part only, not calibrated",
    },
)
#%%
output.to_netcdf(output_path, encoding={"ubar": encoding, "vbar": encoding})
print("written", output_path)
