# %%
# Rebuild an hourly current record from stored tidal coefficients, for the cells in a box and for any period.
# Run it cell by cell, or from the SCORES folder:  python data/tidal/reconstruct_from_coefficients.py
#
# The output has the CMEMS layout (time, latitude, longitude with ubar and vbar), so it can go straight into
# tidaldataproc_modified.py, which writes the site CSV files. Only the tide is rebuilt: weather and surge are not.
# The period should start at 00:00 on the 1st of a month, because tidaldataproc_modified.py needs that.
# If the coefficient file holds the seabed depth, a small bathymetry file for the same cells is written too (the file
# tidaldataproc_modified.py reads to make site_depths.csv), so nothing else needs to be copied with the coefficient file.

import numpy as np
import xarray as xr
from utide import solve, reconstruct

# %%
# Settings
coefficient_path = "w:/scores-data/tidal stream ben/tidal data ben/Depth Average/tidal_coefficients_gb.nc"
output_path = "w:/scores-data/tidal stream ben/NetCDF/Pentland_coeff_reconstructed/reconstructed_from_coefficients.nc"
bathymetry_output_path = "w:/scores-data/tidal stream ben/NetCDF/Pentland_coeff_reconstructed/reconstructed_from_coefficients_bathymetry.nc"
start_time = "2017-01-01T00"
end_time = "2017-12-31T23"
# the box of cells to rebuild (degrees), and the slowest cells to keep. The whole file is used if the box covers it.
# These values give the 98-cell Pentland Firth test box used in the value study (cells with a mean speed of 1 m/s or more).
minimum_latitude = 58.66
maximum_latitude = 58.76
minimum_longitude = -3.37
maximum_longitude = -2.87
minimum_mean_speed = 1.0  # m/s, over the fit record. The coefficient file holds every cell above 0.5 m/s.
# %%
# Read the coefficients and choose the cells in the box
coefficients = xr.open_dataset(coefficient_path)
cell_latitude = coefficients["cell_latitude"].values
cell_longitude = coefficients["cell_longitude"].values
in_box = (cell_latitude >= minimum_latitude) & (cell_latitude <= maximum_latitude) & (cell_longitude >= minimum_longitude) & (cell_longitude <= maximum_longitude) & (coefficients["mean_speed"].values >= minimum_mean_speed)
chosen = np.where(in_box)[0]
print("cells in the file", len(cell_latitude), "cells in the box", len(chosen))

times = np.arange(np.datetime64(start_time), np.datetime64(end_time) + np.timedelta64(1, "h"), np.timedelta64(1, "h"))

# %%
# UTide needs more than the coefficient numbers to rebuild a series (the constituent frequencies and the settings used).
# These are the same for every cell, so make them once by fitting dummy noise over the same period as the original fit.
fit_times = np.arange(np.datetime64(coefficients.attrs["fit_start"]), np.datetime64(coefficients.attrs["fit_end"]) + np.timedelta64(1, "h"), np.timedelta64(1, "h"))
noise = np.random.default_rng(1).normal(size=len(fit_times))
template = solve(fit_times, noise, noise[::-1], lat=float(cell_latitude[0]), trend=False, method="ols", conf_int="none", verbose=False)

# the stored arrays are in order of constituent number, so put them back in this template's order
lind = np.asarray(template["aux"]["lind"])
order = np.argsort(lind)
if not np.array_equal(lind[order], coefficients["constituent_number"].values):
    raise ValueError("The constituent list in the coefficient file does not match a fit over its own period.")

# %%
# Rebuild each cell
grid_latitude = coefficients["grid_latitude"].values
grid_longitude = coefficients["grid_longitude"].values
rows = coefficients["latitude_index"].values[chosen]
columns = coefficients["longitude_index"].values[chosen]
latitudes = grid_latitude[rows.min():rows.max() + 1]
longitudes = grid_longitude[columns.min():columns.max() + 1]

depth = np.full((len(latitudes), len(longitudes)), np.nan, dtype="float32")
ubar = np.full((len(times), len(latitudes), len(longitudes)), np.nan, dtype="float32")
vbar = np.full_like(ubar, np.nan)

for number, cell in enumerate(chosen):
    for name in ["Lsmaj", "Lsmin", "theta", "g"]:
        values = np.empty(len(lind))
        values[order] = coefficients[name].values[cell]
        template[name] = values
    template["umean"] = float(coefficients["umean"].values[cell])
    template["vmean"] = float(coefficients["vmean"].values[cell])
    template["aux"]["lat"] = float(cell_latitude[cell])

    rebuilt = reconstruct(times, template, min_SNR=0, min_PE=0, verbose=False)
    i = coefficients["latitude_index"].values[cell] - rows.min()
    j = coefficients["longitude_index"].values[cell] - columns.min()
    ubar[:, i, j] = rebuilt["u"]
    vbar[:, i, j] = rebuilt["v"]
    depth[i, j] = coefficients["depth"].values[cell]
    if number % 20 == 0:
        print("rebuilt", number + 1, "of", len(chosen))

# %%
# Save in the CMEMS layout. Missing values are written as -999 so that netCDF4 reads them as masked.
encoding = {"_FillValue": -999.0, "dtype": "float32"}
output = xr.Dataset(
    {
        "ubar": (("time", "latitude", "longitude"), ubar, {"units": "m s-1"}),
        "vbar": (("time", "latitude", "longitude"), vbar, {"units": "m s-1"}),
    },
    coords={"time": times, "latitude": latitudes, "longitude": longitudes},
    attrs={
        "title": "UTide reconstruction of the CMEMS 1.5 km depth-average current",
        "source": coefficient_path,
        "reconstructed_period": start_time + " to " + end_time,
        "note": "tide only, not calibrated",
    },
)
output.to_netcdf(output_path, encoding={"ubar": encoding, "vbar": encoding})
print("saved", output_path)

depth_output = xr.Dataset(
    {"deptho": (("latitude", "longitude"), depth, {"units": "m", "long_name": "seabed depth (CMEMS deptho)"})},
    coords={"latitude": latitudes, "longitude": longitudes},
)
depth_output.to_netcdf(bathymetry_output_path)
print("saved", bathymetry_output_path)
