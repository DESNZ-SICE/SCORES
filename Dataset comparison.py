#%%
import numpy as np
import netCDF4 as nc
import glob
import os
import sys
import datetime
import matplotlib.pyplot as plt

data_folder = "W:/scores-data/tidal data ben"
outputfolder="w:/scores-data/tidal stream ben/" #set output folder

scores_folder = "w:/path/to/SCORES/"  # folder containing generation.py, fns.py, params/SCORES Cost assumptions.xlsx
sys.path.insert(0, scores_folder)

plot_start = datetime.datetime(2025, 1, 1)
plot_end = datetime.datetime(2025, 1, 2)

##1.5km data

dataset = nc.Dataset(f"{data_folder}/Pentland/pentland_firth_1p5km_1hr_2025.nc")

#%%
print(dataset)
#Read Timestamps - read all time values and then convert each time value into datetime UTC
timedata = dataset["time"][:]
datetimes = [datetime.datetime.utcfromtimestamp(i) for i in timedata]
print(datetimes[-1])

#%%
latitudes = dataset["latitude"][:]  # get the latitudes and longitudes from the file
longitudes = dataset["longitude"][:]
print(np.max(latitudes)) # display the bounds of the file
print(np.min(latitudes))
uspeeds = dataset["uo"][:] # read current velocities
vspeeds = dataset["vo"][:]
mask = np.ma.getmaskarray(uspeeds) #remove cells with land (which are represented by a masked value)
keep_site = ~mask.all(axis=0)
iy, ix = np.where(keep_site)

resultantspeeds = np.sqrt(uspeeds**2 + vspeeds**2) # calculate the modulus of the tidal velocity
resultantdirection = (90 - np.degrees(np.arctan2(vspeeds, uspeeds))) % 360 #calculate resultant direction

#%%

grid15km_folder = f"{outputfolder}15km_grid/"
os.makedirs(f"{outputfolder}15km_grid/", exist_ok=True) #create the output folder if it does not already exist


sitecounter = 1 #initialise a site counter
sitekey = {}
timestrings = [timestamp.strftime("%d/%m/%Y %H:%M") for timestamp in datetimes] #timestamp formatting

###
### Write site locations file
###
with open(f"{grid15km_folder}site_locs.csv", "w") as sitefile: # makes the site locations index (one per square)
    sitefile.write("Site,Latitude,Longitude\n") #writes site, lat, long for each square
    for i in range(len(ix)): #loops through every valid cell
        latindex = iy[i]
        lat = latitudes[latindex]  # in this file latitudes are in descending order: by convention we've used
        lonindex = ix[i]
        lon = longitudes[lonindex]
        sitefile.write(f"{sitecounter},{lat},{lon}\n") #save the coordinates
        sitekey[(lat, lon)] = sitecounter
        sitecounter += 1

#
# Write one resource csv per site
#
for i in range(len(ix)): # for every valid cell
    latindex = iy[i]
    lonindex = ix[i]
    lat = latitudes[latindex]
    lon = longitudes[lonindex]
    site = sitekey[(lat, lon)]
    with open(f"{grid15km_folder}{site}.csv", "w") as sitefile:
        sitefile.write("Timestamp,hour,currentspeed,direction\n") #header
        for i in range(len(resultantspeeds)): #loop through the timesteps
            speed = resultantspeeds[i, latindex, lonindex]
            direction = resultantdirection[i, latindex, lonindex]
            sitefile.write(f"{timestrings[i]},{i%24},{speed:.2f},{direction:.1f}\n")

#
# 7km vs 1.5km comparison at the common Pentland Firth point
#

#%%
### Now for the 7km data
dataset_7km = nc.Dataset(f"{data_folder}/pentland/pentland_firth_7km_2025.nc")
print(dataset_7km)

timedata_7km = dataset_7km["time"][:]
datetimes_7km = [datetime.datetime.utcfromtimestamp(i) for i in timedata_7km]

latitudes_7km = dataset_7km["latitude"][:]
longitudes_7km = dataset_7km["longitude"][:]
uspeeds_7km = dataset_7km["uo"][:]
vspeeds_7km = dataset_7km["vo"][:]
mask_7km = np.ma.getmaskarray(uspeeds_7km) #remove cells with land (which are represented by a masked value)
keep_site_7km = ~mask_7km.all(axis=0)
iy_7km, ix_7km = np.where(keep_site_7km)

resultantspeeds_7km = np.sqrt(uspeeds_7km**2 + vspeeds_7km**2) # same formula as above, for the 7km grid
resultantdirection_7km = (90 - np.degrees(np.arctan2(vspeeds_7km, uspeeds_7km))) % 360

#%%
sitecounter_7km = 1
sitekey_7km = {}
timestrings_7km = [timestamp.strftime("%d/%m/%Y %H:%M") for timestamp in datetimes_7km]

grid7km_folder = f"{outputfolder}7km_grid/"
os.makedirs(grid7km_folder, exist_ok=True) #create the output folder if it does not already exist

with open(f"{grid7km_folder}site_locs.csv", "w") as sitefile:
    sitefile.write("Site,Latitude,Longitude\n")
    for i in range(len(ix_7km)): #loops through every valid 7km cell
        latindex = iy_7km[i]
        lat = latitudes_7km[latindex]
        lonindex = ix_7km[i]
        lon = longitudes_7km[lonindex]
        sitefile.write(f"{sitecounter_7km},{lat},{lon}\n")
        sitekey_7km[(lat, lon)] = sitecounter_7km
        sitecounter_7km += 1

for i in range(len(ix_7km)): # for every valid 7km cell
    latindex = iy_7km[i]
    lonindex = ix_7km[i]
    lat = latitudes_7km[latindex]
    lon = longitudes_7km[lonindex]
    site = sitekey_7km[(lat, lon)]
    with open(f"{grid7km_folder}{site}.csv", "w") as sitefile:
        sitefile.write("Timestamp,hour,currentspeed,direction\n")
        for i in range(len(resultantspeeds_7km)): #loop through the timesteps
            speed = resultantspeeds_7km[i, latindex, lonindex]
            direction = resultantdirection_7km[i, latindex, lonindex]
            sitefile.write(f"{timestrings_7km[i]},{i%24},{speed:.2f},{direction:.1f}\n")

#%%
### Locate the common comparison point (Inner Sound / Pentland Firth) in each grid
target_lat = 58.65833
target_lon = -3.12500

lat_diff = np.abs(latitudes - target_lat)      # 1.5km grid, from the block above
lat_index = np.argmin(lat_diff)                # index of the closest latitude
lon_diff = np.abs(longitudes - target_lon)
lon_index = np.argmin(lon_diff)
print(f"1.5km nearest cell: {latitudes[lat_index]:.4f}, {longitudes[lon_index]:.4f}")

lat_diff_7km = np.abs(latitudes_7km - target_lat)
lat_index_7km = np.argmin(lat_diff_7km)
lon_diff_7km = np.abs(longitudes_7km - target_lon)
lon_index_7km = np.argmin(lon_diff_7km)
print(f"7km nearest cell: {latitudes_7km[lat_index_7km]:.4f}, {longitudes_7km[lon_index_7km]:.4f}")

speed_15km_point = resultantspeeds[:, lat_index, lon_index]
speed_7km_point = resultantspeeds_7km[:, lat_index_7km, lon_index_7km]

#%%
#Define the overlapping period (most likely already exists if we are )
time15 = np.array(datetimes, dtype="datetime64[s]")
time7 = np.array(datetimes_7km, dtype="datetime64[s]")

common_times, index15, index7 = np.intersect1d(time15, time7, return_indices=True)

print(f"number of common timestamps: {len(common_times)}")
print(f"common period: {common_times[0]} to {common_times[-1]}")

#%%
### single point comparison, matched to the common timestamps above -
### 

speed_15km_point_matched = speed_15km_point[index15]
speed_7km_point_matched = speed_7km_point[index7]

point_mean_15km = np.mean(speed_15km_point_matched)
point_max_15km = np.max(speed_15km_point_matched)
point_mean_7km = np.mean(speed_7km_point_matched)
point_max_7km = np.max(speed_7km_point_matched)

print(f"point mean 15km: {point_mean_15km}")
print(f"point max 15km: {point_max_15km}")
print(f"point mean 7km: {point_mean_7km}")
print(f"point max 7km: {point_max_7km}")

point_mean_percent_diff = 100 * (point_mean_7km - point_mean_15km) / point_mean_15km
point_max_percent_diff = 100 * (point_max_7km - point_max_15km) / point_max_15km

print(f"point mean percent difference: {point_mean_percent_diff}")
print(f"point max percent difference: {point_max_percent_diff}")

plt.figure(figsize=(10, 4))
plt.plot(common_times, speed_15km_point_matched, linewidth=0.8, label="1.5km")
plt.plot(common_times, speed_7km_point_matched, linewidth=0.8, label="7km")
plt.xlabel("Date")
plt.ylabel("Current speed (m/s)")
plt.title("Pentland Firth: native point, 1.5km vs 7km")
plt.legend()
plt.tight_layout()
plt.savefig(f"{outputfolder}point_timeseries.png", dpi=150)
plt.show()

#%%
u15_common = np.ma.array(uspeeds[index15, :, :])
v15_common = np.ma.array(vspeeds[index15, :, :])

u7_common = np.ma.array(uspeeds_7km[index7, :, :])
v7_common = np.ma.array(vspeeds_7km[index7, :, :])

#Approximate AMM7 grid spacing
lat_spacing_7 = np.median(np.abs(np.diff(latitudes_7km)))
lon_spacing_7 = np.median(np.abs(np.diff(longitudes_7km)))

print(f"AMM7 latitude spacing: {lat_spacing_7:.5f} degrees")
print(f"AMM7 longitude spacing: {lon_spacing_7:.5f} degrees")

#
# Constructing AMM7 grid from AMM15
#

u_15_on_7 = np.ma.masked_all(u7_common.shape)
v_15_on_7 = np.ma.masked_all(v7_common.shape)

#How many AMM15 cells fit in each AMM7 cell
no_of_15_cells = np.zeros((len(latitudes_7km), len(longitudes_7km)), dtype=int)

dlat = np.median(np.abs(np.diff(latitudes_7km))) / 2
dlon = np.median(np.abs(np.diff(longitudes_7km))) / 2

for y, lat in enumerate(latitudes_7km):
    for x, lon in enumerate(longitudes_7km):
        iy = np.abs(latitudes - lat) <= dlat
        ix = np.abs(longitudes - lon) <= dlon

        no_of_15_cells[y, x] = np.sum(keep_site[iy, :][:, ix]) #this was declared above but never actually filled in before

        u_15_on_7[:, y, x] = np.ma.mean(u15_common[:, iy, :][:, :, ix], axis=(1, 2))
        v_15_on_7[:, y, x] = np.ma.mean(v15_common[:, iy, :][:, :, ix], axis=(1, 2))

speed_15_on_7 = np.ma.sqrt(u_15_on_7**2 + v_15_on_7**2)
speed_7_native = np.ma.sqrt(u7_common**2 + v7_common**2)

##Mean stats
mean_15_on_7 = np.ma.mean(speed_15_on_7, axis=0)
max_15_on_7 = np.ma.max(speed_15_on_7, axis=0)

mean_7 = np.ma.mean(speed_7_native, axis=0)
max_7 = np.ma.max(speed_7_native, axis=0)

print(f"15 on 7 mean: {mean_15_on_7}")
print(f"15 on 7 max: {max_15_on_7}")
print(f"7 mean: {mean_7}")
print(f"7 max: {max_7}")

print(max_15_on_7.shape)
print(max_7.shape)

print(f"number of 15km cells per 7km cell: {no_of_15_cells}")

#Set the turbine specification
water_density = 1027.0     # kg/m3,
rotor_diameter = 20        # m,
v_cut_in = 0.88             # m/s,
Cp = 0.37                   #
turbine_size = 2        # MW, rated power,
swept_area = np.pi * (rotor_diameter / 2) ** 2

rated_water_speed = (turbine_size * 1e6 / (0.5 * Cp * water_density * swept_area)) ** (1 / 3)
mean_speed_difference = mean_15_on_7 - mean_7
max_speed_difference = max_15_on_7 - max_7

mean_percent_diff = 100 * mean_speed_difference / mean_7
max_speed_difference = 100 * max_speed_difference / max_7

print(f"Mean Speed Percentage DIfference: {mean_percent_diff}")
print(f"Max Speed Percentage Difference: {max_speed_difference}")

#%%
#check coverage - a low count means that cell's average is built from very
#little data and shouldn't be trusted the same way as a well covered cell
MIN_COVERAGE = 5
for y in range(len(latitudes_7km)):
    for x in range(len(longitudes_7km)):
        if keep_site_7km[y, x] and no_of_15_cells[y, x] < MIN_COVERAGE:
            print(f"low coverage at {latitudes_7km[y]:.4f}, {longitudes_7km[x]:.4f}: only {no_of_15_cells[y,x]} cells")

#%%
#map of the mean speed percentage difference across the 7km grid
lat_edges = np.concatenate([latitudes_7km - lat_spacing_7 / 2, [latitudes_7km[-1] + lat_spacing_7 / 2]])
lon_edges = np.concatenate([longitudes_7km - lon_spacing_7 / 2, [longitudes_7km[-1] + lon_spacing_7 / 2]])

plot_diff = np.ma.masked_where((no_of_15_cells == 0) | (~keep_site_7km), mean_percent_diff)

plt.figure(figsize=(9, 5))
mesh = plt.pcolormesh(lon_edges, lat_edges, plot_diff, cmap="RdBu_r", vmin=-50, vmax=50, shading="flat")
plt.colorbar(mesh, label="mean speed % difference (7km vs 1.5km-on-7km)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Pentland Firth: resolution/model-fidelity gap by cell")
plt.tight_layout()
plt.savefig(f"{outputfolder}aggregated_map.png", dpi=150)
plt.show()

#%%
#aggregated 1.5km vs native 7km, all cells, with a 1:1 line
plot_mask = keep_site_7km & (no_of_15_cells > 0)
plt.figure(figsize=(6, 6))
plt.scatter(mean_15_on_7[plot_mask], mean_7[plot_mask], s=30)
lims = [0, max(mean_15_on_7[plot_mask].max(), mean_7[plot_mask].max()) * 1.05]
plt.plot(lims, lims, "k--", linewidth=0.8, label="1:1")
plt.xlabel("Aggregated 1.5km mean speed (m/s)")
plt.ylabel("Native 7km mean speed (m/s)")
plt.title("Pentland Firth: aggregated 1.5km vs native 7km, all cells")
plt.legend()
plt.tight_layout()
plt.savefig(f"{outputfolder}aggregated_scatter.png", dpi=150)
plt.show()

#%%
#how much does the exact point differ from the 7km-sized area average it sits inside
mean_15_on_7_at_target = mean_15_on_7[lat_index_7km, lon_index_7km]
point_vs_aggregate_diff = 100 * (point_mean_15km - mean_15_on_7_at_target) / mean_15_on_7_at_target

print(f"native point 1.5km mean: {point_mean_15km}")
print(f"aggregated 1.5km mean at same 7km cell: {mean_15_on_7_at_target}")
print(f"point vs aggregate percent difference: {point_vs_aggregate_diff}")


#
# AEP and load factor via SCORES' TidalStreamTurbineModel. 
#
#%%
from generation import TidalStreamTurbineModel

run_year = int(common_times[0].astype("datetime64[Y]").astype(int)) + 1970
hours_in_year = int((np.datetime64(f"{run_year+1}-01-01") - np.datetime64(f"{run_year}-01-01")) / np.timedelta64(1, "h"))
start_datetime = datetime.datetime(run_year, 1, 1)
timestrings_year = [(start_datetime + datetime.timedelta(hours=i)).strftime("%d/%m/%Y %H:%M") for i in range(hours_in_year)]

#%%
### point sites: site 1 = native 1.5km point, site 2 = native 7km point
point_scores_folder = f"{outputfolder}scores_point/"
os.makedirs(point_scores_folder, exist_ok=True)

with open(f"{point_scores_folder}site_locs.csv", "w") as sitefile:
    sitefile.write("Site,Latitude,Longitude\n")
    sitefile.write(f"1,{target_lat},{target_lon}\n")
    sitefile.write(f"2,{target_lat},{target_lon}\n")

point_speed_15km = list(speed_15km_point_matched)
while len(point_speed_15km) < hours_in_year:
    point_speed_15km.append(point_speed_15km[-1]) #pad to a full year, SCORES needs one row per hour

with open(f"{point_scores_folder}1.csv", "w") as sitefile:
    sitefile.write("Timestamp,hour,currentspeed,direction\n")
    for i in range(len(point_speed_15km)):
        sitefile.write(f"{timestrings_year[i]},{i%24},{point_speed_15km[i]:.2f},0.0\n")

point_speed_7km = list(speed_7km_point_matched)
while len(point_speed_7km) < hours_in_year:
    point_speed_7km.append(point_speed_7km[-1])

with open(f"{point_scores_folder}2.csv", "w") as sitefile:
    sitefile.write("Timestamp,hour,currentspeed,direction\n")
    for i in range(len(point_speed_7km)):
        sitefile.write(f"{timestrings_year[i]},{i%24},{point_speed_7km[i]:.2f},0.0\n")

#Pass the turbine specification explicitly so SCORES does not use its default
#turbine (rotor_diameter, v_cut_in, Cp, turbine_size, rated_water_speed).
model_point_15km = TidalStreamTurbineModel(sites=[1], year_min=run_year, year_max=run_year, data_path=point_scores_folder,
                                            rotor_diameter=rotor_diameter, rated_water_speed=rated_water_speed,
                                            v_cut_in=v_cut_in, Cp=Cp, turbine_size=turbine_size, save=False)
model_point_7km = TidalStreamTurbineModel(sites=[2], year_min=run_year, year_max=run_year, data_path=point_scores_folder,
                                           rotor_diameter=rotor_diameter, rated_water_speed=rated_water_speed,
                                           v_cut_in=v_cut_in, Cp=Cp, turbine_size=turbine_size, save=False)

aep_point_15km = sum(model_point_15km.power_out)
aep_point_7km = sum(model_point_7km.power_out)
lf_point_15km = model_point_15km.get_load_factor()
lf_point_7km = model_point_7km.get_load_factor()

print(f"point aep 15km: {aep_point_15km}")
print(f"point aep 7km: {aep_point_7km}")
print(f"point load factor 15km: {lf_point_15km}")
print(f"point load factor 7km: {lf_point_7km}")

aep_point_percent_diff = 100 * (aep_point_7km - aep_point_15km) / aep_point_15km
print(f"point aep percent difference: {aep_point_percent_diff}")

#%%
### grid sites: the aggregated 1.5km-on-7km and native 7km series, one
### folder each (same site_locs/sitekey pattern as the grid exports above),
### skipping cells with zero underlying 1.5km coverage
grid_15on7_folder = f"{outputfolder}scores_grid_15on7/"
os.makedirs(grid_15on7_folder, exist_ok=True)
grid_7native_folder = f"{outputfolder}scores_grid_7native/"
os.makedirs(grid_7native_folder, exist_ok=True)

sitecounter_15on7 = 1
sitekey_15on7 = {}
with open(f"{grid_15on7_folder}site_locs.csv", "w") as sitefile:
    sitefile.write("Site,Latitude,Longitude\n")
    for y in range(len(latitudes_7km)):
        for x in range(len(longitudes_7km)):
            if not keep_site_7km[y, x] or no_of_15_cells[y, x] == 0:
                continue
            lat = latitudes_7km[y]
            lon = longitudes_7km[x]
            sitefile.write(f"{sitecounter_15on7},{lat},{lon}\n")
            sitekey_15on7[(y, x)] = sitecounter_15on7
            sitecounter_15on7 += 1

for y in range(len(latitudes_7km)):
    for x in range(len(longitudes_7km)):
        if not keep_site_7km[y, x] or no_of_15_cells[y, x] == 0:
            continue
        site = sitekey_15on7[(y, x)]
        cell_speed = list(speed_15_on_7[:, y, x].filled(0.0))
        while len(cell_speed) < hours_in_year:
            cell_speed.append(cell_speed[-1])
        with open(f"{grid_15on7_folder}{site}.csv", "w") as sitefile:
            sitefile.write("Timestamp,hour,currentspeed,direction\n")
            for i in range(len(cell_speed)):
                sitefile.write(f"{timestrings_year[i]},{i%24},{cell_speed[i]:.2f},0.0\n")

sitecounter_7native = 1
sitekey_7native = {}
with open(f"{grid_7native_folder}site_locs.csv", "w") as sitefile:
    sitefile.write("Site,Latitude,Longitude\n")
    for y in range(len(latitudes_7km)):
        for x in range(len(longitudes_7km)):
            if not keep_site_7km[y, x] or no_of_15_cells[y, x] == 0:
                continue
            lat = latitudes_7km[y]
            lon = longitudes_7km[x]
            sitefile.write(f"{sitecounter_7native},{lat},{lon}\n")
            sitekey_7native[(y, x)] = sitecounter_7native
            sitecounter_7native += 1

for y in range(len(latitudes_7km)):
    for x in range(len(longitudes_7km)):
        if not keep_site_7km[y, x] or no_of_15_cells[y, x] == 0:
            continue
        site = sitekey_7native[(y, x)]
        cell_speed = list(speed_7_native[:, y, x].filled(0.0))
        while len(cell_speed) < hours_in_year:
            cell_speed.append(cell_speed[-1])
        with open(f"{grid_7native_folder}{site}.csv", "w") as sitefile:
            sitefile.write("Timestamp,hour,currentspeed,direction\n")
            for i in range(len(cell_speed)):
                sitefile.write(f"{timestrings_year[i]},{i%24},{cell_speed[i]:.2f},0.0\n")

#%%
aep_15_on_7_scores = np.full((len(latitudes_7km), len(longitudes_7km)), np.nan)
aep_7_native_scores = np.full((len(latitudes_7km), len(longitudes_7km)), np.nan)

for y in range(len(latitudes_7km)):
    for x in range(len(longitudes_7km)):
        if not keep_site_7km[y, x] or no_of_15_cells[y, x] == 0:
            continue
        site_15on7 = sitekey_15on7[(y, x)]
        site_7native = sitekey_7native[(y, x)]
        model_15on7 = TidalStreamTurbineModel(sites=[site_15on7], year_min=run_year, year_max=run_year, data_path=grid_15on7_folder,
                                               rotor_diameter=rotor_diameter, rated_water_speed=rated_water_speed,
                                               v_cut_in=v_cut_in, Cp=Cp, turbine_size=turbine_size, save=False)
        model_7native = TidalStreamTurbineModel(sites=[site_7native], year_min=run_year, year_max=run_year, data_path=grid_7native_folder,
                                                 rotor_diameter=rotor_diameter, rated_water_speed=rated_water_speed,
                                                 v_cut_in=v_cut_in, Cp=Cp, turbine_size=turbine_size, save=False)
        aep_15_on_7_scores[y, x] = sum(model_15on7.power_out)
        aep_7_native_scores[y, x] = sum(model_7native.power_out)

aep_percent_diff_scores = 100 * (aep_7_native_scores - aep_15_on_7_scores) / aep_15_on_7_scores

print(f"AEP 15 on 7 (via SCORES): {aep_15_on_7_scores}")
print(f"AEP 7 native (via SCORES): {aep_7_native_scores}")
print(f"AEP Percentage Difference (via SCORES): {aep_percent_diff_scores}")

# %%

plot_aep_15 = np.ma.masked_invalid(aep_15_on_7_scores)

plt.figure(figsize=(9,5))

mesh = plt.pcolormesh(
    lon_edges,
    lat_edges,
    plot_aep_15,
    cmap="viridis",
    shading="flat",
)


plt.colorbar(mesh, label="AEP (MWh/year)")
plt.xlabel("longitude")
plt.ylabel("latitude")
plt.title("AEP from 15 on 7 reconstruction")

# %%
plt.tight_layout()
plt.show()


vmin = min(np.nanmin(aep_15_on_7_scores),np.nanmin(aep_7_native_scores))
vmax = max(np.nanmax(aep_15_on_7_scores),np.nanmax(aep_7_native_scores))

plot_aep_7 = np.ma.masked_invalid(aep_7_native_scores)

plt.figure(figsize=(9,5))

mesh = plt.pcolormesh(
    lon_edges,
    lat_edges,
    plot_aep_7,
    cmap="viridis",
    shading="flat",
    vmin=vmin,
    vmax=vmax,
)


plt.colorbar(mesh, label="AEP (MWh/year)")
plt.xlabel("longitude")
plt.ylabel("latitude")
plt.title("AEP from Native AMM7")
plt.tight_layout()
plt.show()
# %%

plt_aep_diff = np.ma.masked_invalid(aep_percent_diff_scores)

plt.figure(figsize=(9,5))
# %%
mesh = plt.pcolormesh(
    lon_edges,
    lat_edges,
    plt_aep_diff,
    cmap="RdBu_r",
    shading="flat",
    vmin=-100,
    vmax=100,
)

plt.colorbar(mesh, label="AEP Difference")
plt.xlabel("longitude")
plt.ylabel("latitude")
plt.title("Pentland Firth: AEP Difference (AMM7 vs AMM15 on 7)")
plt.show() 
# %%
