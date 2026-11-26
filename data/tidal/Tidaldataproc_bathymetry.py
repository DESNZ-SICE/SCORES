#%%
import numpy as np
import netCDF4 as nc
import glob
import datetime
import os

# 1.5 km depth-average (barotropic) currents, variables ubar and vbar
dataset=nc.Dataset("w:/scores-data/tidal stream ben/NetCDF/Pentland_reconstructed/cmems_pentland_firth_1.5km_depth_average_2016_2018.nc")  #open the currents file

# the seabed depth for the same area, variable deptho, from the CMEMS static dataset
# cmems_mod_nws_phy_anfc_1.5km_static (download a box a little wider than the currents box)
depthdataset=nc.Dataset("w:/scores-data/tidal stream ben/NetCDF/Pentland/cmems_pentland_firth_1.5km_static_bathymetry.nc")

# %%
print(dataset)
#Read Timestamps - read all time values and then convert each time value into datetime UTC
timedata=dataset["time"][:]
datetimes=list(nc.num2date(timedata, dataset["time"].units, calendar=getattr(dataset["time"], "calendar", "standard"), only_use_cftime_datetimes=False, only_use_python_datetimes=True))
print("Original time range:", datetimes[0], "to", datetimes[-1])
print("Output time range:", datetimes[0], "to", datetimes[-1])
# Check - SCORES needs one row per hour with no gaps, starting at 00:00 on the 1st of a month
if not all((b-a)==datetime.timedelta(hours=1) for a,b in zip(datetimes[:-1],datetimes[1:])):
    raise ValueError("The currents file is not a continuous hourly record")
if not (datetimes[0].day==1 and datetimes[0].hour==0):
    raise ValueError("The record must start at 00:00 on the 1st of a month")
# %%
latitudes = dataset["latitude"][:]  # get the latitudes and longitudes from the file
longitudes = dataset["longitude"][:]
print(np.max(latitudes)) # display the bounds of the file
print(np.min(latitudes))
# ubar and vbar (depth-average)
uspeeds=dataset["ubar"][:] # read current velocities
vspeeds=dataset["vbar"][:]
mask=np.ma.getmaskarray(uspeeds) #remove cells with land (which are represented by a masked value)
# keep only cells with data at every time step (all() would keep a cell with gaps, and a gap would be written as "--")
keep_site=~mask.any(axis=0)
iy,ix=np.where(keep_site) #make index of valid cells

resultantspeeds=np.sqrt(uspeeds**2+vspeeds**2) # calculate the modulus of the tidal velocity
resultantdirection=(90 - np.degrees(np.arctan2(vspeeds,uspeeds))) % 360

# read the seabed depth (m) and the grid it sits on
depthlatitudes = depthdataset["latitude"][:]
depthlongitudes = depthdataset["longitude"][:]
depths = np.ma.filled(np.squeeze(depthdataset["deptho"][:]), np.nan) # dimensions (latitude, longitude)
# %%
outputfolder="w:/scores-data/tidal stream ben/CSV/Pentland/" #set output folder
os.makedirs(outputfolder, exist_ok=True) # Nmake the folder if it is not there

sitecounter=1 #initialise a site counter
sitekey={}
sitedepth={}
timestrings = [timestamp.strftime("%d/%m/%Y %H:%M") for timestamp in datetimes] #timestamp formatting

### Write site locations file
with open(f"{outputfolder}site_locs.csv", "w") as sitefile: # makes the site locations index (one per square)
    sitefile.write("Site,Latitude,Longitude,Waterdepth_m\n") #writes site, lat. long for each square

    for i in range(len(ix)): #loops through every valid cell

        latindex = iy[i] #Latitude grid array index
        lat=latitudes[latindex] #lat position

        lonindex=ix[i] #longitude grid array index
        lon=longitudes[lonindex] #lon position
        #Find the nearest depth-grid cell
        depthlatindex=np.argmin(np.abs(depthlatitudes-lat))
        depthlonindex=np.argmin(np.abs(depthlongitudes-lon))
        waterdepth=depths[depthlatindex,depthlonindex]
        if np.isnan(waterdepth):
                    raise ValueError(f"The depth at latitude {lat}, longitude {lon} is missing")
        sitefile.write(f"{sitecounter},{lat},{lon},{waterdepth}\n") #save the coordinates
        sitekey[(lat,lon)]=sitecounter

        sitecounter += 1

#
# Write one resource csv per site
#
for i in range(len(ix)): # for every valid cell
    latindex=iy[i]
    lonindex=ix[i]
    lat=latitudes[latindex]
    lon=longitudes[lonindex]
    site=sitekey[(lat,lon)]
    with open(f"{outputfolder}{site}.csv", "w") as sitefile:
        # CHANGED: currentspeed must stay the THIRD column, because the model reads the speed by position (column 3).
        # u and v come after direction. Before, u and v were written before the speed, so the model would have read u.
        sitefile.write("Timestamp,hour,currentspeed,direction,u,v\n") #header
        for t in range(len(resultantspeeds)): #loop through the timesteps (CHANGED: t, so it does not reuse i)
            u = uspeeds[t, latindex, lonindex]
            v = vspeeds[t, latindex, lonindex]
            speed = resultantspeeds[t,latindex,lonindex]
            direction= resultantdirection[t, latindex, lonindex]
            # CHANGED: more decimals, so the speed is not rounded to 0.01 m/s
            sitefile.write(f"{timestrings[t]},{t%24},{speed:.6f},{direction:.1f},{u:.6f},{v:.6f}\n")
# %%
