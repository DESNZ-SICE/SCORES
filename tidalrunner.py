#%%
import generation
import numpy as np
import Loaderfunctions
import datetime

jongroatslat=58.75
jongroatslong=-3.18


morlaislat=53.304477
morlaislon=-4.752406

tidalstreamdatafolder = "W:/scores-data/tidal stream/"
tidalsitelocs = np.loadtxt(tidalstreamdatafolder + "site_locs.csv", skiprows=1, delimiter=",")

site, within100= Loaderfunctions.latlongtosite([jongroatslat],[jongroatslong],tidalsitelocs)

sites=[int(i) for i in site]
print(sites)
# %%
sites=[27000]
tidalgenerator=generation.TidalStreamTurbineModel(
    sites=sites,
    year_min=2017,
    year_max=2017,
    data_path=tidalstreamdatafolder,
    rated_water_speed=0.3,
    v_cut_in=0.1,
    turbine_size=1.5,
    rotor_diameter=200
)
print(tidalgenerator.get_load_factor())
#%%

print(tidalgenerator.rotor_diameter)


# %%
import matplotlib.pyplot as plt
plt.plot(tidalgenerator.power_out_array)
plt.xlabel("hours")
plt.ylabel("Generation (MW)")
plt.show()
# %%
