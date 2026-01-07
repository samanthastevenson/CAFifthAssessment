import numpy as np

# Initial Spread Index (ISI): needed for input to the Fire Weather Index
# Original algorithm developed by Dowdy et al. (2009)
# Adapted from the Python version created by Touma et al. (2022)

# Inputs:
# FFMC = Fine Fuel Moisture Code, calculated by function calc_ffmc.py
# WIND = daily wind speed (units: km/h)

# Outputs:
# ISI = numpy array with dimension time, lat, lon containing the ISI index values


def calc_isi(FFMC, WIND):
    # reading in dimensions/coords from xr_wind
    ntime = len(WIND.time)
    nlat = len(WIND.lat)
    nlon = len(WIND.lon)

    print('masking high vals of wind', flush=True)
    WIND = np.ma.masked_array(WIND, mask=(WIND > 100)) # limited to 100 km/h

    ISI = np.full(fill_value=-999.0, shape=(ntime, nlat, nlon))

    for tt in range(0, ntime, 1):
        print(str(tt+1) +' out of ' + str(ntime), flush=True)
        FW = np.exp(0.05039*WIND[tt, :, :])
        m = 147.2 * (101.0 - FFMC[tt, :, :]) / (59.5 + FFMC[tt, :, :])
        FF = 91.9*np.exp(-0.1386*m)*(1+((m**5.31)/(4.93*10**7)))
        ISI[tt, :, :] = 0.208 * FW * FF

    return ISI