import numpy as np
import sys
import glob
import xarray as xr

# Duff Moisture Code (DMC): needed for input to the Fire Weather Index
# Original algorithm developed by Dowdy et al. (2009)
# Adapted from the Python version created by Touma et al. (2022)

# Inputs:
# PR = daily precipitation (units: mm/day)
# TMAX = daily maximum temperature (units: deg C)
# RH = daily average relative humidity (units: %)

# Outputs:
# DMC = numpy array with dimension time, lat, lon containing the DMC index values


def calc_dmc(PR, TMAX, RH):
    ntime = len(PR.time)
    nlat = len(PR.lat)
    nlon = len(PR.lon)

    def daylength(dayOfYear, lat): # copied from https://gist.github.com/anttilipp/ed3ab35258c7636d87de6499475301ce
        latInRad = np.deg2rad(lat)
        declinationOfEarth = 23.45*np.sin(np.deg2rad(360.0*(283.0+dayOfYear)/365.0))
        if_calc = -np.tan(latInRad) * np.tan(np.deg2rad(declinationOfEarth))
        return_array = np.full(fill_value=-999.0, shape=lat.shape)
        return_array[if_calc <= -1.0] = 24.0
        return_array[if_calc >= 1.0] = 0.0
        hour_angle = np.rad2deg(np.arccos(-np.tan(latInRad) * np.tan(np.deg2rad(declinationOfEarth))))
        return_array[(if_calc > -1.0) & (if_calc < 1.0)] = 2*hour_angle[(if_calc > -1.0) & (if_calc < 1.0)]/15

        return return_array

    day_length = np.full(fill_value=-999.0, shape=(ndays, nlat, nlon))

    for dd in range(0, ndays, 1):
        doy = dd + 1
        day_length_1d = daylength(doy, lat) 
        day_length[dd, :, :] = np.broadcast_to(day_length_1d, shape=(nlon, nlat)).T

    L_eff = day_length - 3 # approx 3 hours less than duration of daylight
    L_eff[L_eff < 0] = 0

    dmc0 = np.full(fill_value=50, shape=(nlat, nlon))
    m0 = 20 + np.exp(5.6348-dmc0/43.43)

    DMC = np.full(fill_value=-999.0, shape=(ntime, nlat, nlon))

    for tt in range(0, ntime, 1):
        doy = tt % ndays
        print(str(tt+1) + ' (doy = '+str(doy+1)+') out of ' + str(ntime) + ' days', flush=True)

        # calculate effective rainfall
        R_day = PR[tt, :, :]
        R_eff = 0.92*R_day - 1.27
        R_eff[R_day <= 1.5] = 0

        # coefficient b is a function of dmc0
        b = np.full(fill_value=-999.0, shape=m0.shape)
        b_opt1 = 100/(0.5+0.3*dmc0)
        b_opt2 = 14-1.3*np.log(dmc0)
        b_opt3 = 6.2*np.log(dmc0)-17.2
        b[dmc0 <= 33] = b_opt1[dmc0 <= 33]
        b[(dmc0 > 33) & (dmc0 <= 65)] = b_opt2[(dmc0 > 33) & (dmc0 <= 65)]
        b[dmc0 > 65] = b_opt3[dmc0 > 65]

        # modified moisture content
        m_r = m0 + (1000*R_eff)/(48.77+b*R_eff)
        # Wetting phase of DMC
        dmc_r = 244.72 - 43.43*np.log(m_r - 20)
        dmc_r[dmc_r <= 0] = 0

        # Drying phase of DMC
        dmc_d = 1.894*(TMAX[tt, :, :]+1.1)*(100-RH[tt, :, :])*L_eff[doy, :, :]*10**(-4)
        dmc_d[TMAX[tt, :, :] < -1.1] = 0 # "adjust" for TMAX < -1.1

        # new dmc
        DMC[tt, :, :] = dmc_r + dmc_d

        # moisture content for duff layer
        m = 20 + np.exp(5.6348-DMC[tt, :, :]/43.43)

        # update initial moisture content
        m0 = m

        # update initial dmc
        dmc0 = DMC[tt, :, :]

    # Return full array
    return DMC