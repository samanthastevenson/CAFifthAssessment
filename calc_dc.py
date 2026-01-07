import numpy as np

# Drought Code (DC): needed for input to the Fire Weather Index
# Original algorithm developed by Dowdy et al. (2009)
# Adapted from the Python version created by Touma et al. (2022)

# Inputs:
# PR = daily precipitation (units: mm/day)
# TMAX = daily maximum temperature (units: deg C)

# Outputs:
# DC = numpy array with dimension time, lat, lon containing the DC index values


def calc_dc(PR, TMAX):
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

    # global implementation of effective day length
    L_f = 1.43*L_eff - 4.25
    L_f[L_f < -1.6] = -1.6

    dc0 = np.full(fill_value=15.0, shape=(nlat, nlon))

    print('DC calculation', flush=True)
    DC = np.full(fill_value=-999.0, shape=(ntime, nlat, nlon))

    for tt in range(0, ntime, 1):
        doy = tt % ndays

        # effective rainfall
        R_day = PR[tt, :, :]
        R_eff = 0.83*R_day - 1.27
        R_eff[R_day <= 2.8] = 0

        # rainfall phase
        q0 = 800*np.exp((-1*dc0)/400)
        q_r = q0 + 3.937*R_eff
        dc_r = 400*np.log(800/q_r)
        dc_r[dc_r <= 0] = 0

        # drying phase
        tmax_day = TMAX[tt, :, :]
        L_f_day = L_f[doy, :, :]
        dc_d = 0.5*(0.36*(tmax_day+2.8)+L_f_day)
        dc_d[tmax_day <= -2.8] = 0.5*L_f_day[tmax_day <= -2.8]

        # new drought code
        DC[tt, :, :] = dc_r+dc_d

        # update initial values
        dc0 = DC[tt, :, :]

    return DC