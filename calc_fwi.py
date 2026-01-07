import numpy as np
import sys
import glob
import xarray as xr

# Fire Weather Index (FWI) calculation
# Original algorithm developed by Dowdy et al. (2009)
# Adapted from the Python version created by Touma et al. (2022)

# Inputs:
# BUI = Build Up Index (from calc_bui.py)
# ISI = Initial Spread Index (from calc_isi.py)

# Outputs:
# FWI = numpy array with dimension time, lat, lon containing the FWI index values


def calc_fwi(BUI, ISI):

    # Dimension lengths
    ntime = len(BUI.time)
    nlat = len(BUI.lat)
    nlon = len(BUI.lon)

    # Initialize FWI array
    FWI = np.full(fill_value=-999.0, shape=(ntime, nlat, nlon))

    # Calculate FWI for each timestep
    for tt in range(0, ntime, 1):
        print(str(tt+1) + '  out of ' + str(ntime), flush=True)

        BUI_day = BUI[tt, :, :]
        ISI_day = ISI[tt, :, :]

        Fd_opt1 = 0.626*BUI_day**0.809 + 1
        Fd_opt2 = 1000/(25 + 108.64*np.exp(-0.023*BUI_day))

        Fd = np.full(fill_value=-999.0, shape=BUI_day.shape)
        Fd[BUI_day <= 80] = Fd_opt1[BUI_day <= 80]
        Fd[BUI_day > 80] = Fd_opt2[BUI_day > 80]
        B = 0.1*Fd*ISI_day

        FWI_day = B
        FWI_day[B >= 1] = np.exp(2.72*(0.434*np.log(B[B >= 1]))**0.647)

        FWI[tt, :, :] = FWI_day

    return FWI