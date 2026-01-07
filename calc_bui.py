import numpy as np

# Build Up Index (BUI): needed for input to the Fire Weather Index
# Original algorithm developed by Dowdy et al. (2009)
# Adapted from the Python version created by Touma et al. (2022)

# Inputs:
# DMC = Duff Moisture Code (from calc_dmc.py)
# DC = Drought Code (from calc_dc.py)

# Outputs:
# BUI = numpy array with dimension time, lat, lon containing the BUI index values


def calc_bui(DMC, DC):
    # Dimension lengths, taken from DMC (should be identical to DC)
    ntime = len(DMC.time)
    nlat = len(DMC.lat)
    nlon = len(DMC.lon)

    BUI = np.full(fill_value=-999.0, shape=(ntime, nlat, nlon))

    # BUI calculation
    for tt in range(0, ntime, 1):
        DMC_day = DMC[tt, :, :]
        DC_day = DC[tt, :, :]
        bui_opt1 = 0.8*DMC_day*DC_day/(DMC_day+0.4*DC_day)
        bui_opt2 = DMC_day - (1 - 0.8*(DMC_day+0.4*DC_day)) * (0.92 + (0.0114*DMC_day)**1.7)

        BUI_day = np.full(fill_value=-999.0, shape=DMC_day.shape)
        BUI_day[DMC_day <= (0.4*DC_day)] = bui_opt1[DMC_day <= (0.4*DC_day)]
        BUI_day[DMC_day > (0.4*DC_day)] = bui_opt2[DMC_day > (0.4*DC_day)]
        BUI_day[BUI_day < 0] = 0
        BUI[tt, :, :] = BUI_day

    return BUI