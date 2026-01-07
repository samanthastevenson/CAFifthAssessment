# Calculate potential evapotranspiration using the Penman-Monteith formulation
# July 2025
# Adapted from the Stevenson et al. (2016) rewriting of the Jacobi et al. (2013) Matlab PDSI toolbox
# (ChatGPT used in the adaptation process)

import numpy as np

def penman_monteith_pet(T_C, Rn, RH, PS=None, elevation=None):
    """
    Simplified Penman–Monteith PET (Cook et al. 2014 GCM adaptation)
    - u2 fixed at 1 m/s
    - G = 0
    - Temperature below 0°C -> PET = 0
    - Output PET in inches/month

    Parameters
    ----------
    T_C : xr.DataArray
        Air temperature at 2m in Celsius (time, lat, lon)
    Rn : xr.DataArray
        Net surface radiation in MJ/m²/day (time, lat, lon)
    PS : xr.DataArray
        Surface pressure in kPa (time, lat, lon)
    RH : xr.DataArray
        Relative humidity in % (time, lat, lon)

    Returns
    -------
    PET_in : xr.DataArray
        Potential evapotranspiration in inches/month
    """

    # --- Set negative temps to zero
    T_C = T_C.where(T_C >= 0, 0)

    # --- If PS not provided, estimate from elevation
    if PS is None:
        if elevation is None:
            raise ValueError("Must provide either surface pressure (PS) or elevation.")
        PS = 101.3 * ((293.0 - 0.0065 * elevation) / 293.0) ** 5.26

    # --- Constants
    lambda_val = 2.45  # latent heat of vaporization, MJ/kg (source: http://www.fao.org/docrep/x0490e/x0490e07.htm#latent%20heat%20of%20vaporization%20%28l%29)
    G = 0.0            # soil heat flux, MJ/m²/day

    # --- Psychrometric constant (kPa/°C)
    gamma = 0.00162 * (PS / lambda_val)

    # --- Saturation vapor pressure (kPa)
    es = 0.611 * np.exp(17.27 * T_C / (T_C + 237.3))

    # --- Actual vapor pressure (kPa)
    ea = (RH / 100.0) * es

    # --- Vapor pressure deficit (kPa)
    VPD = es - ea

    # --- Slope of vapor pressure curve (kPa/°C)
    Delta = (2503.1 * np.exp(17.27 * T_C / (T_C + 237.3))) / ((T_C + 237.3) ** 2)

    # --- PET in mm/day
    PET_mm_day = (
        0.408 * Delta * (Rn - G)
        + gamma * (900.0 / (T_C + 273.0)) * VPD
    ) / (Delta + gamma * (1.34))

    # --- Convert mm/day to mm/month using days in month
    days_in_month = T_C["time"].dt.days_in_month
    PET_mm_month = PET_mm_day * days_in_month

    # --- Convert mm to inches
    PET_in_month = PET_mm_month / 25.4

    # Ensure PET is non-negative
    PET_in_month = PET_in_month.where(PET_in_month > 0, 0)

    return PET_in_month