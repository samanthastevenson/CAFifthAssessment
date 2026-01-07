import numpy as np

# Fine Fuel Moisture Code (FFMC): needed for input to the Fire Weather Index
# Original algorithm developed by Dowdy et al. (2009)
# Adapted from the Python version created by Touma et al. (2022)

# Inputs: 
# PR = daily precipitation (units: mm/day)
# TMAX = daily maximum temperature (units: deg C)
# RH = daily average relative humidity (units: %)
# WIND = daily wind speed (units: km/h)

# Outputs:
# FFMC = numpy array with dimension time, lat, lon containing the FFMC index values


def calc_ffmc(PR, TMAX, RH, WIND):
    ntime = len(PR.time)
    nlat = len(PR.lat)
    nlon = len(PR.lon)

    # initial moisture content: assume zero everywhere as a starting point
    m0 = np.full(fill_value=125, shape=(nlat, nlon)) # initial moisture content - guess
    FFMC = np.zeros([ntime, nlat, nlon])

    # Influence of rainfall
    for dd in range(0, ntime, 1):
        R_eff = PR[dd, :, :] - 0.5
        R_eff[R_eff < 0] = 0

        # drying diffusion rate k_d
        k_d = 0.581*np.exp(0.0365*TMAX[dd, :, :])*(0.424*(1-(RH[dd, :, :]/100)**1.7) + 0.0694*np.sqrt(WIND[dd, :, :])*(1-(RH[dd, :, :]/100)**8))
 
        # drying equilibrium moisture content E_d
        E_d = 0.942*(RH[dd, :, :]**0.679) + 11*np.exp((RH[dd, :, :]-100)/10) + 0.18*(21.1-TMAX[dd, :, :])*(1-np.exp(-0.115*RH[dd, :, :]))
 
        # wetting diffusion rate k_w
        k_w = 0.581*np.exp(0.0365*TMAX[dd, :, :])*(0.424*(1-((100-RH[dd, :, :])/100)**1.7) + 0.0694*np.sqrt(WIND[dd, :, :])*(1-((100-RH[dd, :, :])/100)**8))
 
        # wetting equilibrium moisture content E_w
        E_w = 0.618*(RH[dd, :, :]**0.753) + 10*np.exp((RH[dd, :, :]-100)/10) + 0.18*(21.1-TMAX[dd, :, :])*(1-np.exp(-0.115*RH[dd, :, :]))

        m_r = np.full(fill_value=-999.0, shape=m0.shape)
        m_r_small = m0 + (42.5*R_eff*np.exp(-100/(251-m0))*(1-np.exp(-(6.93/R_eff))))
        m_r_large = m_r_small + (0.0015*(m0-150)**2)*np.sqrt(R_eff)
        m_r[m0 <= 150] = m_r_small[m0 <= 150]
        m_r[m0 > 150] = m_r_large[m0 > 150]
        m_r[m_r > 250] = 250
        m_r[m_r < 0] = 0
 
        m = np.full(fill_value=-999.0, shape=m0.shape)
        # if m_r > E_d then fuel is drying at the diffusion rate k_d
        m_drying = E_d + (m_r - E_d)*(10**(-1*k_d))
        # if m_r < E_w then fuel is wetting at the diffusion rate k_w
        m_wetting = E_w - (E_w - m_r)*(10**(-1*k_w))
 
        m[m_r > E_d] = m_drying[m_r > E_d]
        m[m_r < E_w] = m_wetting[m_r < E_w]
 
        # if E_w < m_r < E_d then m = m_r
        m[(m_r < E_d) & (m_r > E_w)] = m_r[(m_r < E_d) & (m_r > E_w)]
 
        # calculate new ffmc
        FFMC[dd, :, :] = 59.5 * (250-m) / (147.2 + m)
        # new moisture content
        m0 = 147.2 * (101 - FFMC[dd, :, :]) / (59.5 + FFMC[dd, :, :])

    return FFMC, m0