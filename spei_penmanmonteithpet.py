from penman_monteith_pet import penman_monteith_pet
import numpy as np
import xarray as xr
from scipy.stats import norm


def _l_moments(sample):
    """Compute L1, L2, L3 (first 3 L-moments) from a 1D array."""
    x = np.sort(sample)
    n = len(x)
    if n < 3:
        return np.nan, np.nan, np.nan

    b0 = np.mean(x)
    b1 = np.sum([(k / (n - 1)) * x[k] for k in range(n)]) / n
    b2 = np.sum([((k * (k - 1)) / ((n - 1) * (n - 2))) * x[k] for k in range(n)]) / n

    l1 = b0
    l2 = 2*b1 - b0
    l3 = 6*b2 - 6*b1 + b0

    return l1, l2, l3


def _fit_loglogistic_lmom(sample):
    """Fit 3-parameter log-logistic to sample using L-moments."""
    x = np.sort(sample)
    n = len(x)
    if n < 3:
        return np.nan, np.nan, np.nan

    # Estimate L-moments
    l1, l2, l3 = _l_moments(x)
    t3 = l3 / l2  # L-skewness

    # Empirical relation from Vicente-Serrano et al. (2010)
    beta = (0.140 + 0.230*t3) / (1 - 0.870*t3)  # shape parameter
    alpha = l2 * beta / np.sin(np.pi / beta)    # scale parameter
    gamma = l1 - (alpha * np.tan(np.pi * (0.5 - 0.5/beta)))  # location parameter

    return alpha, beta, gamma


def _spei_1d(series):
    """SPEI for a 1D water balance series (P - PET)."""
    out = np.full_like(series, np.nan, dtype=float)

    valid_mask = ~np.isnan(series)
    valid_series = series[valid_mask]
    if len(valid_series) < 3:
        return out

    # Fit distribution
    alpha, beta, gamma = _fit_loglogistic_lmom(valid_series)
    if np.isnan(alpha):
        return out

    # CDF
    cdf = 1.0 / (1.0 + (alpha / (valid_series - gamma))**beta)

    # Convert to z-scores
    out[valid_mask] = norm.ppf(cdf)

    return out


def spei_from_penman_monteith(precip, T_C, Rn, RH, PS=None, elevation=None, scale=3):
    """
    SPEI using Penman–Monteith PET and L-moments log-logistic fitting.
    """
    PET = penman_monteith_pet(T_C, Rn, RH, PS=PS, elevation=elevation)
    D = precip - PET

    # Aggregate over scale months
    D_scale = D.rolling(time=scale, center=False).sum()

    # Apply L-moments fit for each grid cell
    SPEI = xr.apply_ufunc(
        _spei_1d,
        D_scale,
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float]
    )
    #print("Printing SPEI output")
    #print(SPEI.values)

    return SPEI