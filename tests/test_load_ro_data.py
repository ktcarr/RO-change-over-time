"""
Checks of src.ro.load_ro_data's regression of h on T (h_hat). With h_by_window,
h_hat is uncorrelated with T in every window (one coefficient per window); with
the pooled fit it is uncorrelated only over all windows together. Reads CESM2's
indices (DATA_FP); run with the repo's environment. It uses the mean-removed
version (remove_median=False): the indices have the ensemble mean removed, so
the monthly means are already zero and removing them leaves the covariance
unchanged (the median would shift it). It doesn't check the RO fit itself.
"""

import numpy as np
import xarray as xr

import src.ro


def get_window_cov(data):
    """
    Covariance of h_hat and T_3 in each window, pooling members and times.

    Args:
        - data (xr.Dataset): "T_3" and "h_hat", dims (member, year, time)

    Returns:
        - cov (np.ndarray): covariance for each window, shape (year,)
    """

    ## covariance over members and times, one value per window
    cov = xr.cov(data["h_hat"], data["T_3"], dim=["time", "member"], ddof=0)

    return cov.values


def test_h_by_window_uncorrelated_in_each_window():
    """Per-window fit: h_hat uncorrelated with T in every window."""

    ## one coefficient per window, all months together; mean removed
    data, _ = src.ro.load_ro_data(
        remove_median=False, h_by_month=False, h_by_window=True
    )

    ## covariance in each window is zero to roundoff
    assert np.allclose(get_window_cov(data), 0, atol=1e-10)


def test_pooled_fit_leaves_window_covariance():
    """Pooled fit: some window keeps a covariance (the fits really differ)."""

    ## one coefficient for all windows and months; mean removed
    data, _ = src.ro.load_ro_data(
        remove_median=False, h_by_month=False, h_by_window=False
    )

    ## the coefficient changes from 0.44 to 0.56 across windows, so at least
    ## one window's covariance is clearly non-zero
    assert np.abs(get_window_cov(data)).max() > 1e-3
