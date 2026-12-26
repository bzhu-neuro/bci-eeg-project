
"""
Phase-synchrony measures. 
"""


import numpy as np
from scipy.signal import hilbert




def analytic_signal(X):
    """
    Compute the analytic signal with the Hilbert transform.

    Its angle is the instantaneous phase and its magnitude the amplitude
    envelope. Band-pass filter X first; phase is only meaningful for a
    narrow-band signal.

    Parameters
    ----------
    X : array-like, shape (..., n_times)
        Real-valued signal.

    Returns
    -------
    ndarray of complex, same shape as X
    """
    return hilbert(np.asarray(X), axis=-1)


def crop_window(X, sfreq, epoch_tmin, tmin, tmax):
    """
    Cut a time window out of epoched data.

    Parameters
    ----------
    X : ndarray, shape (..., n_times)
    sfreq : float
        Sampling rate in Hz.
    epoch_tmin : float
        Time of the first sample, in seconds relative to the cue.
    tmin, tmax : float
        Window start (included) and end (excluded), in seconds relative to
        the cue.

    Returns
    -------
    ndarray, shape (..., round((tmax - tmin) * sfreq))
        A view into X, not a copy.

    Raises
    ------
    ValueError
        If the window is empty or does not fit inside the epoch.
    """
    i0 = round((tmin - epoch_tmin) * sfreq)
    i1 = i0 + round((tmax - tmin) * sfreq)
    if i0 < 0 or i1 > X.shape[-1] or i1 <= i0:
        raise ValueError(f"The Window does not Fit since i0 = {i0}, i1 = {i1}, and the length of time is {X.shape[-1]}")
    return X[..., i0:i1]

def plv_matrix(z):
    """
    Phase-locking value (PLV) between all channel pairs, for each trial.

    PLV is the magnitude of the time-averaged unit vector of the phase
    difference: 1 is a constant phase difference, near 0 is no consistent
    relation. It ignores amplitude, but volume conduction can inflate it.

    Parameters
    ----------
    z : ndarray of complex, shape (n_trials, n_channels, n_times)
        Analytic signal; must contain no zeros.

    Returns
    -------
    ndarray, shape (n_trials, n_channels, n_channels)
        Symmetric matrices with ones on the diagonal.
    """
    u = z / abs(z)
    complex_PLV = np.einsum("eit,ejt->eij", u, np.conj(u)) / z.shape[-1]
    return abs(complex_PLV)



def band_power(z):
    """
    Mean squared amplitude envelope over time.

    Parameters
    ----------
    z : ndarray of complex, shape (..., n_times)
        Analytic signal of band-passed data.

    Returns
    -------
    ndarray, shape (...)
        About twice the variance of the underlying real signal.
    """
    return np.mean(np.abs(z) ** 2, axis = -1)



def pair_indices(n_channels):
    """
    Indices of all unique channel pairs (i < j).

    Parameters
    ----------
    n_channels : int

    Returns
    -------
    rows, cols : ndarray, shape (n_channels * (n_channels - 1) / 2,)
    """
    return np.triu_indices(n_channels, k=1)



def upper_triangle(conn):
    """
    Flatten connectivity matrices to one value per unique channel pair.

    Parameters
    ----------
    conn : ndarray, shape (n_trials, n_channels, n_channels)

    Returns
    -------
    ndarray, shape (n_trials, n_pairs)
        Values above the diagonal, in the order given by pair_indices.
    """
    rows, cols = pair_indices(conn.shape[1])
    return conn[:, rows, cols]



def mean_over_pairs(conn, channels=None):
    """
    Average connectivity over unique channel pairs, for each trial.

    Parameters
    ----------
    conn : ndarray, shape (n_trials, n_channels, n_channels)
    channels : sequence of int, optional
        Use only pairs among these channel indices (at least two). Default is
        all channels.

    Returns
    -------
    ndarray, shape (n_trials,)
    """
    if channels is not None:
        conn = conn[:, channels][:, :, channels]
    return upper_triangle(conn).mean(axis=1)


def imag_coherence_matrix(z):
    """
    Absolute imaginary part of coherency between all channel pairs, per trial.

    Zero-lag coupling contributes nothing, so instantaneous volume conduction
    alone cannot produce it. The cost is that genuine zero-lag synchrony is
    missed too.

    Parameters
    ----------
    z : ndarray of complex, shape (n_trials, n_channels, n_times)
        Analytic signal of band-passed data.

    Returns
    -------
    ndarray, shape (n_trials, n_channels, n_channels)
        Symmetric matrices with values from 0 to 1 and zeros on the diagonal.
    """
    S = np.einsum("eit,ejt->eij", z, np.conj(z)) / z.shape[-1]
    power = np.real(np.einsum("eii->ei", S))
    ImCoh = abs(np.imag(S)) / np.sqrt(np.einsum("ei,ej->eij", power, power))
    return ImCoh
    