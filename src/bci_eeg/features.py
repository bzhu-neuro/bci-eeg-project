"""
Band-pass filter and band-power features.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
import scipy.signal

def bandpass(X, sfreq, low, high, order=4):
    """
    Zero-phase Butterworth band-pass filter along the last axis.

    Parameters
    ----------
    X : ndarray, shape (..., n_times)
    sfreq : float
        Sampling rate in Hz.
    low, high : float
        Cutoff frequencies in Hz.
    order : int
        Butterworth design order. Filtering runs forward and backward, which
        cancels the phase shift and doubles the effective attenuation.

    Returns
    -------
    ndarray, same shape as X
    """
    sos = scipy.signal.butter(N=order, Wn=[low,high], btype="bandpass", fs=sfreq, output="sos")
    return scipy.signal.sosfiltfilt(sos, X, axis=-1)

class BandPower(BaseEstimator, TransformerMixin):
    """
    Log band-power features from Welch's power spectral density.

    Parameters
    ----------
    sfreq : float
        Sampling rate in Hz.
    bands : sequence of (low, high)
        Frequency bands in Hz, both edges included.
    """

    def __init__(self, sfreq=160.0, bands=((8, 12), (13, 30))):
        """Store the hyperparameters; see the class docstring."""
        self.sfreq = sfreq
        self.bands = bands


    def fit(self, X, y=None):
        """Do nothing and return self; there is nothing to learn from the data."""
        return self


    def transform(self, X):
        """
        Compute the log mean power of every channel in every band.

        Parameters
        ----------
        X : array-like, shape (n_trials, n_channels, n_times)

        Returns
        -------
        ndarray, shape (n_trials, n_channels * n_bands)
            All channels for the first band, then all channels for the next, etc.
        """
        X_array = np.asarray(X,dtype=float)
        n_times = X_array.shape[-1]
        nperseg = min(n_times, int(self.sfreq))
        freqs, psd =  scipy.signal.welch(X_array, fs=self.sfreq, nperseg=nperseg, axis=-1)
        feats = []
        for low, high in self.bands:
            mask = ( low <= freqs) & (freqs <= high)
            feats.append(np.log(psd[..., mask].mean(axis=-1)))
        return np.concatenate(feats, axis=1) 