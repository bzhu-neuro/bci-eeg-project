"""
Band-pass filter and band-power features.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
import scipy.signal

def bandpass(X, sfreq, low, high, order=4):
    sos = scipy.signal.butter(N=order, Wn=[low,high], btype="bandpass", fs=sfreq, output="sos")
    return scipy.signal.sosfiltfilt(sos, X, axis=-1)

class BandPower(BaseEstimator, TransformerMixin):
    def __init__(self, sfreq=160.0, bands=((8, 12), (13, 30))):
        self.sfreq = sfreq
        self.bands = bands


    def fit(self, X, y=None):
        return self


    def transform(self, X):
        X_array = np.asarray(X,dtype=float)
        n_times = X_array.shape[-1]
        nperseg = min(n_times, int(self.sfreq))
        freqs, psd =  scipy.signal.welch(X_array, fs=self.sfreq, nperseg=nperseg, axis=-1)
        feats = []
        for low, high in self.bands:
            mask = ( low <= freqs) & (freqs <= high)
            feats.append(np.log(psd[..., mask].mean(axis=-1)))
        return np.concatenate(feats, axis=1) 