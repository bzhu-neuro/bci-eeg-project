import numpy as np
from sklearn.base import clone
from bci_eeg.features import BandPower, bandpass

SFREQ = 160.0

def _amp(x, freq, duration):
    """Amplitude at one exact FFT bin."""
    return np.abs(np.fft.rfft(x, axis=-1)[..., int(round(freq * duration))])

def test_bandpass_keeps_in_band_and_removes_out_of_band():
    duration = 5.0
    t = np.arange(int(SFREQ * duration)) / SFREQ
    x = np.zeros((1, 1, t.size))
    for f in (2.0, 15.0, 50.0):
        x[0, 0] += np.sin(2 * np.pi * f * t)
    y = bandpass(x, SFREQ, 8.0, 30.0)
    assert y.shape == x.shape
    before = {f: _amp(x, f, duration)[0, 0] for f in (2.0, 15.0, 50.0)}
    after = {f: _amp(y, f, duration)[0, 0] for f in (2.0, 15.0, 50.0)}
    assert after[15.0] / before[15.0] > 0.9           # in band: kept
    assert after[2.0] / before[2.0] < 0.05            # below band: removed
    assert after[50.0] / before[50.0] < 0.05          # above band: removed

def test_bandpower_output_shape():
    X = np.random.default_rng(0).standard_normal((5, 3, 480))
    out = BandPower(sfreq=SFREQ, bands=((8, 12), (13, 30))).transform(X)
    assert out.shape == (5, 6)
    assert np.all(np.isfinite(out))

def test_bandpower_is_band_major_and_channel_specific():
    rng = np.random.default_rng(0)
    t = np.arange(480) / SFREQ
    X = 0.01 * rng.standard_normal((4, 2, 480))
    X[:, 0] += np.sin(2 * np.pi * 10 * t)             # 10 Hz (band 1) on channel 0
    X[:, 1] += np.sin(2 * np.pi * 20 * t)             # 20 Hz (band 2) on channel 1
    f = BandPower(sfreq=SFREQ, bands=((8, 12), (13, 30))).transform(X)
    # columns: [band1 ch0, band1 ch1, band2 ch0, band2 ch1]
    assert np.all(f[:, 0] > f[:, 1] + 3)
    assert np.all(f[:, 3] > f[:, 2] + 3)

def test_bandpower_grows_with_amplitude():
    t = np.arange(480) / SFREQ
    weak = (0.5 * np.sin(2 * np.pi * 10 * t))[None, None, :]
    strong = (2.0 * np.sin(2 * np.pi * 10 * t))[None, None, :]
    bp = BandPower(sfreq=SFREQ, bands=((8, 12),))
    assert bp.transform(strong)[0, 0] > bp.transform(weak)[0, 0]

def test_bandpower_works_with_sklearn_clone():
    bp = BandPower(sfreq=200.0, bands=((4, 8),))
    c = clone(bp)
    assert c.sfreq == 200.0 and c.bands == ((4, 8),)