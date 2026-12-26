import numpy as np
from bci_eeg.features import bandpass
from bci_eeg.phase_sync import (analytic_signal, crop_window,
                                    imag_coherence_matrix, pair_indices, plv_matrix)
from bci_eeg.synthetic_sync import make_synthetic_sync


SFREQ = 160.0




def _pair_with_lag(lag, n_trials=3):
    t = np.arange(0, 2, 1 / SFREQ)
    z1 = np.exp(1j * 2 * np.pi * 10 * t)
    z2 = z1 * np.exp(1j * lag)
    return np.tile(np.stack([z1, z2])[None], (n_trials, 1, 1))




def test_imag_coherence_equals_abs_sin_of_the_phase_lag():
    for lag, expected in [(0.0, 0.0), (np.pi / 6, 0.5), (np.pi / 2, 1.0), (np.pi, 0.0)]:
        ic = imag_coherence_matrix(_pair_with_lag(lag))
        assert np.isclose(ic[0, 0, 1], expected, atol=1e-9), lag




def test_imag_coherence_basic_properties():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((4, 5, 300)) + 1j * rng.standard_normal((4, 5, 300))
    ic = imag_coherence_matrix(z)
    assert ic.shape == (4, 5, 5)
    assert np.allclose(ic, np.swapaxes(ic, 1, 2))
    assert np.allclose(np.diagonal(ic, axis1=1, axis2=2), 0.0)
    assert np.all((ic >= 0) & (ic <= 1 + 1e-12))




def test_imag_coherence_ignores_channel_amplitude():
    z = _pair_with_lag(np.pi / 3)
    z_scaled = z.copy()
    z_scaled[:, 1] *= 7.0
    assert np.allclose(imag_coherence_matrix(z), imag_coherence_matrix(z_scaled))




def test_volume_conduction_inflates_plv_but_not_imag_coherence():
    """Independent sources; every channel sees source 0 (instantaneous mixing).
    PLV reports huge 'synchrony' that is purely volume conduction."""
    n = 6
    M = np.zeros((n, n))
    M[:, 0] = 1.0
    for i in range(1, n):
        M[i, i] = 0.3
    X, _ = make_synthetic_sync(n_coupled=1, k_rest=0.0, k_task=0.0, seed=2,
                               mixing=M, noise=0.1, duration=5.0)
    z = crop_window(analytic_signal(bandpass(X, SFREQ, 8.0, 12.0)), SFREQ, 0.0, 0.5, 4.5)
    rows, cols = pair_indices(n)
    plv = plv_matrix(z)[:, rows, cols].mean()
    ic = imag_coherence_matrix(z)[:, rows, cols].mean()
    assert plv > 0.9
    assert ic < 0.2




def test_imag_coherence_can_RISE_when_true_coupling_FALLS():
    """Strongly coupled oscillators lock with nearly zero lag, which the
    imaginary part cannot see. A 'weaker' coupling leaves some lag -> larger
    ImCoh. The two measures answer different questions; know which you ask."""
    Xr, Xt = make_synthetic_sync(seed=1, k_rest=20.0, k_task=2.0)
    def prep(X):
        return crop_window(analytic_signal(bandpass(X, SFREQ, 8.0, 12.0)), SFREQ, 0.0, 0.5, 1.5)
    zr, zt = prep(Xr), prep(Xt)
    assert plv_matrix(zr)[:, 0, 1].mean() > plv_matrix(zt)[:, 0, 1].mean() + 0.2
    assert imag_coherence_matrix(zt)[:, 0, 1].mean() > imag_coherence_matrix(zr)[:, 0, 1].mean() + 0.1
