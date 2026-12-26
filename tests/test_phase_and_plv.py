import numpy as np
import pytest
from bci_eeg.features import bandpass            # your Phase 2 function
from bci_eeg.phase_sync import (analytic_signal, band_power, crop_window,
                                    mean_over_pairs, pair_indices, plv_matrix,
                                    upper_triangle)


SFREQ = 160.0




def test_analytic_signal_of_a_sine_has_unit_envelope():
    t = np.arange(0, 3, 1 / SFREQ)
    x = np.sin(2 * np.pi * 10 * t)[None, None, :]
    z = analytic_signal(x)
    assert np.iscomplexobj(z) and z.shape == x.shape
    mid = slice(100, 380)                                 # away from the edges
    assert np.allclose(np.abs(z[..., mid]), 1.0, atol=0.02)
    assert np.allclose(z.real, x)




def test_crop_window_picks_the_right_samples():
    X = np.arange(800).reshape(1, 1, 800).astype(float)   # 5 s at 160 Hz
    w = crop_window(X, SFREQ, epoch_tmin=-1.0, tmin=1.0, tmax=2.0)
    assert w.shape == (1, 1, 160)
    assert w[0, 0, 0] == 320                               # (1.0 - (-1.0)) * 160
    assert w[0, 0, -1] == 479




def test_equal_duration_windows_have_equal_sample_counts():
    X = np.zeros((2, 3, 800))
    a = crop_window(X, SFREQ, -1.0, -1.0, 0.0)
    b = crop_window(X, SFREQ, -1.0, 1.0, 2.0)
    assert a.shape == b.shape == (2, 3, 160)




def test_crop_window_works_on_complex_and_rejects_bad_windows():
    Z = np.zeros((1, 1, 800), dtype=complex)
    assert crop_window(Z, SFREQ, -1.0, 0.0, 1.0).dtype == complex
    with pytest.raises(ValueError):
        crop_window(Z, SFREQ, -1.0, 3.5, 4.5)              # runs past the end
    with pytest.raises(ValueError):
        crop_window(Z, SFREQ, -1.0, -2.0, -1.0)            # starts before the epoch




def test_plv_basic_properties():
    rng = np.random.default_rng(0)
    z = np.exp(1j * rng.uniform(0, 2 * np.pi, (5, 4, 300)))
    P = plv_matrix(z)
    assert P.shape == (5, 4, 4)
    assert np.allclose(P, np.swapaxes(P, 1, 2))
    assert np.allclose(np.diagonal(P, axis1=1, axis2=2), 1.0)
    assert np.all((P >= 0) & (P <= 1 + 1e-12))




def test_plv_is_one_for_a_constant_phase_difference():
    t = np.arange(0, 2, 1 / SFREQ)
    z1 = np.exp(1j * 2 * np.pi * 10 * t)
    z2 = z1 * np.exp(1j * np.pi / 3)                       # fixed offset
    z = np.stack([z1, z2])[None]
    assert np.isclose(plv_matrix(z)[0, 0, 1], 1.0)




def test_plv_ignores_amplitude():
    t = np.arange(0, 2, 1 / SFREQ)
    z1 = np.exp(1j * 2 * np.pi * 10 * t)
    z = np.stack([z1, 5.0 * z1])[None]
    assert np.isclose(plv_matrix(z)[0, 0, 1], 1.0)




def test_plv_is_near_zero_for_random_phase_differences():
    rng = np.random.default_rng(1)
    z = np.exp(1j * rng.uniform(0, 2 * np.pi, (50, 2, 2000)))
    assert plv_matrix(z)[:, 0, 1].mean() < 0.1




def test_plv_of_independent_noise_shrinks_with_window_length():
    """Sample-size bias: the SAME independent signals look more 'synchronized'
    in a short window than in a long one. Windows you compare must be equal."""
    rng = np.random.default_rng(0)
    N = rng.standard_normal((200, 2, int(SFREQ * 6)))
    z = analytic_signal(bandpass(N, SFREQ, 8.0, 12.0))
    short = plv_matrix(crop_window(z, SFREQ, 0.0, 1.0, 1.5))[:, 0, 1].mean()
    long_ = plv_matrix(crop_window(z, SFREQ, 0.0, 1.0, 5.0))[:, 0, 1].mean()
    assert short > long_ + 0.2




def test_band_power():
    z = 2.0 * np.exp(1j * np.linspace(0, 20, 400))[None, None, :]
    assert band_power(z).shape == (1, 1)
    assert np.isclose(band_power(z)[0, 0], 4.0)




def test_pair_helpers():
    rows, cols = pair_indices(4)
    assert len(rows) == 6 and np.all(rows < cols)
    conn = np.zeros((2, 4, 4))
    for k, (i, j) in enumerate(zip(rows, cols)):
        conn[:, i, j] = conn[:, j, i] = k + 1               # pair k has value k+1
    ut = upper_triangle(conn)
    assert ut.shape == (2, 6)
    assert np.array_equal(ut[0], np.arange(1, 7))
    # mean over all pairs, and over the subset of channels (0, 1, 2): pairs 01, 02, 12
    assert np.allclose(mean_over_pairs(conn), 3.5)
    values = {(i, j): k + 1 for k, (i, j) in enumerate(zip(rows, cols))}
    expected = np.mean([values[(0, 1)], values[(0, 2)], values[(1, 2)]])
    assert np.allclose(mean_over_pairs(conn, channels=[0, 1, 2]), expected)
