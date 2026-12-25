import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
from bci_eeg.synthetic_sync import make_synthetic_sync

SFREQ = 160.0




def _hand_plv(X, i, j):
    """PLV of channels i, j computed here from scratch (independent of YOUR Step 2 code)."""
    sos = butter(4, [8, 12], btype="bandpass", fs=SFREQ, output="sos")
    z = hilbert(sosfiltfilt(sos, X, axis=-1), axis=-1)[:, :, 80:240]   # interior 1 s
    return np.abs(np.mean(np.exp(1j * (np.angle(z[:, i]) - np.angle(z[:, j]))), axis=1)).mean()




def test_shapes():
    Xr, Xt = make_synthetic_sync(n_trials=40, n_channels=6, sfreq=160.0, duration=2.0)
    assert Xr.shape == Xt.shape == (40, 6, 320)




def test_reproducible_by_seed():
    a1, b1 = make_synthetic_sync(seed=3)
    a2, b2 = make_synthetic_sync(seed=3)
    a3, _ = make_synthetic_sync(seed=4)
    assert np.array_equal(a1, a2) and np.array_equal(b1, b2)
    assert not np.array_equal(a1, a3)




def test_coupling_locks_the_coupled_channels_only():
    Xr, Xt = make_synthetic_sync(seed=1, k_rest=20.0, k_task=2.0)
    # coupled pair (0, 1): strong coupling in "rest", weak in "task"
    assert _hand_plv(Xr, 0, 1) > 0.9
    assert _hand_plv(Xr, 0, 1) - _hand_plv(Xt, 0, 1) > 0.15
    # uncoupled pair (4, 5): no systematic change between conditions
    assert abs(_hand_plv(Xr, 4, 5) - _hand_plv(Xt, 4, 5)) < 0.15




def test_mixing_is_applied_after_generation():
    X0, _ = make_synthetic_sync(seed=4)
    X2, _ = make_synthetic_sync(seed=4, mixing=2 * np.eye(6))
    assert np.allclose(X2, 2 * X0)




def test_amplitude_lowers_signal_power():
    sos = butter(4, [8, 12], btype="bandpass", fs=SFREQ, output="sos")
    Xa, Xb = make_synthetic_sync(amp_rest=1.0, amp_task=0.1, seed=0)
    pa = np.var(sosfiltfilt(sos, Xa, axis=-1)[:, 0])
    pb = np.var(sosfiltfilt(sos, Xb, axis=-1)[:, 0])
    assert pb < 0.1 * pa
