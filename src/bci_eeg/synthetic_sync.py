"""
Synthetic coupled-oscillator "EEG".


Coupling is strong in "rest" and weak in "task" on channels 0-3 only.
"""


import numpy as np




def make_synthetic_sync(n_trials=40, n_channels=6, n_coupled=4, sfreq=160.0,
                        duration=2.0, k_rest=20.0, k_task=2.0,
                        amp_rest=1.0, amp_task=1.0, noise=0.3, f0=10.0,
                        freq_spread=0.5, phase_noise=1.0, mixing=None, seed=0):
    """
    Generate "rest" and "task" trials from noisy Kuramoto oscillators.

    Each channel is the cosine of one oscillator's phase plus white noise. The
    first n_coupled oscillators attract each other's phases; the others run
    independently. The first 0.5 s of simulation is discarded.

    Parameters
    ----------
    n_trials : int
        Number of trials per condition.
    n_channels : int
        Number of channels (one oscillator each).
    n_coupled : int
        Number of coupled channels, starting from channel 0.
    sfreq : float
        Sampling rate in Hz; also sets the simulation step.
    duration : float
        Trial length in seconds.
    k_rest, k_task : float
        Coupling strength in each condition.
    amp_rest, amp_task : float
        Oscillation amplitude in each condition.
    noise : float
        Standard deviation of the white noise, added before mixing.
    f0 : float
        Mean oscillator frequency in Hz.
    freq_spread : float
        Standard deviation of the oscillator frequencies in Hz.
    phase_noise : float
        Strength of the random phase drift.
    mixing : ndarray, shape (n_channels, n_channels), optional
        Source-to-channel matrix mimicking volume conduction. Default is none.
    seed : int
        Random seed.

    Returns
    -------
    X_rest, X_task : ndarray, shape (n_trials, n_channels, n_times)
    """
    n_times = int(round(sfreq * duration))
    n_total = 2 * n_trials
    rng = np.random.default_rng(seed)

    omega = 2 * np.pi * (f0 + freq_spread * rng.standard_normal((n_total, n_channels)))
    theta = rng.uniform(0, 2 * np.pi, size=(n_total, n_channels))
    dt = 1/sfreq
    burn = round(0.5 * sfreq)
    X = np.zeros((n_total, n_channels, n_times))
    y = np.repeat([0, 1], n_trials)
    amp = np.where(y == 0, amp_rest, amp_task)
    K = np.where(y == 0, k_rest, k_task)
    for t in range(burn + n_times):
        coupling = np.zeros_like(theta)
        for i in range(n_coupled):
            total = np.zeros(shape=(n_total,))
            for j in range(n_coupled):
                total += np.sin(theta[:,j] - theta[:,i])
            coupling[:,i] = (K / n_coupled) * total
        
        theta += (omega + coupling) * dt + np.sqrt(dt) * phase_noise * rng.standard_normal((n_total, n_channels))

        if t >= burn:
            X[:, :, t - burn] = amp[:, None] * np.cos(theta)


    white_noise = noise * rng.standard_normal(X.shape)
    X += white_noise

    if mixing is not None:
        X = np.einsum("cs,est->ect",mixing, X)

    return X[y == 0], X[y == 1]