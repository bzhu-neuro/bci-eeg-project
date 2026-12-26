from bci_eeg.constants import ERDS_FREQ_MIN, ERDS_FREQ_MAX, ERDS_FREQ_STEP, BASELINE_WINDOW
import numpy as np

def compute_erds_power(epochs, channel_name, baselines = BASELINE_WINDOW):
    """
    Compute a baseline-corrected (relative change) time-frequency power map
    for a single channel, across the mu/beta range.

    Parameters
    ----------
    epochs : mne.Epochs
        Epochs of one condition; not modified.
    channel_name : str
        Channel to analyze, e.g. "C3".
    baselines : tuple of (float, float)
        Baseline window in seconds relative to the cue.

    Returns
    -------
    mne.time_frequency.AverageTFR
        Trial-averaged power as a fractional change from baseline: -0.5 is a
        50% drop (ERD), positive values are an increase (ERS).
    """
    freqs = np.arange(ERDS_FREQ_MIN, ERDS_FREQ_MAX, ERDS_FREQ_STEP)
    n_cycles = freqs / 2.0
    epochs_picked = epochs.copy().pick(channel_name)
    power = epochs_picked.compute_tfr(
        method="multitaper", 
        freqs=freqs, 
        n_cycles=n_cycles, 
        return_itc=False,
        average=True,
        decim=2,
        use_fft = True
    )
    power.apply_baseline(baseline=baselines, mode='percent')
    return power
