def filter_raw(raw, low_hz, high_hz):
    """
    Band-pass filter a copy of a recording.

    Parameters
    ----------
    raw : mne.io.Raw
        Recording with data preloaded; not modified.
    low_hz, high_hz : float
        Cutoff frequencies in Hz.

    Returns
    -------
    mne.io.Raw
        The filtered copy.
    """
    return raw.copy().filter(l_freq=low_hz, h_freq=high_hz)

