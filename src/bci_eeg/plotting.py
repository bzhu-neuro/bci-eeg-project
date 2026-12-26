import matplotlib.pyplot as plt
from bci_eeg.erds_analysis import compute_erds_power

def plot_erds_grid(epochs, channels, save_path, conditions=("left", "right")):
    """
    Plot a condition x channel grid of ERD/ERS maps and save it.

    With the defaults and channels C3 and C4, this is the classic 2x2 grid
    used to visually check for the contralateral pattern.

    Parameters
    ----------
    epochs : mne.Epochs
        Epochs containing every name in conditions.
    channels : list of str
        Channels to plot, one per column (at least two).
    save_path : str or path-like
        Where to save the figure. The folder must already exist.
    conditions : sequence of str
        Conditions to plot, one per row (at least two).

    Returns
    -------
    None
    """
    fig, ax = plt.subplots(nrows=len(conditions), ncols=len(channels), figsize=(5*len(channels), 4*len(conditions)), sharex=True, sharey=True)

    for row, condition in enumerate(conditions):
        condition_epoch = epochs[condition]
        for column, channel in enumerate(channels):
            axis = ax[row, column]
            power = compute_erds_power(condition_epoch, channel)
            power.plot([0], axes = axis, show=False, mode=None, colorbar=(column == len(channels)-1))
            axis.set_title(condition + " imagery -- " + channel)
            axis.set_xlabel("Time (s)")
            axis.set_ylabel("Frequency (Hz)")

    fig.savefig(save_path, dpi=140)
            