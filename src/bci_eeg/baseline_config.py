"""
Configuration for Phase 2 (baseline classifier). Kept in its own module so
the Phase 1 constants.py is left untouched.
"""


# Sampling rate EEGMMIDB subjects are expected to have. Subjects that differ
# are skipped.
EXPECTED_SFREQ = 160.0


# Motor-region channels (10-10 names). Using all 64 channels with ~45 trials
# invites overfitting, so start with this subset. Channels not present in a
# recording are ignored; check raw.ch_names to verify the names match.
MOTOR_CHANNELS = [
    "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
]


# Broad band for CSP (covers mu and beta), applied to the continuous raw data.
CSP_BAND = (8.0, 30.0)
BANDS = ((8, 12), (13, 30))


# Time window (seconds after cue onset) used to compute features.
CLASSIFY_WINDOW = (0.5, 3.5)


CSP_COMPONENTS = 4
MIN_TRIALS = 30


# First subjects to analyze. Increase gradually.
SUBJECTS = list(range(1, 11))


