import numpy as np
from bci_eeg.classification import evaluate_within_subject, make_csp_lda
from bci_eeg.features import bandpass
from bci_eeg.synthetic import make_synthetic_mi


# Pure noise must score about 50%
def test_shuffled_labels_give_chance_accuracy():
    X, y = make_synthetic_mi(n_trials=80, erd_depth=0.8, seed=0)
    X = bandpass(X, 160.0, 8.0, 30.0)
    rng = np.random.default_rng(0)
    means = [evaluate_within_subject(X=X, y=rng.permutation(y), pipeline=make_csp_lda(), n_repeats=1).mean()
             for _ in range(5)]
    assert 0.4 < np.mean(means) < 0.6


# Fit CSP on all data, cross-validate only the LDA and it score well above 50% on the same shuffled labels
def test_shuffled_labels_cross_validation_lda():
    X, y = make_synthetic_mi(n_trials=80, erd_depth=0.8, seed=0)
    X = bandpass(X, 160.0, 8.0, 30.0)
    rng = np.random.default_rng(0)
    means = []
    for _ in range(5):
        y_shuf = rng.permutation(y)
        pipe = make_csp_lda()
        feats = pipe.named_steps["csp"].fit(X, y_shuf).transform(X)  # CSP sees every trial (the leak)
        means.append(evaluate_within_subject(X=feats, y=y_shuf, pipeline=pipe.named_steps["lda"],
                                             n_repeats=1).mean())
    assert np.mean(means) > 0.58
