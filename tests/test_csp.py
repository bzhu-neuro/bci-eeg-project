import numpy as np
import pytest
from sklearn.base import clone
from bci_eeg.csp import CSP




def _planted(n_trials=60, n_ch=4, n_t=200, seed=0):
    """Channel 0 is loud in class 0; channel 1 is loud in class 1; rest is noise."""
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], n_trials // 2)
    X = rng.standard_normal((n_trials, n_ch, n_t))
    X[y == 0, 0] *= 3.0
    X[y == 1, 1] *= 3.0
    return X, y




def test_shapes_and_eigenvalue_properties():
    X, y = _planted()
    csp = CSP(n_components=2).fit(X, y)
    assert csp.filters_.shape == (2, 4)
    assert csp.transform(X).shape == (60, 2)
    assert csp.eigenvalues_.shape == (4,)
    assert np.all(np.diff(csp.eigenvalues_) <= 1e-12)           # descending
    assert np.all((csp.eigenvalues_ > -1e-9) & (csp.eigenvalues_ < 1 + 1e-9))




def test_filters_find_the_planted_channels():
    X, y = _planted()
    csp = CSP(n_components=2).fit(X, y)
    # First filter = loudest in class 0 -> mostly channel 0; last = mostly channel 1
    assert np.argmax(np.abs(csp.filters_[0])) == 0
    assert np.argmax(np.abs(csp.filters_[1])) == 1




def test_features_separate_the_classes():
    X, y = _planted()
    F = CSP(n_components=2).fit(X, y).transform(X)
    # feature 0 (class-0-loud filter) should be larger for class 0 trials
    assert F[y == 0, 0].mean() > F[y == 1, 0].mean() + 0.5




def test_features_ignore_overall_scale():
    X, y = _planted()
    csp = CSP(n_components=2).fit(X, y)
    assert np.allclose(csp.transform(X), csp.transform(3.0 * X), atol=1e-8)




def test_input_validation():
    X, y = _planted()
    with pytest.raises(ValueError):
        CSP(n_components=2).fit(X, np.arange(len(y)) % 3)       # 3 classes
    with pytest.raises(ValueError):
        CSP(n_components=3).fit(X, y)                           # odd
    with pytest.raises(ValueError):
        CSP(n_components=6).fit(X, y)                           # more than channels




def test_clone_and_refit_is_independent():
    X, y = _planted()
    a = CSP(n_components=2).fit(X, y)
    b = clone(a).fit(X, y)
    assert np.allclose(np.abs(a.filters_), np.abs(b.filters_))
