import numpy as np
from scipy.stats import binom
from sklearn.pipeline import Pipeline
from bci_eeg.classification import (binomial_chance_threshold, evaluate_loso,
                                        evaluate_within_subject, make_bandpower_lda,
                                        make_csp_lda, permutation_pvalue)
from bci_eeg.features import bandpass
from bci_eeg.synthetic import make_synthetic_mi


SFREQ = 160.0




def _data(n_trials=60, seed=0, erd_depth=0.8, mixing=None):
    X, y = make_synthetic_mi(n_trials=n_trials, erd_depth=erd_depth, seed=seed, mixing=mixing)
    return bandpass(X, SFREQ, 8.0, 30.0), y




def test_pipelines_have_expected_steps():
    p = make_csp_lda()
    assert isinstance(p, Pipeline) and list(p.named_steps) == ["csp", "lda"]
    q = make_bandpower_lda()
    assert isinstance(q, Pipeline) and list(q.named_steps) == ["bp", "scale", "lda"]




def test_within_subject_returns_one_score_per_fold_and_learns():
    X, y = _data()
    scores = evaluate_within_subject(X, y, make_csp_lda(), n_splits=5, n_repeats=2)
    assert scores.shape == (10,)
    assert np.all((scores >= 0) & (scores <= 1))
    assert scores.mean() > 0.85




def test_bandpower_pipeline_also_learns():
    X, y = _data()
    assert evaluate_within_subject(X, y, make_bandpower_lda(SFREQ), n_repeats=2).mean() > 0.85




def test_within_subject_does_not_modify_the_pipeline_you_pass_in():
    X, y = _data()
    p = make_csp_lda()
    evaluate_within_subject(X, y, p, n_repeats=1)
    assert not hasattr(p.named_steps["csp"], "filters_")          # still unfitted




def test_loso_one_accuracy_per_subject():
    data = [_data(n_trials=40, seed=s, mixing=np.eye(8)) for s in range(4)]
    accs = evaluate_loso(data, make_csp_lda())
    assert accs.shape == (4,)
    assert accs.mean() > 0.8                                      # same mixing: transfer works




def test_binomial_threshold_matches_brute_force():
    n = 45
    thr = binomial_chance_threshold(n, alpha=0.05)
    k = int(round(thr * n))
    assert binom.sf(k - 1, n, 0.5) <= 0.05                        # P(X >= k) <= alpha
    assert binom.sf(k - 2, n, 0.5) > 0.05                         # one fewer is not enough
    assert 0.55 < thr < 0.70




def test_threshold_shrinks_toward_chance_with_more_trials():
    assert binomial_chance_threshold(400) < binomial_chance_threshold(40)




def test_permutation_test_separates_signal_from_noise():
    X, y = _data(n_trials=60)
    _, p_signal = permutation_pvalue(X, y, make_csp_lda(), n_permutations=30)
    rng = np.random.default_rng(0)
    _, p_noise = permutation_pvalue(X, rng.permutation(y), make_csp_lda(), n_permutations=30)
    assert p_signal < 0.1
    assert p_noise > p_signal
