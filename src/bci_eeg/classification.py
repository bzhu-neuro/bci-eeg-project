"""
Pipelines and honest evaluation.
"""


import numpy as np
from scipy.stats import binom
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score, permutation_test_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


from bci_eeg.csp import CSP
from bci_eeg.features import BandPower




def make_csp_lda(n_components=4, reg=1e-3):
    """
    Build an unfitted CSP + LDA pipeline.

    Parameters
    ----------
    n_components : int
        Number of CSP filters to keep (must be even).
    reg : float
        CSP covariance shrinkage, between 0 and 1.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps "csp" and "lda". Expects X of shape (n_trials, n_channels, n_times).
    """
    return Pipeline([('csp',CSP(n_components=n_components, reg=reg)),('lda',LinearDiscriminantAnalysis())])

def make_bandpower_lda(sfreq=160.0, bands=((8, 12), (13, 30))):
    """
    Build an unfitted log band-power + LDA pipeline.

    Features are standardized, then classified by LDA with automatic
    covariance shrinkage.

    Parameters
    ----------
    sfreq : float
        Sampling rate in Hz.
    bands : sequence of (low, high)
        Frequency bands in Hz.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps "bp", "scale" and "lda". Expects X of shape
        (n_trials, n_channels, n_times).
    """
    return Pipeline([('bp',BandPower(sfreq=sfreq, bands=bands)),('scale', StandardScaler()),('lda',LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])

def evaluate_within_subject(X, y, pipeline, n_splits=5, n_repeats=5, seed=0):
    """
    Score a pipeline on one subject with repeated stratified k-fold CV.

    The pipeline is cloned and refit on each training fold, so the test fold
    never influences CSP, scaling or LDA. The pipeline passed in is not modified.

    Parameters
    ----------
    X : ndarray, shape (n_trials, n_channels, n_times)
    y : ndarray, shape (n_trials,)
        Class labels.
    pipeline : sklearn estimator
    n_splits, n_repeats : int
        Folds per repeat, and number of repeats.
    seed : int
        Seed for the fold assignment.

    Returns
    -------
    ndarray, shape (n_splits * n_repeats,)
        Accuracy on each test fold.
    """
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return cross_val_score(clone(pipeline), X=X, y=y, cv=cv, scoring="accuracy")

def evaluate_loso(subject_data, pipeline):
    """
    Leave-one-subject-out evaluation.

    For each subject, fit a fresh clone of the pipeline on all the other
    subjects' trials and score it on the held-out subject.

    Parameters
    ----------
    subject_data : sequence of (X, y)
        One pair per subject (at least two). X has shape
        (n_trials, n_channels, n_times); channels and times must match
        across subjects.
    pipeline : sklearn estimator

    Returns
    -------
    ndarray, shape (n_subjects,)
        Accuracy on each held-out subject, in input order.
    """
    accs = []

    for held_out in range(len(subject_data)):
        X_train = []
        y_train = []
        for i in range(len(subject_data)):
            if i != held_out:
                X_train.append(subject_data[i][0])
                y_train.append(subject_data[i][1])

        X_test, y_test = subject_data[held_out]
        X_train = np.concatenate(X_train, axis=0)
        y_train = np.concatenate(y_train, axis=0)
        model = clone(pipeline).fit(X_train, y_train)
        accs.append(model.score(X_test, y_test))

    return np.array(accs)
        

def binomial_chance_threshold(n_trials, alpha=0.05, n_classes=2):
    """
    Smallest accuracy that is significantly above chance (one-sided binomial test).

    Assumes independent trials and equally likely classes.

    Parameters
    ----------
    n_trials : int
        Number of test trials.
    alpha : float
        Significance level.
    n_classes : int
        Number of classes; chance is 1 / n_classes.

    Returns
    -------
    float
        k / n_trials for the smallest k with P(correct >= k) <= alpha.
    """
    return (int(binom.isf(alpha, n_trials, 1/n_classes)) + 1)/n_trials

def permutation_pvalue(X, y, pipeline, n_permutations=200, n_splits=5, seed=0):
    """
    Permutation test of cross-validated accuracy.

    Repeats the cross-validation with shuffled labels to see how often chance
    alone does at least as well as the real labels.

    Parameters
    ----------
    X : ndarray, shape (n_trials, n_channels, n_times)
    y : ndarray, shape (n_trials,)
    pipeline : sklearn estimator
    n_permutations : int
        Number of label shuffles. The smallest possible p-value is
        1 / (n_permutations + 1).
    n_splits : int
        Number of stratified CV folds.
    seed : int
        Seed for the folds and the label shuffles.

    Returns
    -------
    score : float
        Mean CV accuracy with the true labels.
    pvalue : float
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    score, _, pvalue = permutation_test_score(clone(pipeline), X=X, y=y, cv=cv, n_permutations=n_permutations, scoring="accuracy", random_state=seed)
    return score, pvalue