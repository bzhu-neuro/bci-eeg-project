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
    return Pipeline([('csp',CSP(n_components=n_components, reg=reg)),('lda',LinearDiscriminantAnalysis())])

def make_bandpower_lda(sfreq=160.0, bands=((8, 12), (13, 30))):
    return Pipeline([('bp',BandPower(sfreq=sfreq, bands=bands)),('scale', StandardScaler()),('lda',LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])

def evaluate_within_subject(X, y, pipeline, n_splits=5, n_repeats=5, seed=0):
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return cross_val_score(clone(pipeline), X=X, y=y, cv=cv, scoring="accuracy")

def evaluate_loso(subject_data, pipeline):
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
    return (int(binom.isf(alpha, n_trials, 1/n_classes)) + 1)/n_trials

def permutation_pvalue(X, y, pipeline, n_permutations=200, n_splits=5, seed=0):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    score, _, pvalue = permutation_test_score(clone(pipeline), X=X, y=y, cv=cv, n_permutations=n_permutations, scoring="accuracy", random_state=seed)
    return score, pvalue