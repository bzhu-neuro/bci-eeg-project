"""
Common Spatial Patterns, from scratch.
"""


import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin




class CSP(BaseEstimator, TransformerMixin):
    """
    Common Spatial Patterns feature extractor for two classes.

    Finds spatial filters whose output variance is high for one class and low
    for the other. Input should already be band-pass filtered.

    Parameters
    ----------
    n_components : int
        Number of filters to keep (must be even): half from each end of the
        eigenvalue spectrum.
    reg : float
        Shrinkage of the composite covariance toward a scaled identity,
        between 0 (none) and 1.

    Attributes
    ----------
    classes_ : ndarray, shape (2,)
        Sorted class labels.
    eigenvalues_ : ndarray, shape (n_channels,)
        All eigenvalues, descending. Large values favor classes_[0], small
        values favor classes_[1].
    filters_ : ndarray, shape (n_components, n_channels)
        Selected spatial filters, one per row.
    patterns_ : ndarray, shape (n_components, n_channels)
        Matching spatial patterns, one per row, for topographic plots.
    """

    def __init__(self, n_components=4, reg=1e-3):
        """Store the hyperparameters; see the class docstring."""
        self.n_components = n_components
        self.reg = reg


    def _trial_covs(self, X):
        """
        Compute the trace-normalized spatial covariance of each trial.

        Dividing by the trace removes differences in overall power between trials.

        Parameters
        ----------
        X : ndarray, shape (n_trials, n_channels, n_times)

        Returns
        -------
        ndarray, shape (n_trials, n_channels, n_channels)
        """
        covs = np.empty((X.shape[0], X.shape[1], X.shape[1]))
        for i, trial in enumerate(X):
            c = trial @ trial.T
            covs[i] = c / np.trace(c)
        return covs


    def fit(self, X, y):
        """
        Learn the spatial filters from labeled trials.

        Parameters
        ----------
        X : array-like, shape (n_trials, n_channels, n_times)
        y : array-like, shape (n_trials,)
            Labels with exactly two classes.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If y does not have two classes, or n_components is odd or larger
            than the number of channels.
        """
        X = np.asarray(X, dtype = float)
        y = np.asarray(y)

        classes = np.unique(y)

        if len(classes) != 2:
            raise ValueError("Expected 2 unique classes")
        if self.n_components % 2 == 1:
            raise ValueError("Expected even components")
        if self.n_components > X.shape[1]:
            raise ValueError("Expected more components than channels")
 
        X = X - X.mean(axis=2, keepdims=True)  # remove per-trial channel means
        c1 = self._trial_covs(X[y == classes[0]]).mean(axis=0)
        c2 = self._trial_covs(X[y == classes[1]]).mean(axis=0)
 
        composite = c1 + c2
        # Small ridge (shrinkage toward identity) keeps the problem well
        # conditioned when trials are few and channels are many.
        composite = (1 - self.reg) * composite + self.reg * np.trace(composite)/X.shape[1] * np.eye(X.shape[1])

        lambdas, eigvecs = eigh(c1, composite)

        idx = np.argsort(lambdas)[::-1]

        lambdas = lambdas[idx]
        eigvecs = eigvecs[:, idx]
        
        half = self.n_components // 2
        keep = np.r_[0:half, X.shape[1] - half: X.shape[1]] 

        self.classes_ = classes
        self.eigenvalues_ = lambdas
        self.filters_ = eigvecs[:,keep].T


        # Spatial patterns (what each filter "looks like" on the scalp) are
        # the columns of the inverse of the full filter matrix; handy for
        # topographic plots in later phases.
        self.patterns_ = np.linalg.pinv(eigvecs.T)[:, keep].T
        return self




    def transform(self, X):
        """
        Convert trials to log-variance CSP features.

        Parameters
        ----------
        X : array-like, shape (n_trials, n_channels, n_times)

        Returns
        -------
        ndarray, shape (n_trials, n_components)
            Log of each component's share of the trial's total filtered variance.
        """
        X = np.asarray(X, dtype = float)
        X = X - X.mean(axis=2, keepdims=True)  # remove per-trial channel means
        sum_filtered_var = np.einsum('kc,nct->nkt',self.filters_,X).var(axis=2)
        return np.log(sum_filtered_var/sum_filtered_var.sum(axis=1, keepdims = True))