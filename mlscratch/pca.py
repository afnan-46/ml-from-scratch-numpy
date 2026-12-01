"""Principal Component Analysis in pure NumPy.

Idea: centre the data, then find the directions along which it varies most.
Those directions are the eigenvectors of the covariance matrix; we get them
stably from the SVD of the centred data.
"""
import numpy as np


class PCA:
    """
    Parameters
    ----------
    n_components : int or None
        Number of components to keep (None = all).
    """

    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        # Xc = U S Vt ; rows of Vt are the principal directions
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        # fix sign so results are deterministic: largest |value| in each component is positive
        signs = np.sign(Vt[np.arange(len(Vt)), np.abs(Vt).argmax(axis=1)])
        Vt *= signs[:, None]
        k = self.n_components or Vt.shape[0]
        var = S ** 2 / (n - 1)                       # eigenvalues of the covariance matrix
        self.components_ = Vt[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = var[:k] / var.sum()
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_
