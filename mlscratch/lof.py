"""Local Outlier Factor (Breunig et al., 2000) in pure NumPy.

Idea: compare how crowded a point's neighbourhood is with how crowded its
neighbours' neighbourhoods are. A point in a much emptier area than its
neighbours gets LOF >> 1 and is an outlier, even if the dataset has clusters
of very different densities.
"""
import numpy as np


class LocalOutlierFactor:
    """
    Parameters
    ----------
    n_neighbors : int
        k, the neighbourhood size.
    contamination : float
        Fraction of points to label as outliers (-1).
    """

    def __init__(self, n_neighbors=20, contamination=0.1):
        self.n_neighbors = n_neighbors
        self.contamination = contamination

    def fit_predict(self, X):
        X = np.asarray(X, dtype=float)
        n, k = len(X), self.n_neighbors
        D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
        np.fill_diagonal(D, np.inf)                       # a point is not its own neighbour
        nn = np.argsort(D, axis=1, kind="stable")[:, :k]  # k nearest neighbours
        k_dist = D[np.arange(n), nn[:, -1]]               # distance to the k-th neighbour

        # reach-dist_k(p, o) = max(k-distance(o), d(p, o))  -> smooths noise for close points
        reach = np.maximum(k_dist[nn], D[np.arange(n)[:, None], nn])
        lrd = 1.0 / (reach.mean(axis=1) + 1e-12)          # local reachability density
        lof = lrd[nn].mean(axis=1) / lrd                  # neighbours' density / own density

        self.negative_outlier_factor_ = -lof
        self.lof_ = lof
        threshold = np.quantile(lof, 1 - self.contamination)
        self.labels_ = np.where(lof > threshold, -1, 1)
        return self.labels_
