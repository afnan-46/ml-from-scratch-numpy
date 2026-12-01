"""k-means clustering (Lloyd's algorithm with k-means++ start) in pure NumPy.

Idea: alternate two steps that can only lower the total squared distance
(inertia): (1) give each point to its nearest centre, (2) move each centre to
the mean of its points. Stop when nothing changes.
"""
import numpy as np


def _sq_dist(X, C):
    """Squared Euclidean distance between every row of X and every row of C."""
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


class KMeans:
    """
    Parameters
    ----------
    n_clusters : int
    n_init : int
        Run this many times from different starts; keep the lowest inertia.
    max_iter : int
    tol : float
        Stop when centres move less than this.
    random_state : int or None
    """

    def __init__(self, n_clusters=3, n_init=10, max_iter=300, tol=1e-6, random_state=None):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _init_pp(self, X, rng):
        """k-means++: pick each new centre with probability ∝ D(x)^2."""
        centers = [X[rng.integers(len(X))]]
        for _ in range(1, self.n_clusters):
            d2 = _sq_dist(X, np.array(centers)).min(axis=1)
            centers.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        return np.array(centers)

    def _run(self, X, rng):
        C = self._init_pp(X, rng)
        history = [C.copy()]
        for it in range(self.max_iter):
            labels = _sq_dist(X, C).argmin(axis=1)              # assignment step
            new_C = np.array([X[labels == k].mean(axis=0) if np.any(labels == k) else C[k]
                              for k in range(self.n_clusters)])  # update step
            shift = np.abs(new_C - C).max()
            C = new_C
            history.append(C.copy())
            if shift < self.tol:
                break
        labels = _sq_dist(X, C).argmin(axis=1)
        inertia = ((X - C[labels]) ** 2).sum()
        return C, labels, inertia, it + 1, history

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            run = self._run(X, rng)
            if best is None or run[2] < best[2]:
                best = run
        (self.cluster_centers_, self.labels_, self.inertia_,
         self.n_iter_, self.history_) = best
        return self

    def predict(self, X):
        return _sq_dist(np.asarray(X, dtype=float), self.cluster_centers_).argmin(axis=1)

    def fit_predict(self, X):
        return self.fit(X).labels_
