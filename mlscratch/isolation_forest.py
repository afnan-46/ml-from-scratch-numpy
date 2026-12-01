"""Isolation Forest (Liu, Ting & Zhou, 2008) in pure NumPy.

Idea: cut the data with random splits. Outliers are few and different, so a
random cut separates them from everything else after only a few cuts. A short
average path length over many random trees means "anomaly".
"""
import numpy as np

EULER_GAMMA = 0.5772156649015329


def c(n):
    """Average path length of an unsuccessful search in a binary search tree of n points.

    Used to normalise path lengths and to estimate the depth below a leaf that
    still holds more than one point.
    """
    n = np.asarray(n, dtype=float)
    out = np.zeros_like(n)
    big = n > 2
    out[big] = 2 * (np.log(n[big] - 1) + EULER_GAMMA) - 2 * (n[big] - 1) / n[big]
    out[n == 2] = 1.0
    return out


class _ITree:
    def __init__(self, X, height_limit, rng):
        self.rng = rng
        self.limit = height_limit
        self.root = self._build(X, 0)

    def _build(self, X, h):
        n = len(X)
        if h >= self.limit or n <= 1:
            return ("leaf", n)
        lo, hi = X.min(axis=0), X.max(axis=0)
        usable = np.flatnonzero(hi > lo)
        if usable.size == 0:          # all points identical
            return ("leaf", n)
        f = self.rng.choice(usable)
        t = self.rng.uniform(lo[f], hi[f])
        left = X[:, f] < t
        return ("node", f, t, self._build(X[left], h + 1), self._build(X[~left], h + 1))

    def path_length(self, x):
        node, h = self.root, 0
        while node[0] == "node":
            _, f, t, l, r = node
            node = l if x[f] < t else r
            h += 1
        return h + c(node[1])


class IsolationForest:
    """
    Parameters
    ----------
    n_estimators : int
        Number of random trees.
    max_samples : int
        Sub-sample size per tree (the paper uses 256).
    contamination : float
        Fraction of points to label as outliers (-1).
    random_state : int or None
    """

    def __init__(self, n_estimators=100, max_samples=256, contamination=0.1, random_state=None):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        self.psi_ = min(self.max_samples, len(X))
        limit = int(np.ceil(np.log2(max(self.psi_, 2))))
        self.trees_ = [_ITree(X[rng.choice(len(X), self.psi_, replace=False)], limit, rng)
                       for _ in range(self.n_estimators)]
        scores = self.score_samples(X)
        self.threshold_ = np.quantile(scores, 1 - self.contamination)
        return self

    def score_samples(self, X):
        """Anomaly score s(x) = 2^(-E[h(x)] / c(psi)). Near 1 = anomaly, below 0.5 = normal."""
        X = np.asarray(X, dtype=float)
        mean_h = np.array([np.mean([t.path_length(x) for t in self.trees_]) for x in X])
        return 2.0 ** (-mean_h / c(self.psi_))

    def predict(self, X):
        return np.where(self.score_samples(X) > self.threshold_, -1, 1)

    def fit_predict(self, X):
        return self.fit(X).predict(X)
