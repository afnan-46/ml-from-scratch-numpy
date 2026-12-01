"""DBSCAN (Ester et al., 1996) in pure NumPy.

Idea: a cluster is a region where points are packed densely. A "core" point has
at least min_samples points within eps. Clusters grow by chaining core points
together; points reachable from a core point join its cluster; everything else
is noise (-1). No need to choose the number of clusters, and any shape works.
"""
from collections import deque

import numpy as np


class DBSCAN:
    """
    Parameters
    ----------
    eps : float
        Neighbourhood radius.
    min_samples : int
        Points (including itself) needed within eps to be a core point.
    """

    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n = len(X)
        D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
        neighbours = [np.flatnonzero(row <= self.eps) for row in D]
        core = np.array([len(nb) >= self.min_samples for nb in neighbours])

        labels = np.full(n, -1)
        cluster = 0
        for i in range(n):
            if labels[i] != -1 or not core[i]:
                continue
            # breadth-first expansion from an unvisited core point
            labels[i] = cluster
            queue = deque([i])
            while queue:
                p = queue.popleft()
                if not core[p]:
                    continue          # border point: joins, but does not expand
                for q in neighbours[p]:
                    if labels[q] == -1:
                        labels[q] = cluster
                        queue.append(q)
            cluster += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(core)
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
