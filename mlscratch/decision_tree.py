"""Decision tree classifier (CART) in pure NumPy.

Idea: at every node, try every feature and every threshold, and keep the split
that makes the two children as "pure" as possible (lowest weighted Gini or
entropy). Repeat on each child until the node is pure or a stopping rule hits.
"""
import numpy as np


def gini(y):
    """Gini impurity: chance two random samples from the node have different labels."""
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return 1.0 - np.sum(p ** 2)


def entropy(y):
    """Shannon entropy in bits: how many yes/no questions to identify a label."""
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return -np.sum(p * np.log2(p))


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # class probabilities at a leaf

    @property
    def is_leaf(self):
        return self.value is not None


class DecisionTreeClassifier:
    """CART classifier.

    Parameters
    ----------
    max_depth : int or None
        Stop splitting below this depth.
    min_samples_split : int
        A node needs at least this many samples to be split.
    criterion : {"gini", "entropy"}
    """

    def __init__(self, max_depth=None, min_samples_split=2, criterion="gini"):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self._impurity = gini if self.criterion == "gini" else entropy
        self.root_ = self._grow(X, y_idx, depth=0)
        return self

    def _leaf(self, y):
        counts = np.bincount(y, minlength=len(self.classes_))
        return _Node(value=counts / counts.sum())

    def _best_split(self, X, y):
        n, d = X.shape
        parent = self._impurity(y)
        best_gain, best = 0.0, None
        for f in range(d):
            values = np.unique(X[:, f])
            # candidate thresholds = midpoints between neighbouring unique values
            for t in (values[:-1] + values[1:]) / 2:
                left = X[:, f] <= t
                n_l = left.sum()
                if n_l == 0 or n_l == n:
                    continue
                child = (n_l * self._impurity(y[left]) + (n - n_l) * self._impurity(y[~left])) / n
                gain = parent - child
                if gain > best_gain + 1e-12:
                    best_gain, best = gain, (f, t)
        return best

    def _grow(self, X, y, depth):
        if (len(np.unique(y)) == 1
                or len(y) < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)):
            return self._leaf(y)
        split = self._best_split(X, y)
        if split is None:  # no split reduces impurity
            return self._leaf(y)
        f, t = split
        left = X[:, f] <= t
        return _Node(f, t, self._grow(X[left], y[left], depth + 1),
                     self._grow(X[~left], y[~left], depth + 1))

    def _walk(self, x):
        node = self.root_
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.value

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._walk(x) for x in X])

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def depth(self, node=None):
        node = node or self.root_
        if node.is_leaf:
            return 0
        return 1 + max(self.depth(node.left), self.depth(node.right))
