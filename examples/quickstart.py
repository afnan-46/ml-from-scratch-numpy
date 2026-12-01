"""Run all six from-scratch algorithms on small datasets.

Run from the repo root:  python examples/quickstart.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris, make_blobs, make_moons

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlscratch as ms  # noqa: E402

X_iris, y_iris = load_iris(return_X_y=True)

tree = ms.DecisionTreeClassifier(max_depth=3).fit(X_iris, y_iris)
print(f"Decision tree  | train accuracy on Iris: {(tree.predict(X_iris) == y_iris).mean():.3f}")

X_blobs, _ = make_blobs(300, centers=3, random_state=0)
km = ms.KMeans(3, random_state=0).fit(X_blobs)
print(f"k-Means        | inertia {km.inertia_:.1f} after {km.n_iter_} iterations")

pca = ms.PCA(2).fit(X_iris)
print(f"PCA            | Iris variance kept by 2 components: {pca.explained_variance_ratio_.sum():.1%}")

rng = np.random.default_rng(0)
X_out = np.vstack([rng.normal(0, 1, (200, 2)), rng.uniform(-6, 6, (10, 2))])
lof = ms.LocalOutlierFactor(n_neighbors=20, contamination=0.05).fit_predict(X_out)
iso = ms.IsolationForest(contamination=0.05, random_state=0).fit_predict(X_out)
print(f"LOF            | flagged {np.sum(lof == -1)} of {len(X_out)} points")
print(f"IsolationForest| flagged {np.sum(iso == -1)} of {len(X_out)} points")

X_moons, _ = make_moons(300, noise=0.06, random_state=0)
db = ms.DBSCAN(eps=0.15, min_samples=5).fit(X_moons)
n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
print(f"DBSCAN         | {n_clusters} clusters, {np.sum(db.labels_ == -1)} noise points")
