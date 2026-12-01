"""Check every from-scratch algorithm against scikit-learn's implementation."""
import numpy as np
import pytest
from sklearn import cluster, decomposition, ensemble, neighbors, tree
from sklearn.datasets import load_breast_cancer, load_iris, make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.model_selection import train_test_split

import mlscratch as ms


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_decision_tree_matches_sklearn_accuracy(criterion):
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    ours = ms.DecisionTreeClassifier(max_depth=4, criterion=criterion).fit(Xtr, ytr)
    sk = tree.DecisionTreeClassifier(max_depth=4, criterion=criterion, random_state=0).fit(Xtr, ytr)
    assert abs((ours.predict(Xte) == yte).mean() - sk.score(Xte, yte)) <= 0.03


def test_decision_tree_fits_training_data_perfectly():
    X, y = load_iris(return_X_y=True)
    model = ms.DecisionTreeClassifier().fit(X, y)
    # Iris has 2 duplicate points with different labels, so 100% is impossible
    assert (model.predict(X) == y).mean() >= 0.99


def test_kmeans_matches_sklearn():
    X, y = make_blobs(600, centers=4, cluster_std=1.0, random_state=1)
    ours = ms.KMeans(4, random_state=0).fit(X)
    sk = cluster.KMeans(4, n_init=10, random_state=0).fit(X)
    assert adjusted_rand_score(ours.labels_, sk.labels_) > 0.99
    # sklearn stops a little earlier (looser tol), so ours may be equal or slightly lower
    assert ours.inertia_ <= sk.inertia_ * (1 + 1e-4)


def test_pca_matches_sklearn():
    X, _ = load_iris(return_X_y=True)
    ours = ms.PCA(2).fit(X)
    sk = decomposition.PCA(2).fit(X)
    np.testing.assert_allclose(ours.explained_variance_, sk.explained_variance_, rtol=1e-10)
    np.testing.assert_allclose(np.abs(ours.components_), np.abs(sk.components_), atol=1e-10)
    np.testing.assert_allclose(ours.inverse_transform(ours.transform(X)),
                               sk.inverse_transform(sk.transform(X)), atol=1e-10)


def test_lof_scores_equal_sklearn():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (200, 2)), rng.uniform(-6, 6, (20, 2))])
    ours = ms.LocalOutlierFactor(n_neighbors=20, contamination=0.1)
    ours.fit_predict(X)
    sk = neighbors.LocalOutlierFactor(n_neighbors=20, algorithm="brute", contamination=0.1)
    sk.fit_predict(X)
    np.testing.assert_allclose(ours.negative_outlier_factor_, sk.negative_outlier_factor_, rtol=1e-6)


def test_isolation_forest_as_good_as_sklearn():
    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal(0, 1, (500, 2)), rng.uniform(-7, 7, (25, 2))])
    y_out = np.r_[np.zeros(500), np.ones(25)]
    ours = ms.IsolationForest(random_state=0).fit(X)
    sk = ensemble.IsolationForest(random_state=0).fit(X)
    auc_ours = roc_auc_score(y_out, ours.score_samples(X))
    auc_sk = roc_auc_score(y_out, -sk.score_samples(X))
    assert auc_ours > 0.95 and abs(auc_ours - auc_sk) < 0.03


def test_dbscan_matches_sklearn():
    X, _ = make_moons(400, noise=0.07, random_state=0)
    ours = ms.DBSCAN(eps=0.15, min_samples=5).fit(X)
    sk = cluster.DBSCAN(eps=0.15, min_samples=5).fit(X)
    np.testing.assert_array_equal(np.sort(ours.core_sample_indices_), np.sort(sk.core_sample_indices_))
    np.testing.assert_array_equal(ours.labels_ == -1, sk.labels_ == -1)
    assert adjusted_rand_score(ours.labels_, sk.labels_) == pytest.approx(1.0)
