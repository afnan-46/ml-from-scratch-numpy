<div align="center">

# 🧮 ML From Scratch with NumPy

**Six classic machine learning algorithms, written from scratch in NumPy.<br/>
Each one has a picture of how it works, a short explanation of why it works, and a test against scikit-learn.**

[![Tests](https://github.com/afnan-46/ml-from-scratch-numpy/actions/workflows/tests.yml/badge.svg)](https://github.com/afnan-46/ml-from-scratch-numpy/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-2F81F7?logo=python&logoColor=white)
![NumPy only](https://img.shields.io/badge/core-NumPy%20only-013243?logo=numpy&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-2DA44E)
[![Stars](https://img.shields.io/github/stars/afnan-46/ml-from-scratch-numpy?style=social)](https://github.com/afnan-46/ml-from-scratch-numpy/stargazers)

[Decision Tree](#-decision-tree) · [k-Means](#-k-means) · [PCA](#-pca) · [LOF](#-local-outlier-factor-lof) · [Isolation Forest](#-isolation-forest) · [DBSCAN](#-dbscan)

</div>

---

## Why this repo?

Libraries like scikit-learn are great to use but hard to learn from: the real
logic is spread across many files, optimised code and Cython. Here every
algorithm is **one short, readable file** (40–115 lines), using only NumPy, with
the same `fit` / `predict` API as scikit-learn.

Every algorithm is **tested against scikit-learn** to show it's correct:

| Algorithm | Test data | This repo | scikit-learn |
|---|---|---|---|
| Decision Tree (depth 4) | Breast cancer, test accuracy | **0.912** | 0.906 |
| k-Means (k = 4) | Blobs, inertia (lower is better) | **1125.26** | 1125.27 |
| PCA | Iris, explained variance ratio | **92.46%, 5.31%** | 92.46%, 5.31% |
| LOF (k = 20) | Scores, largest difference | **3 × 10⁻¹⁰** | — |
| Isolation Forest | Outlier ROC-AUC | **0.970** | 0.971 |
| DBSCAN | Moons, agreement (ARI) | **1.000** | — |

## Quick start

```bash
git clone https://github.com/afnan-46/ml-from-scratch-numpy.git
cd ml-from-scratch-numpy
pip install -r requirements.txt
python examples/quickstart.py      # run all six algorithms
python examples/make_figures.py    # redraw every figure in assets/
pytest                             # compare against scikit-learn
```

```python
import mlscratch as ms

labels = ms.KMeans(n_clusters=3, random_state=0).fit_predict(X)
outliers = ms.IsolationForest(random_state=0).fit_predict(X)   # -1 = outlier
```

---

## 🌳 Decision Tree

📄 [`mlscratch/decision_tree.py`](mlscratch/decision_tree.py)

![Decision tree](assets/decision_tree.png)

**How it works.** At each node, the tree tries every feature and every
threshold, and keeps the split that leaves the two children as *pure* as
possible. Then it repeats the same thing on each child.

**Why it works.**
- Impurity measures how mixed a node is. Gini is $G = 1 - \sum_k p_k^2$ and entropy is $H = -\sum_k p_k \log_2 p_k$. Both are 0 when a node holds one class only.
- The tree picks the split with the largest **impurity drop** (information gain): $\Delta = I(\text{parent}) - \frac{n_L}{n} I(L) - \frac{n_R}{n} I(R)$.
- Each split is a straight cut on one feature, so the model splits the feature space into rectangles (see the figure).
- A deeper tree fits the training data better but can overfit. `max_depth` controls that trade-off.

---

## 🎯 k-Means

📄 [`mlscratch/kmeans.py`](mlscratch/kmeans.py)

![k-means](assets/kmeans.png)

**How it works.** Start with k centres. **(1)** Assign every point to its
nearest centre. **(2)** Move every centre to the mean of its points. Repeat
until nothing moves.

**Why it works.**
- k-means minimises the inertia $J = \sum_i \lVert x_i - \mu_{c(i)} \rVert^2$.
- Step 1 can only lower $J$, because each point picks its closest centre. Step 2 can only lower $J$ too, because the mean is the point with the smallest total squared distance to a group.
- $J$ never goes up and there are only finitely many ways to assign points, so the algorithm always stops.
- It can stop at a *local* minimum. That's why the code uses **k-means++** seeding (far-apart starting centres) and keeps the best of `n_init` runs.

---

## 🧭 PCA

📄 [`mlscratch/pca.py`](mlscratch/pca.py)

![PCA](assets/pca.png)

**How it works.** Centre the data, then find the directions along which it
spreads the most. Keep the top few directions and drop the rest.

**Why it works.**
- The direction $w$ with the largest variance maximises $w^\top \Sigma w$ subject to $\lVert w\rVert = 1$. The answer is the top **eigenvector** of the covariance matrix $\Sigma$, and the variance along it is the eigenvalue.
- The code gets these from the SVD of the centred data, $X_c = U S V^\top$. The rows of $V^\top$ are the components and $S^2/(n-1)$ are the variances. This is more numerically stable than forming $\Sigma$.
- Keeping the components with the largest variance gives the **smallest reconstruction error** for that number of dimensions.

---

## 🔍 Local Outlier Factor (LOF)

📄 [`mlscratch/lof.py`](mlscratch/lof.py)

![LOF](assets/lof.png)

**How it works.** For each point, compare how crowded its neighbourhood is
with how crowded its neighbours' neighbourhoods are.

**Why it works.**
- The **reachability distance** is $\text{reach}_k(p,o) = \max(k\text{-dist}(o),\ d(p,o))$. It smooths out tiny distances inside dense groups.
- The **local reachability density** is $\text{lrd}(p) = 1 / \text{mean}_{o \in N_k(p)}\ \text{reach}_k(p,o)$.
- $\text{LOF}(p) = \text{mean}_{o \in N_k(p)}\ \text{lrd}(o) / \text{lrd}(p)$. A value near 1 means "as dense as my neighbours". A value well above 1 means "much emptier than my neighbours", so the point is an outlier.
- The test is **relative**, so a point just outside a very tight cluster is caught, while normal points in a loose cluster aren't. A single global distance rule can't do both (see the figure).

---

## 🌲 Isolation Forest

📄 [`mlscratch/isolation_forest.py`](mlscratch/isolation_forest.py)

![Isolation Forest](assets/isolation_forest.png)

**How it works.** Build many random trees: pick a random feature and a random
cut between its min and max, and keep cutting. Count how many cuts it takes to
isolate each point.

**Why it works.**
- Outliers are **few and different**, so a random cut is likely to fall between an outlier and everyone else. Outliers end up with **short paths**.
- Path lengths are normalised by $c(n) = 2H(n-1) - 2(n-1)/n$, the average path length in a random binary tree.
- The score is $s(x) = 2^{-E[h(x)]/c(\psi)}$. Near 1 means anomaly, and well below 0.5 means normal.
- It needs no distances and no density estimates, and each tree sees only $\psi = 256$ samples, so it scales to large datasets.

---

## 🌙 DBSCAN

📄 [`mlscratch/dbscan.py`](mlscratch/dbscan.py)

![DBSCAN](assets/dbscan.png)

**How it works.** A **core point** has at least `min_samples` points within
radius `eps`. Clusters grow by chaining core points that are within `eps` of
each other. Non-core points next to a cluster join it as **border points**.
Everything else is **noise**.

**Why it works.**
- A cluster is defined as a *connected dense region*, so it can have any shape. k-means assumes round clusters around a centre and cuts the moons in half (see the figure).
- You don't choose the number of clusters, because it falls out of the density.
- Noise is found automatically: points in sparse areas are never reachable from a core point.
- The trade-off: one global `eps` struggles when clusters have very different densities. That's the case LOF handles.

---

## 📁 Project structure

```
mlscratch/            the six algorithms (NumPy only)
tests/                checks against scikit-learn (pytest)
examples/
  quickstart.py       run every algorithm on a small dataset
  make_figures.py     draws every figure in assets/
assets/               the figures in this README
```

## 📚 References

1. L. Breiman, J. Friedman, R. Olshen and C. Stone, *Classification and Regression Trees*, 1984.
2. S. Lloyd, "Least squares quantization in PCM," *IEEE Trans. Information Theory*, 1982.
3. D. Arthur and S. Vassilvitskii, "k-means++: The advantages of careful seeding," *SODA*, 2007.
4. K. Pearson, "On lines and planes of closest fit to systems of points in space," *Philosophical Magazine*, 1901.
5. M. Breunig, H.-P. Kriegel, R. Ng and J. Sander, "LOF: Identifying density-based local outliers," *SIGMOD*, 2000.
6. F. T. Liu, K. M. Ting and Z.-H. Zhou, "Isolation forest," *ICDM*, 2008.
7. M. Ester, H.-P. Kriegel, J. Sander and X. Xu, "A density-based algorithm for discovering clusters in large spatial databases with noise," *KDD*, 1996.

## 🤝 Contributing

Ideas for new algorithms (linear/logistic regression, naive Bayes, SVM,
hierarchical clustering, GMM...) are welcome. Open an issue or a pull request.
Please keep each algorithm in one readable file, add a scikit-learn test, and
add a figure.

---

<div align="center">

Made by [Afnan](https://github.com/afnan-46) · If this helped you understand an algorithm, a ⭐ helps others find it.

</div>
