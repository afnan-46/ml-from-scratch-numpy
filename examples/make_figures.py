"""Draw every figure in assets/ using only the from-scratch algorithms.

Run from the repo root:  python examples/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Rectangle
from sklearn.datasets import load_iris, make_blobs, make_moons

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mlscratch as ms  # noqa: E402

OUT = ROOT / "assets"
OUT.mkdir(exist_ok=True)

PALETTE = ["#2F81F7", "#F28C28", "#2DA44E", "#CF222E", "#8250DF"]
GREY = "#8C959F"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "#D0D7DE", "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold",
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("saved", name)


def grid(X, step=0.02, pad=0.5):
    x0, x1 = X[:, 0].min() - pad, X[:, 0].max() + pad
    y0, y1 = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


# ---------------------------------------------------------------- decision tree
def fig_decision_tree():
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target          # petal length, petal width
    xx, yy, G = grid(X, 0.01, 0.3)
    cmap = ListedColormap(["#DCEBFE", "#FDE7D2", "#D8F3DF"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1))
    for ax, depth in zip(axes, [1, 2, 4]):
        model = ms.DecisionTreeClassifier(max_depth=depth).fit(X, y)
        Z = model.predict(G).reshape(xx.shape)
        ax.contourf(xx, yy, Z, levels=[-.5, .5, 1.5, 2.5], cmap=cmap)
        for k in range(3):
            ax.scatter(*X[y == k].T, s=18, c=PALETTE[k], edgecolor="white", lw=.4,
                       label=iris.target_names[k])
        acc = (model.predict(X) == y).mean()
        ax.set_title(f"max_depth = {depth}   (train acc {acc:.0%})")
        ax.set_xlabel("petal length (cm)")
    axes[0].set_ylabel("petal width (cm)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Decision tree: each split is one straight cut on one feature",
                 fontweight="bold", y=1.02)
    save(fig, "decision_tree.png")


# ---------------------------------------------------------------- k-means
def fig_kmeans():
    X, _ = make_blobs(450, centers=[[-3, 0], [2, 3], [3, -2.5]], cluster_std=1.1, random_state=7)
    model = ms.KMeans(3, n_init=1, random_state=179).fit(X)  # a start that needs several steps
    H = model.history_
    steps = [0, 1, len(H) - 1]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1))
    for ax, s in zip(axes, steps):
        C = H[s]
        labels = ((X[:, None] - C[None]) ** 2).sum(2).argmin(1)
        for k in range(3):
            ax.scatter(*X[labels == k].T, s=12, c=PALETTE[k], alpha=.55, edgecolor="none")
        for k in range(3):
            path = np.array([h[k] for h in H[:s + 1]])
            ax.plot(*path.T, "-", c="#24292F", lw=1.2)
        ax.scatter(*C.T, s=230, marker="X", c=PALETTE[:3], edgecolor="#24292F", lw=1.5, zorder=5)
        title = {0: "Start (k-means++ seeds)", 1: "After 1 iteration"}.get(s, f"Converged after {s} iterations")
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("k-means: assign to nearest centre → move centre to the mean → repeat",
                 fontweight="bold", y=1.02)
    save(fig, "kmeans.png")


# ---------------------------------------------------------------- PCA
def fig_pca():
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[3, 2.2], [2.2, 2.2]], 300)
    pca = ms.PCA(2).fit(X)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    ax.scatter(*X.T, s=12, c=PALETTE[0], alpha=.5, edgecolor="none")
    for i, (vec, var) in enumerate(zip(pca.components_, pca.explained_variance_)):
        v = vec * 2 * np.sqrt(var)
        ax.annotate("", pca.mean_ + v, pca.mean_,
                    arrowprops=dict(arrowstyle="-|>", lw=2.5, color=PALETTE[3 if i == 0 else 2]))
        ax.text(*(pca.mean_ + v * 1.12), f"PC{i+1}\n{pca.explained_variance_ratio_[i]:.0%}",
                ha="center", va="center", fontweight="bold", color=PALETTE[3 if i == 0 else 2])
    ax.set_aspect("equal"); ax.set_title("Directions of largest spread")
    ax = axes[1]
    Z1 = ms.PCA(1).fit(X)
    back = Z1.inverse_transform(Z1.transform(X))
    for a, b in zip(X[::4], back[::4]):
        ax.plot([a[0], b[0]], [a[1], b[1]], c=GREY, lw=.6)
    ax.scatter(*X.T, s=10, c=PALETTE[0], alpha=.35, edgecolor="none", label="original 2-D points")
    ax.scatter(*back.T, s=10, c=PALETTE[3], edgecolor="none", label="kept after projecting to PC1")
    ax.set_aspect("equal"); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.set_title(f"Keep 1 of 2 dims, lose only {pca.explained_variance_ratio_[1]:.0%} of variance")
    fig.suptitle("PCA: rotate the axes to line up with the spread, then drop the thin ones",
                 fontweight="bold", y=1.01)
    save(fig, "pca.png")


# ---------------------------------------------------------------- LOF
def fig_lof():
    rng = np.random.default_rng(3)
    dense = rng.normal([0, 0], 0.25, (150, 2))
    sparse = rng.normal([4, 3], 1.1, (100, 2))
    tricky = np.array([[0.9, 0.9], [-1.0, 0.4]])       # close in absolute terms, but outside the dense blob
    far = np.array([[7.5, 0], [-2, 4]])
    X = np.vstack([dense, sparse, tricky, far])
    model = ms.LocalOutlierFactor(n_neighbors=15, contamination=0.03)
    labels = model.fit_predict(X)
    lof = model.lof_
    # naive baseline: distance to 15th neighbour (a global density test)
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(2)); np.fill_diagonal(D, np.inf)
    kdist = np.sort(D, 1)[:, 14]
    naive = kdist > np.quantile(kdist, 0.97)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, flag, title in [(axes[0], naive, "Global rule: far from 15th neighbour"),
                            (axes[1], labels == -1, "LOF: emptier than its neighbours")]:
        ax.scatter(*X[~flag].T, s=14, c=PALETTE[0], alpha=.6, edgecolor="none", label="normal")
        ax.scatter(*X[flag].T, s=70, facecolor="none", edgecolor=PALETTE[3], lw=2, label="flagged")
        for p in tricky:
            ax.add_patch(Circle(p, .35, fill=False, ls="--", ec=PALETTE[1], lw=1.3))
        ax.set_title(title); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    axes[0].text(*tricky[0] + [.45, .25], "missed", color=PALETTE[1], fontweight="bold")
    axes[1].text(*tricky[0] + [.45, .25], f"LOF = {lof[-4]:.1f}", color=PALETTE[1], fontweight="bold")
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    fig.suptitle("LOF compares density locally, so it works when clusters have different densities",
                 fontweight="bold", y=1.01)
    save(fig, "lof.png")


# ---------------------------------------------------------------- Isolation Forest
def fig_isolation_forest():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, 1, (300, 2)), [[4.2, 3.6]]])
    normal_i, out_i = 5, len(X) - 1
    X[normal_i] = [0.1, -0.1]

    def cuts_to_isolate(i, seed):
        r = np.random.default_rng(seed)
        idx = np.arange(len(X)); box = [X[:, 0].min(), X[:, 0].max(), X[:, 1].min(), X[:, 1].max()]
        lines = []
        while len(idx) > 1:
            f = r.integers(2)
            lo, hi = X[idx, f].min(), X[idx, f].max()
            t = r.uniform(lo, hi)
            lines.append((f, t, box.copy()))
            side = X[idx, f] < t
            keep = side if X[i, f] < t else ~side
            idx = idx[keep]
            if f == 0:
                box[0:2] = [box[0], t] if X[i, 0] < t else [t, box[1]]
            else:
                box[2:4] = [box[2], t] if X[i, 1] < t else [t, box[3]]
        return lines

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, i, name in [(axes[0], normal_i, "normal point"), (axes[1], out_i, "outlier")]:
        lines = cuts_to_isolate(i, 11)
        ax.scatter(*X.T, s=9, c=GREY, alpha=.5, edgecolor="none")
        for f, t, b in lines:
            if f == 0:
                ax.plot([t, t], b[2:4], c=PALETTE[0], lw=.9)
            else:
                ax.plot(b[0:2], [t, t], c=PALETTE[0], lw=.9)
        ax.scatter(*X[i], s=120, c=PALETTE[3], edgecolor="white", zorder=5)
        ax.set_title(f"Isolating a {name}: {len(lines)} cuts")
        ax.set_xlim(X[:, 0].min() - .4, X[:, 0].max() + .4)
        ax.set_ylim(X[:, 1].min() - .4, X[:, 1].max() + .4)
        ax.set_xticks([]); ax.set_yticks([])
    model = ms.IsolationForest(n_estimators=100, random_state=0).fit(X)
    xx, yy, G = grid(X, 0.12, 0.8)
    S = model.score_samples(G).reshape(xx.shape)
    cs = axes[2].contourf(xx, yy, S, levels=12, cmap="Blues")
    axes[2].scatter(*X.T, s=7, c="#24292F", edgecolor="none")
    axes[2].scatter(*X[out_i], s=90, c=PALETTE[3], edgecolor="white", zorder=5)
    fig.colorbar(cs, ax=axes[2], label="anomaly score")
    axes[2].set_title("Average over 100 trees")
    axes[2].set_xticks([]); axes[2].set_yticks([])
    fig.suptitle("Isolation Forest: outliers are separated by random cuts much sooner",
                 fontweight="bold", y=1.01)
    save(fig, "isolation_forest.png")


# ---------------------------------------------------------------- DBSCAN
def fig_dbscan():
    X, _ = make_moons(350, noise=0.07, random_state=2)
    rng = np.random.default_rng(0)
    X = np.vstack([X, rng.uniform([-1.2, -0.7], [2.2, 1.2], (18, 2))])
    db = ms.DBSCAN(eps=0.15, min_samples=6).fit(X)
    km = ms.KMeans(2, random_state=0).fit(X)
    core = np.zeros(len(X), bool); core[db.core_sample_indices_] = True

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    for k in range(2):
        ax.scatter(*X[km.labels_ == k].T, s=14, c=PALETTE[k], edgecolor="none")
    ax.set_title("k-means (k=2): cuts the moons in half")
    ax = axes[1]
    for k in np.unique(db.labels_[db.labels_ >= 0]):
        m = db.labels_ == k
        ax.scatter(*X[m & core].T, s=16, c=PALETTE[k], edgecolor="none")
        ax.scatter(*X[m & ~core].T, s=30, facecolor="white", edgecolor=PALETTE[k], lw=1.2)
    ax.scatter(*X[db.labels_ == -1].T, s=30, c=GREY, marker="x", label="noise")
    p = X[db.core_sample_indices_[40]]
    ax.add_patch(Circle(p, 0.15, fill=False, ls="--", ec="#24292F", lw=1.2))
    ax.annotate("eps", p + [0.15, 0], p + [0.45, 0.3], arrowprops=dict(arrowstyle="-", color="#24292F"))
    ax.scatter([], [], s=16, c=PALETTE[0], label="core point")
    ax.scatter([], [], s=30, facecolor="white", edgecolor=PALETTE[0], label="border point")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=9.5)
    ax.set_title("DBSCAN: follows dense regions, marks the rest as noise")
    for a in axes:
        a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
    fig.suptitle("DBSCAN finds clusters of any shape without being told how many",
                 fontweight="bold", y=1.01)
    save(fig, "dbscan.png")


if __name__ == "__main__":
    fig_decision_tree(); fig_kmeans(); fig_pca(); fig_lof(); fig_isolation_forest(); fig_dbscan()
