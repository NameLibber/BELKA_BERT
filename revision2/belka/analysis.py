"""Representation analysis: CKA, mutual information, linear probes, BB lift.

These answer R1-6 and R1-7 by *measuring* the "orthogonal and complementary"
premise rather than inferring it from AP deltas. The distinction that matters:
a cross-prediction probe with low R-squared is evidence of orthogonality;
a small AP delta is not, because two branches can be redundant and still each
be individually sufficient.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _center(k: np.ndarray) -> np.ndarray:
    n = k.shape[0]
    h = np.eye(n) - np.ones((n, n)) / n
    return h @ k @ h


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA between two representations of the same samples.

    Computed through the Gram matrices of the *centred features*, which is
    equivalent to the kernel form but O(d^2) rather than O(n^2) in memory.
    """
    x = x - x.mean(0, keepdims=True)
    y = y - y.mean(0, keepdims=True)
    xty = x.T @ y
    num = float((xty**2).sum())
    den = float(np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y))
    return num / den if den > 0 else float("nan")


def kernel_cka(x: np.ndarray, y: np.ndarray, sigma: float | None = None, max_n: int = 4000, seed: int = 42) -> float:
    """RBF-kernel CKA. Subsamples to ``max_n`` because this one is O(n^2)."""
    rng = np.random.default_rng(seed)
    if len(x) > max_n:
        sel = rng.choice(len(x), max_n, replace=False)
        x, y = x[sel], y[sel]

    def gram(a: np.ndarray) -> np.ndarray:
        sq = ((a[:, None, :] - a[None, :, :]) ** 2).sum(-1)
        s = sigma or np.sqrt(np.median(sq[sq > 0]) / 2) or 1.0
        return np.exp(-sq / (2 * s**2))

    kx, ky = _center(gram(x)), _center(gram(y))
    num = float((kx * ky).sum())
    den = float(np.sqrt((kx * kx).sum() * (ky * ky).sum()))
    return num / den if den > 0 else float("nan")


def svcca(x: np.ndarray, y: np.ndarray, n_comp: int = 20) -> dict[str, Any]:
    """SVCCA: PCA down to ``n_comp``, then canonical correlations."""
    def reduce(a: np.ndarray) -> np.ndarray:
        a = a - a.mean(0, keepdims=True)
        u, s, _ = np.linalg.svd(a, full_matrices=False)
        k = min(n_comp, len(s))
        return u[:, :k] * s[:k]

    xa, ya = reduce(x), reduce(y)
    qx, _ = np.linalg.qr(xa)
    qy, _ = np.linalg.qr(ya)
    corrs = np.linalg.svd(qx.T @ qy, compute_uv=False)
    corrs = np.clip(corrs, 0, 1)
    return {
        "svcca_mean": float(corrs.mean()),
        "svcca_top1": float(corrs[0]) if len(corrs) else float("nan"),
        "svcca_components": corrs.tolist(),
    }


def binned_mutual_information(x: np.ndarray, y: np.ndarray, bins: int = 16, n_dims: int = 8, seed: int = 42) -> float:
    """MI between two representations, estimated on their top PCA dimensions.

    A binned estimator on a handful of dimensions, which is coarse but has no
    training dynamics of its own -- preferable to MINE here because a MINE
    estimate that depends on its own optimisation is hard to defend to a
    reviewer.
    """
    rng = np.random.default_rng(seed)

    def top_dims(a: np.ndarray) -> np.ndarray:
        a = a - a.mean(0, keepdims=True)
        _, _, vt = np.linalg.svd(a, full_matrices=False)
        return a @ vt[: min(n_dims, vt.shape[0])].T

    xa, ya = top_dims(x), top_dims(y)
    total = 0.0
    for d in range(min(xa.shape[1], ya.shape[1])):
        xi = np.digitize(xa[:, d], np.quantile(xa[:, d], np.linspace(0, 1, bins + 1)[1:-1]))
        yi = np.digitize(ya[:, d], np.quantile(ya[:, d], np.linspace(0, 1, bins + 1)[1:-1]))
        joint = np.histogram2d(xi, yi, bins=[bins, bins])[0]
        joint = joint / joint.sum()
        px, py = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
        nz = joint > 0
        total += float((joint[nz] * np.log(joint[nz] / (px @ py)[nz])).sum())
    return total


def linear_probe(x: np.ndarray, y: np.ndarray, n_splits: int = 3, seed: int = 42) -> dict[str, float]:
    """Logistic probe: how much target information a representation carries."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    y = np.asarray(y).astype(int)
    if y.sum() < n_splits or (1 - y).sum() < n_splits:
        return {"AP": float("nan"), "ROC_AUC": float("nan"), "prevalence": float(y.mean())}
    aps, aucs = [], []
    for tr, te in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(x, y):
        sc = StandardScaler().fit(x[tr])
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(x[tr]), y[tr])
        p = clf.predict_proba(sc.transform(x[te]))[:, 1]
        aps.append(average_precision_score(y[te], p))
        aucs.append(roc_auc_score(y[te], p))
    prev = float(y.mean())
    ap = float(np.mean(aps))
    return {"AP": ap, "AP_lift": ap / prev if prev else float("nan"),
            "ROC_AUC": float(np.mean(aucs)), "prevalence": prev}


def cross_prediction_probe(x: np.ndarray, y: np.ndarray, n_comp: int = 16, seed: int = 42) -> dict[str, float]:
    """Predict representation ``y`` from ``x`` by ridge regression.

    Low out-of-sample R-squared is the direct evidence for orthogonality that
    the paper asserts but never measured.
    """
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    yc = y - y.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(yc, full_matrices=False)
    yt = yc @ vt[: min(n_comp, vt.shape[0])].T
    scores = []
    for tr, te in KFold(n_splits=3, shuffle=True, random_state=seed).split(x):
        m = Ridge(alpha=1.0).fit(x[tr], yt[tr])
        pred = m.predict(x[te])
        ss_res = float(((yt[te] - pred) ** 2).sum())
        ss_tot = float(((yt[te] - yt[te].mean(0, keepdims=True)) ** 2).sum())
        scores.append(1 - ss_res / ss_tot if ss_tot > 0 else np.nan)
    return {"cross_pred_R2": float(np.nanmean(scores))}


def bb_lift_correlation(
    bb_ids: np.ndarray, y_true: np.ndarray, y_score: np.ndarray, position: int = 0, min_count: int = 20
) -> dict[str, Any]:
    """Spearman between empirical and predicted per-building-block lift.

    The paper reports 0.987-0.997 and concludes the model "internalizes
    pharmacophore contributions". That conclusion only holds if the
    correlation survives in ``BB_only`` and collapses under permuted ids,
    which is why E7 recomputes this under all three conditions.
    """
    from scipy.stats import spearmanr

    ids = bb_ids[:, position]
    rows = []
    for bb in np.unique(ids):
        m = ids == bb
        if m.sum() < min_count:
            continue
        rows.append({"bb_id": int(bb), "n": int(m.sum()),
                     "empirical_rate": float(y_true[m].mean()),
                     "predicted_rate": float(y_score[m].mean())})
    if len(rows) < 3:
        return {"spearman": float("nan"), "p_value": float("nan"), "n_bb": len(rows), "per_bb": rows}
    emp = np.array([r["empirical_rate"] for r in rows])
    pred = np.array([r["predicted_rate"] for r in rows])
    rho, p = spearmanr(emp, pred)
    return {"spearman": float(rho), "p_value": float(p), "n_bb": len(rows), "per_bb": rows}


def branch_pair_table(embeddings: dict[str, np.ndarray], labels: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Full pairwise CKA / MI / SVCCA / cross-prediction table for E8."""
    names = list(embeddings)
    out: list[dict[str, Any]] = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            x, y = embeddings[a], embeddings[b]
            row: dict[str, Any] = {
                "branch_a": a, "branch_b": b,
                "linear_CKA": linear_cka(x, y),
                "kernel_CKA": kernel_cka(x, y),
                "mutual_information": binned_mutual_information(x, y),
            }
            row.update(svcca(x, y))
            row.update({f"{k}_a_from_b": v for k, v in cross_prediction_probe(y, x).items()})
            row.update({f"{k}_b_from_a": v for k, v in cross_prediction_probe(x, y).items()})
            out.append(row)
    return out
