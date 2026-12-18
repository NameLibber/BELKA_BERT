"""The section 2.2 metric suite.

Design rules that fall out of why the last submission failed:

*   ``prevalence`` is returned next to every ``AP``, always. It is the AP of a
    random ranker, so an AP without it is uninterpretable across corpora.
*   ``AP_lift = AP / prevalence`` is the cross-prevalence comparable quantity
    and the number the paper headlines.
*   An AP below its own prevalence is a broken run, not a weak result, so it
    raises unless explicitly downgraded to a warning.
*   "micro" pools (molecule, target) pairs. Bootstrap resampling is over
    MOLECULES, because pairs from one molecule are not independent.

All functions take ``y_true`` / ``y_score`` of shape ``(n_molecules, n_targets)``.
"""

from __future__ import annotations

import warnings
from typing import Any, Sequence

import numpy as np

from . import PROTEINS
from .config import MetricConfig


class BrokenRunError(RuntimeError):
    """Raised when an AP falls below its prevalence baseline."""


# ---------------------------------------------------------------------------
# Core estimators
# ---------------------------------------------------------------------------


def _ap_from_sorted(y_sorted: np.ndarray, w_sorted: np.ndarray) -> float:
    """Weighted AP given labels and weights already in descending-score order.

    Split out from :func:`_weighted_ap` so the bootstrap can sort **once** and
    then pay only O(n) per resample. Sorting inside the resample loop costs
    ~25x more and makes 10,000 resamples on a 400k-molecule test set a
    20-minute job instead of a 40-second one.
    """
    tp = np.cumsum(w_sorted * y_sorted)
    tot = np.cumsum(w_sorted)
    n_pos = tp[-1]
    if n_pos <= 0:
        return float("nan")
    return float(np.sum(w_sorted * y_sorted * (tp / np.maximum(tot, 1e-12))) / n_pos)


def _weighted_ap(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> float:
    """Average precision with per-sample weights.

    Used for both the point estimate (``w=None``) and the bootstrap (integer
    multinomial weights), so the CI is built from the same estimator as the
    number it brackets. Verified against
    ``sklearn.metrics.average_precision_score`` in ``belka.selftest``.
    """
    order = np.argsort(-s, kind="stable")
    ws = np.ones(len(y), dtype=np.float64) if w is None else w[order].astype(np.float64)
    return _ap_from_sorted(y[order].astype(np.float64), ws)


def _roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC-AUC via the rank (Mann-Whitney) identity, with tie correction."""
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def enrichment(y: np.ndarray, s: np.ndarray, frac: float) -> dict[str, float]:
    """Enrichment factor at the top ``frac`` of the ranked list.

    ``EF = precision@k / prevalence`` -- how many times more hits a screening
    campaign gets by testing the model's top k than by testing k at random.
    """
    n = len(y)
    k = max(1, int(np.ceil(frac * n)))
    top = np.argsort(-s, kind="stable")[:k]
    n_hits = int(y[top].sum())
    prec = n_hits / k
    prev = float(y.mean())
    return {
        "k": k,
        "n_hits": n_hits,
        "precision": prec,
        "EF": prec / prev if prev > 0 else float("nan"),
    }


def calibration(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> dict[str, float]:
    """ECE / MCE over ``n_bins`` equal-MASS bins, plus Brier.

    Equal-mass (not equal-width) bins matter here: predictions on a 0.5%
    prevalence corpus pile up near zero, and equal-width bins would put almost
    every sample in one bin and report a meaninglessly small ECE.
    """
    n = len(y)
    if n == 0:
        return {"ECE": float("nan"), "MCE": float("nan"), "Brier": float("nan")}
    order = np.argsort(p, kind="stable")
    bins = np.array_split(order, min(n_bins, n))
    ece = 0.0
    mce = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        gap = abs(float(p[b].mean()) - float(y[b].mean()))
        ece += (len(b) / n) * gap
        mce = max(mce, gap)
    return {
        "ECE": ece,
        "MCE": mce,
        "Brier": float(np.mean((p - y) ** 2)),
    }


def cardinality_metrics(
    y_true: np.ndarray, p: np.ndarray, thresholds: Sequence[float] | None = None
) -> dict[str, Any]:
    """Label-count error, replacing the degenerate 'hallucination' metric.

    ``ablation_results.csv``'s ``SAFE_halluc_pred_triple`` is 0 for every
    variant, so it discriminates nothing. Signed bias and the full 4x4 joint
    confusion of true vs predicted label count carry the same intent and
    actually vary.
    """
    thr = np.asarray([0.5] * y_true.shape[1] if thresholds is None else thresholds)
    pred_card = (p >= thr[None, :]).sum(axis=1)
    true_card = y_true.sum(axis=1).astype(int)
    err = pred_card - true_card
    conf = np.zeros((4, 4), dtype=int)
    for t, q in zip(np.clip(true_card, 0, 3), np.clip(pred_card, 0, 3)):
        conf[t, q] += 1
    return {
        "cardinality_MAE": float(np.mean(np.abs(err))),
        "cardinality_bias": float(np.mean(err)),
        "cardinality_confusion": conf.tolist(),
        "thresholds": thr.tolist(),
    }


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    stat: str = "AP",
    ef_frac: float = 0.01,
    n_boot: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
    micro: bool = True,
) -> dict[str, float]:
    """Molecule-level bootstrap CI on AP or EF@frac.

    Resampling is over molecule rows; for ``micro`` the molecule's whole row of
    (molecule, target) pairs travels together, which is what keeps the interval
    honest -- the three pairs of one molecule are strongly dependent.

    Implementation note: one multinomial draw of integer weights per resample,
    applied to a single pre-sorted score vector. That makes 10,000 resamples on
    a 400k-molecule test set tractable instead of an overnight job.
    """
    rng = np.random.default_rng(seed)
    n_mol = y_true.shape[0]
    n_tgt = y_true.shape[1]
    if micro:
        y = y_true.reshape(-1).astype(np.float64)
        s = y_score.reshape(-1).astype(np.float64)
        rep = n_tgt
    else:
        y = y_true.astype(np.float64)
        s = y_score.astype(np.float64)
        rep = 1

    # Sort once. Each resample then only needs a fancy-index of the weights
    # into descending-score order, which is O(n) rather than O(n log n).
    order = np.argsort(-s, kind="stable")
    y_sorted = y[order].astype(np.float64)
    # Which molecule each (now sorted) entry belongs to, so a molecule's whole
    # row of pairs receives the same resample count.
    mol_of_entry = (np.arange(len(y)) // rep)[order] if rep > 1 else order
    probs = np.full(n_mol, 1.0 / n_mol)

    vals = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        counts = rng.multinomial(n_mol, probs)
        w_sorted = counts[mol_of_entry].astype(np.float64)
        if stat == "AP":
            vals[i] = _ap_from_sorted(y_sorted, w_sorted)
        elif stat == "EF":
            # Weighted precision@k with k defined on the resampled total mass.
            cum = np.cumsum(w_sorted)
            idx = min(int(np.searchsorted(cum, np.ceil(ef_frac * cum[-1]), side="left")), len(w_sorted) - 1)
            taken = cum[idx]
            hits = float(np.dot(w_sorted[: idx + 1], y_sorted[: idx + 1]))
            prev = float(np.dot(w_sorted, y_sorted) / cum[-1])
            vals[i] = (hits / taken) / prev if taken > 0 and prev > 0 else np.nan
        else:
            raise ValueError(f"unknown stat {stat!r}")

    lo_q = (1 - ci) / 2
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return {"lo": float("nan"), "hi": float("nan"), "n_boot": 0}
    return {
        "lo": float(np.quantile(vals, lo_q)),
        "hi": float(np.quantile(vals, 1 - lo_q)),
        "std": float(vals.std(ddof=1)),
        "n_boot": int(len(vals)),
    }


# ---------------------------------------------------------------------------
# The full suite
# ---------------------------------------------------------------------------


def _one_axis(
    y: np.ndarray,
    s: np.ndarray,
    cfg: MetricConfig,
    prefix: str,
    out: dict[str, Any],
) -> None:
    prev = float(y.mean())
    ap = _weighted_ap(y, s)
    out[f"{prefix}prevalence"] = prev
    out[f"{prefix}AP"] = ap
    out[f"{prefix}AP_lift"] = ap / prev if prev > 0 else float("nan")
    out[f"{prefix}ROC_AUC"] = _roc_auc(y, s)
    out[f"{prefix}n"] = int(len(y))
    out[f"{prefix}n_pos"] = int(y.sum())
    for frac in cfg.ef_fracs:
        e = enrichment(y, s, frac)
        tag = f"{frac * 100:g}".replace(".", "p")
        out[f"{prefix}EF@{tag}%"] = e["EF"]
        out[f"{prefix}precision@{tag}%"] = e["precision"]
        out[f"{prefix}n_hits@{tag}%"] = e["n_hits"]
        out[f"{prefix}k@{tag}%"] = e["k"]
    out.update({f"{prefix}{k}": v for k, v in calibration(y, s, cfg.ece_bins).items()})


def evaluate(
    y_true: np.ndarray,
    y_score: np.ndarray,
    cfg: MetricConfig | None = None,
    targets: Sequence[str] = PROTEINS,
    thresholds: Sequence[float] | None = None,
    with_ci: bool = True,
    strict: bool | None = None,
) -> dict[str, Any]:
    """Return the complete section 2.2 suite for micro and each target.

    Raises :class:`BrokenRunError` if any AP falls below its prevalence
    baseline, which is the signature of a failed optimisation (cf. the
    n=100,000 SMILES-only baseline at AP 0.0574 against prevalence 0.035).
    """
    cfg = cfg or MetricConfig()
    strict = cfg.fail_below_prevalence if strict is None else strict
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.shape != y_score.shape:
        raise ValueError(f"shape mismatch {y_true.shape} vs {y_score.shape}")

    out: dict[str, Any] = {}
    _one_axis(y_true.reshape(-1), y_score.reshape(-1), cfg, "micro_", out)
    for j, name in enumerate(targets):
        _one_axis(y_true[:, j], y_score[:, j], cfg, f"{name}_", out)

    out.update(cardinality_metrics(y_true, y_score, thresholds))

    if with_ci:
        for stat, key in (("AP", "micro_AP"), ("EF", "micro_EF@1%")):
            b = bootstrap_ci(
                y_true,
                y_score,
                stat=stat,
                ef_frac=0.01,
                n_boot=cfg.n_bootstrap,
                ci=cfg.bootstrap_ci,
                seed=cfg.seed,
            )
            out[f"{key}_ci_lo"] = b["lo"]
            out[f"{key}_ci_hi"] = b["hi"]
        out["n_bootstrap"] = cfg.n_bootstrap

    failures = [
        k.replace("_AP", "")
        for k in out
        if k.endswith("_AP") and out[k] < out[k.replace("_AP", "_prevalence")]
    ]
    if failures:
        msg = (
            f"AP below prevalence baseline for: {', '.join(failures)}. "
            "This is a broken run, not a weak result -- exclude it from "
            "comparison or diagnose the optimisation."
        )
        out["note"] = msg
        if strict:
            raise BrokenRunError(msg)
        warnings.warn(msg, stacklevel=2)
    return out
