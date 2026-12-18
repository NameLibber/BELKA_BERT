"""Statistics: paired bootstrap, Wilcoxon, Holm-Bonferroni.

The original submission has no statistical test anywhere:
``rev03_wilcoxon_results.csv`` contains seven single-seed deltas, each noted
"seed=42 only; run REV02 for multi-seed Wilcoxon". This module exists so that
every delta we report carries a CI, and so that a delta whose CI crosses zero
is labelled ``indistinguishable`` rather than narrated as an improvement.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .metrics import _ap_from_sorted, _weighted_ap


def paired_bootstrap(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
    micro: bool = True,
) -> dict[str, Any]:
    """Paired bootstrap over test molecules for ``AP(a) - AP(b)``.

    Paired: both models are scored on the *same* resampled molecules, which
    removes test-set difficulty as a source of variance and is the reason this
    is the right test for a within-split model comparison.

    Returns the delta, its CI, and the fraction of resamples favouring each
    model -- that fraction is often more legible to a reviewer than a p-value.
    """
    rng = np.random.default_rng(seed)
    n_mol = y_true.shape[0]
    rep = y_true.shape[1] if micro else 1
    y = y_true.reshape(-1).astype(np.float64)
    sa = score_a.reshape(-1).astype(np.float64)
    sb = score_b.reshape(-1).astype(np.float64)

    obs = _weighted_ap(y, sa) - _weighted_ap(y, sb)

    # Sort each model's scores once; the loop then only re-indexes weights.
    oa, ob = np.argsort(-sa, kind="stable"), np.argsort(-sb, kind="stable")
    ya, yb = y[oa].astype(np.float64), y[ob].astype(np.float64)
    mol = np.arange(len(y)) // rep
    mol_a, mol_b = mol[oa], mol[ob]
    probs = np.full(n_mol, 1.0 / n_mol)

    deltas = np.empty(n_boot)
    for i in range(n_boot):
        counts = rng.multinomial(n_mol, probs)
        deltas[i] = _ap_from_sorted(ya, counts[mol_a].astype(np.float64)) - _ap_from_sorted(
            yb, counts[mol_b].astype(np.float64)
        )

    lo_q = (1 - ci) / 2
    lo = float(np.quantile(deltas, lo_q))
    hi = float(np.quantile(deltas, 1 - lo_q))
    return {
        "delta": float(obs),
        "ci_lo": lo,
        "ci_hi": hi,
        "frac_favouring_a": float(np.mean(deltas > 0)),
        "frac_favouring_b": float(np.mean(deltas < 0)),
        "n_boot": n_boot,
        "verdict": verdict_from_ci(obs, lo, hi),
    }


def unpaired_bootstrap(
    y_a: np.ndarray,
    score_a: np.ndarray,
    y_b: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
    micro: bool = True,
) -> dict[str, Any]:
    """Bootstrap CI for ``AP(a) - AP(b)`` when a and b are scored on *different*
    molecules.

    The split ladder needs this and ``paired_bootstrap`` cannot provide it: the
    rungs evaluate on differently-drawn test sets of different sizes, so there
    is no matched set of molecules to resample together. Each arm is resampled
    independently and the two resample vectors are differenced.

    **On the independence assumption.** The rungs' test sets are drawn from one
    corpus, so they are not strictly disjoint -- S0's random 1/7 and S2's
    scaffold-based 1/7 share molecules by chance. Differencing independent
    resamples uses ``Var(A) + Var(B)`` where the truth is
    ``Var(A) + Var(B) - 2 Cov(A, B)``, so whenever that covariance is positive
    -- which shared molecules and a shared training distribution both push
    towards -- this interval is **too wide rather than too narrow.** That is
    the safe direction for a claim about degradation, and it is why this is
    preferred here over pretending to a pairing that does not exist.

    Using ``paired_bootstrap`` across ladder rungs would be the same class of
    error as joining length-bucketed predictions to ``test_idx``: it returns a
    number, and the number means nothing. Where two arms genuinely do share
    molecules (S0 vs S1), the paired test on the shared subset is the sharper
    and authoritative one -- see ``experiments.e1``.
    """
    rng = np.random.default_rng(seed)
    out = {}
    draws = []
    for tag, y, s in (("a", y_a, score_a), ("b", y_b, score_b)):
        n_mol = y.shape[0]
        rep = y.shape[1] if micro else 1
        yf, sf = y.reshape(-1), s.reshape(-1)
        order = np.argsort(-sf, kind="stable")
        y_sorted = yf[order].astype(np.float64)
        mol_of_entry = (np.arange(len(yf)) // rep)[order]
        probs = np.full(n_mol, 1.0 / n_mol)
        vals = np.empty(n_boot)
        for i in range(n_boot):
            counts = rng.multinomial(n_mol, probs)
            vals[i] = _ap_from_sorted(y_sorted, counts[mol_of_entry].astype(np.float64))
        draws.append(vals)
        out[f"AP_{tag}"] = _weighted_ap(yf, sf)
        out[f"n_molecules_{tag}"] = int(n_mol)

    deltas = draws[0] - draws[1]
    obs = out["AP_a"] - out["AP_b"]
    lo_q = (1 - ci) / 2
    lo, hi = float(np.quantile(deltas, lo_q)), float(np.quantile(deltas, 1 - lo_q))
    out.update(delta=float(obs), ci_lo=lo, ci_hi=hi, n_boot=n_boot,
               frac_favouring_a=float(np.mean(deltas > 0)),
               verdict=verdict_from_ci(obs, lo, hi), test="unpaired (disjoint test sets)")
    return out


def verdict_from_ci(delta: float, lo: float, hi: float) -> str:
    """Translate a CI into the section 2.6 vocabulary.

    A CI crossing zero is ``INDISTINGUISHABLE`` -- never "a small improvement".
    """
    if lo > 0:
        return "SUPPORTED"
    if hi < 0:
        return "HARMFUL"
    return "INDISTINGUISHABLE"


def wilcoxon_across_seeds(
    a: Sequence[float], b: Sequence[float], alternative: str = "two-sided",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Wilcoxon signed-rank on paired per-seed metrics.

    Requires n >= 5 paired seeds to be meaningful; below that the test has no
    power and we say so in ``note`` rather than reporting a p-value that will
    never be significant.

    **The attainable floor matters as much as the p-value.** The smallest
    two-sided p the exact test can return is ``2**(1-n)``, reached when every
    pair favours the same model. So at n=5 the floor is 0.0625 and *no* result
    can clear alpha=0.05; at n=6 it is 0.03125 and significance becomes
    reachable. A p of 0.0625 at n=5 is therefore not a near-miss or a failure
    -- it is the best score the test can give, and it means all five seeds
    agreed. Reporting it without the floor invites exactly the wrong reading,
    so ``min_attainable_p`` and ``floor_reached`` come back alongside it.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired arrays must match in length")
    n = len(a)
    floor = 2.0 ** (1 - n) if n >= 1 else float("nan")
    out: dict[str, Any] = {
        "n_seeds": n,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_delta": float((a - b).mean()),
        "std_delta": float((a - b).std(ddof=1)) if n > 1 else float("nan"),
        "n_favouring_a": int(np.sum(a > b)),
        "min_attainable_p": float(floor),
        "alpha_reachable": bool(floor < alpha),
        "seeds_needed_for_alpha": int(np.ceil(1 - np.log2(alpha))) if alpha > 0 else -1,
    }
    if n < 5:
        out.update(
            statistic=float("nan"),
            p_value=float("nan"),
            note=f"n={n} paired seeds; Wilcoxon needs n>=5 for any power. "
            "Reported as descriptive only.",
        )
        return out
    from scipy.stats import wilcoxon

    try:
        stat, p = wilcoxon(a, b, alternative=alternative, zero_method="wilcox")
        at_floor = bool(np.isclose(p, floor, rtol=1e-6))
        note = ""
        if not out["alpha_reachable"]:
            note = (f"n={n}: the exact two-sided test cannot return p<{alpha} "
                    f"(floor {floor:.5f}). "
                    + (f"p IS at that floor, so all {n} seeds favour the same model -- "
                       "the strongest result available at this n, not a near-miss. "
                       if at_floor else "")
                    + f"Use >= {out['seeds_needed_for_alpha']} seeds to make "
                      "across-seed significance attainable.")
        elif at_floor:
            note = (f"p is at the attainable floor {floor:.5f}: all {n} seeds "
                    "favour the same model.")
        out.update(statistic=float(stat), p_value=float(p),
                   floor_reached=at_floor, note=note)
    except ValueError as exc:  # all-zero differences
        out.update(statistic=float("nan"), p_value=float("nan"),
                   floor_reached=False, note=str(exc))
    return out


def holm_bonferroni(
    p_values: Sequence[float], labels: Sequence[str] | None = None, alpha: float = 0.05
) -> list[dict[str, Any]]:
    """Holm-Bonferroni step-down correction across a family of tests.

    Returns raw and adjusted p for every member, in the input order, so the
    ablation table can show both columns as section 2.6 requires.
    """
    p = np.asarray(p_values, dtype=float)
    labels = list(labels) if labels is not None else [str(i) for i in range(len(p))]
    m = len(p)
    order = np.argsort(np.where(np.isnan(p), np.inf, p))
    adj = np.full(m, np.nan)
    running = 0.0
    for rank, idx in enumerate(order):
        if np.isnan(p[idx]):
            continue
        val = (m - rank) * p[idx]
        running = max(running, val)  # enforce monotonicity
        adj[idx] = min(1.0, running)
    return [
        {
            "label": labels[i],
            "p_raw": float(p[i]),
            "p_adjusted": float(adj[i]),
            "reject_at_alpha": bool(adj[i] < alpha) if not np.isnan(adj[i]) else False,
            "alpha": alpha,
            "family_size": m,
        }
        for i in range(m)
    ]


# ---------------------------------------------------------------------------
# Pooled paired bootstrap: the instrument with power.
#
# Why this exists. ``wilcoxon_across_seeds`` has an attainable floor of
# ``2**(1-n)``, so at the six seeds E4 can afford the smallest two-sided p it
# can return is 0.03125. Holm across the six components the manuscript claims
# then needs 6 x 0.03125 = 0.1875, and *no* ablation result can be significant
# however large and however unanimous the effect. That is a property of the
# test, not of the data.
#
# The bootstrap has no such floor: its resolution is 1/n_boot. Resampling test
# molecules also addresses the question a reviewer actually asks -- "would this
# gap survive a different sample of molecules?" -- whereas the Wilcoxon asks
# "would it survive a different random seed?". Both are worth reporting; only
# one of them can clear a multiplicity correction at n=6.
#
# Pairing is within seed and never across. On S3 the split is seed-dependent
# (different seeds hold out different building blocks, so n_test ranges over
# 150,318-153,204 molecules with prevalences 0.0314-0.0369), so arms at the
# same seed share molecules and arms at different seeds do not. Each seed is
# therefore resampled inside its own test set, and the per-draw deltas are
# averaged across seeds.
# ---------------------------------------------------------------------------


def _arm_prep(y: np.ndarray, score: np.ndarray, micro: bool = True) -> tuple[np.ndarray, np.ndarray, int]:
    """Sort one arm's scores once, so a bootstrap loop only re-indexes weights."""
    rep = y.shape[1] if (micro and y.ndim > 1) else 1
    yf = y.reshape(-1).astype(np.float64)
    sf = score.reshape(-1).astype(np.float64)
    order = np.argsort(-sf, kind="stable")
    n_mol = y.shape[0]
    return yf[order], (np.arange(yf.shape[0]) // rep)[order], n_mol


def ap_bootstrap_draws(
    y: np.ndarray, score: np.ndarray, n_boot: int = 2_000, seed: int = 42,
    micro: bool = True,
) -> np.ndarray:
    """``n_boot`` molecule-resampled APs for one arm.

    Drawn from ``default_rng(seed)``, so calling this for two arms of the same
    seed with the same ``seed`` reproduces the *same* molecule resamples --
    which is what makes the comparison paired. Every arm at a given seed must
    be passed the same ``seed`` or the pairing is silently lost.
    """
    y_sorted, mol_of_entry, n_mol = _arm_prep(y, score, micro)
    rng = np.random.default_rng(seed)
    probs = np.full(n_mol, 1.0 / n_mol)
    out = np.empty(n_boot)
    for i in range(n_boot):
        counts = rng.multinomial(n_mol, probs)
        out[i] = _ap_from_sorted(y_sorted, counts[mol_of_entry].astype(np.float64))
    return out


def pooled_paired_bootstrap(
    draws_a: Sequence[np.ndarray], draws_b: Sequence[np.ndarray],
    obs_a: Sequence[float], obs_b: Sequence[float],
    ci: float = 0.95,
) -> dict[str, Any]:
    """CI and p for the mean-over-seeds paired AP delta ``a - b``.

    ``draws_a[i]`` and ``draws_b[i]`` must come from ``ap_bootstrap_draws``
    called with the *same* seed on seed ``i``'s test set, so that each draw
    index corresponds to one shared molecule resample.

    The p-value is the doubled tail proportion. Its resolution is ``1/n_boot``,
    reported as ``min_resolvable_p`` so a p sitting at the floor is read as
    "no draw crossed zero" rather than as an exact number. ``boot_mean`` is
    returned next to ``delta`` so bootstrap bias is visible rather than hidden
    inside the interval.

    What this does and does not cover: molecule sampling, yes, in each seed's
    own test set; seed-to-seed training variance, no -- the runs are fixed
    replicates whose deltas are averaged. ``wilcoxon_across_seeds`` is the
    companion that addresses seed variance, and both belong in the table.
    """
    if len(draws_a) != len(draws_b) or not draws_a:
        raise ValueError("need one matched draw vector per seed, and at least one seed")
    n_boot = {len(d) for d in list(draws_a) + list(draws_b)}
    if len(n_boot) != 1:
        raise ValueError(f"draw vectors differ in length: {sorted(n_boot)}")
    nb = n_boot.pop()

    d = np.mean([np.asarray(a) - np.asarray(b) for a, b in zip(draws_a, draws_b)], axis=0)
    obs = float(np.mean(np.asarray(obs_a, dtype=float) - np.asarray(obs_b, dtype=float)))
    lo_q = (1 - ci) / 2
    lo, hi = float(np.quantile(d, lo_q)), float(np.quantile(d, 1 - lo_q))
    frac_gt, frac_lt = float(np.mean(d > 0)), float(np.mean(d < 0))
    # Ties count on BOTH tails (>= and <=), the conservative convention. It
    # also keeps the degenerate case honest: comparing an arm with itself gives
    # every draw a delta of exactly zero, and that must return p=1, not the
    # resolution floor -- which is what the strict > / < form returned.
    p = min(1.0, 2.0 * min(float(np.mean(d >= 0)), float(np.mean(d <= 0))))
    floor = 1.0 / nb
    return {
        "n_seeds_pooled": len(draws_a),
        "delta": obs,
        "boot_mean": float(d.mean()),
        "boot_sd": float(d.std(ddof=1)),
        "ci_lo": lo,
        "ci_hi": hi,
        "frac_favouring_a": frac_gt,
        "frac_favouring_b": frac_lt,
        "p_value": floor if p == 0.0 else p,
        "p_at_floor": bool(p == 0.0),
        "min_resolvable_p": float(2.0 * floor),
        "n_boot": nb,
        "verdict": verdict_from_ci(obs, lo, hi),
    }
