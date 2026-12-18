"""E17 -- does residual structural leakage explain the hardest rung's variance?

E6b reports that the deep model's advantage over a classical baseline is not
unanimous across seeds at S4, and that the across-seed standard deviation there
is an order of magnitude larger than at S0. The manuscript currently treats
that as a limit on what the rung can resolve: a small test set, high variance,
read nothing from it.

E15 measured something that suggests a less innocent reading. S3 and S4 hold
building blocks out by IDENTITY, so a held-out block whose ECFP4 is identical
to a trained block is structurally present in training anyway, and the fraction
of test molecules containing such a block varies from seed to seed because the
held-out set is drawn at random.

This experiment asks whether that variation is what the variance IS. For each
seed at a rung it pairs the fraction of test molecules carrying a twinned block
against that seed's measured performance, and reports the rank correlation.

Three controls, because the obvious objections all have to be answered before
this means anything:

* **Prevalence.** Average precision is bounded below by the positive rate, so a
  seed with more positives scores higher for free. The correlation is therefore
  reported against LIFT (AP divided by prevalence) as well as against AP, and
  the leak fraction's correlation with prevalence itself is reported so a
  reader can see whether the two travel together.
* **Geometry.** Seeds differ slightly in test-set size and training-set size.
  Both are correlated against performance so their strength can be compared
  with the leak's.
* **Outliers.** One S4 seed scores far above the rest. Spearman is used rather
  than Pearson because it depends only on ranks, and a leave-one-out sweep is
  reported so a result resting on a single seed cannot hide.

If the correlation holds, the consequence is not that S4 is noisy. It is that
S4 is optimistic in proportion to a quantity we can measure, and that a split
which holds out identifiers rather than structures is unreliable in a
predictable direction.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..manifest import git_provenance, hardware, library_versions
from .common import RESULTS, base_parser, merge_csv_on

E17_KEYS = ("analysis", "corpus", "split_id", "target", "predictor")


def _spearman(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    from scipy import stats
    if a.nunique() < 2 or b.nunique() < 2:
        return float("nan"), float("nan")
    r, p = stats.spearmanr(a, b)
    return float(r), float(p)


def _partial_spearman(x, y, z) -> float:
    """Rank correlation of x and y with z held constant.

    Reported because a raw correlation can be suppressed as well as inflated
    by a third variable, and both happen here: at S4 the raw and partial
    estimates agree, while at S3 a null raw correlation becomes large once
    prevalence is controlled. With eight seeds and one control the partial has
    five degrees of freedom, so it is recorded as a diagnostic and is not
    strong enough to carry a claim on its own. It is in the table so a reader
    can see the same thing we did rather than only the estimate that suits.
    """
    from scipy import stats
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    rxy = np.corrcoef(rx, ry)[0, 1]
    rxz = np.corrcoef(rx, rz)[0, 1]
    ryz = np.corrcoef(ry, rz)[0, 1]
    denom = np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    return float((rxy - rxz * ryz) / denom) if denom > 1e-12 else float("nan")


def main(argv: list[str] | None = None) -> int:
    p = base_parser("E17 -- structural leak against per-seed performance")
    p.add_argument("--splits", default="S3,S4")
    args = p.parse_args(argv)
    cname = "proxy500k" if args.corpus == "500k" else "full3M"
    sids = [s.strip() for s in args.splits.split(",") if s.strip()]

    leak = pd.read_csv(RESULTS / "E15_structural_leak.csv")
    leak = leak[leak.corpus == cname]
    perf = pd.read_csv(RESULTS / "E2_split_ladder.csv")
    perf = perf[perf.corpus == cname]

    rows: list[dict] = []
    for sid in sids:
        lk = leak[leak.split_id == sid]
        pf = perf[perf.split_id == sid]
        if lk.empty or pf.empty:
            print(f"[e17] {sid}: missing leak or performance rows; skipping")
            continue
        m = lk[["seed", "frac_test_molecules_affected",
                "n_held_with_identical_trained_twin", "n_test"]].merge(
            pf[["seed", "micro_AP", "micro_prevalence", "n_train"]], on="seed")
        if len(m) < 4:
            print(f"[e17] {sid}: only {len(m)} paired seed(s); skipping")
            continue
        m = m.copy()
        m["lift"] = m.micro_AP / m.micro_prevalence

        targets = {"micro_AP": m.micro_AP, "micro_AP_lift": m.lift}
        preds = {
            "frac_test_molecules_affected": m.frac_test_molecules_affected,
            "n_test": m.n_test,
            "n_train": m.n_train,
            "micro_prevalence": m.micro_prevalence,
        }
        for tname, tv in targets.items():
            for pname, pv in preds.items():
                if pname == "micro_prevalence" and tname == "micro_AP_lift":
                    pass  # still informative: does the floor track the leak?
                r, pval = _spearman(pv, tv)
                loo_lo = loo_hi = float("nan")
                if np.isfinite(r) and len(m) > 4:
                    vals = []
                    for s in m.seed:
                        sub = m[m.seed != s]
                        rr, _ = _spearman(sub[pv.name], sub[tv.name])
                        if np.isfinite(rr):
                            vals.append(rr)
                    if vals:
                        loo_lo, loo_hi = float(min(vals)), float(max(vals))
                pr_prev = pr_ntest = float("nan")
                if pname == "frac_test_molecules_affected":
                    pr_prev = _partial_spearman(pv, tv, m.micro_prevalence)
                    pr_ntest = _partial_spearman(pv, tv, m.n_test)
                rows.append({
                    "exp_id": "E17", "analysis": "leak_vs_performance",
                    "corpus": cname, "split_id": sid,
                    "target": tname, "predictor": pname,
                    "n_seeds": int(len(m)), "spearman_rho": r, "p_value": pval,
                    "partial_rho_given_prevalence": pr_prev,
                    "partial_rho_given_ntest": pr_ntest,
                    "loo_rho_min": loo_lo, "loo_rho_max": loo_hi,
                    "seeds": ",".join(str(int(s)) for s in sorted(m.seed)),
                    "note": "Rank correlation across seeds at one rung. Read the "
                            "micro_AP_lift target, not micro_AP: average "
                            "precision is bounded below by prevalence, so the "
                            "lift target removes the one mechanism that would "
                            "produce this correlation without any leakage. "
                            "loo_rho_min/max are the extremes over "
                            "leave-one-seed-out refits, so a correlation resting "
                            "on a single seed is visible here.",
                })

    if not rows:
        print("[e17] nothing computed")
        return 1

    merge_csv_on(rows, RESULTS / "E17_leak_vs_performance.csv", E17_KEYS)
    (RESULTS / "E17_leak_vs_performance.manifest.json").write_text(json.dumps({
        "exp_id": "E17", "corpus": cname, "splits": sids, "n_rows": len(rows),
        "method": "Spearman rank correlation across seeds within a rung, with "
                  "leave-one-seed-out extremes",
        "controls": ["lift target removes the prevalence floor",
                     "n_test and n_train reported as competing predictors",
                     "rank-based statistic and LOO sweep guard against outliers"],
        "git": git_provenance(), "libraries": library_versions(),
        "hardware": hardware(),
    }, indent=2), encoding="utf-8")

    d = pd.DataFrame(rows)
    for sid in sids:
        g = d[d.split_id == sid]
        if g.empty:
            continue
        print("\n" + "=" * 94)
        print(f"  E17 {sid}: what predicts this seed's performance? "
              f"(n={int(g.n_seeds.iloc[0])} seeds)")
        print("=" * 94)
        print(g[["target", "predictor", "spearman_rho", "p_value",
                 "loo_rho_min", "loo_rho_max",
                 "partial_rho_given_prevalence"]]
              .to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print("=" * 94)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
