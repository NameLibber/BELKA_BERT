"""E18 -- is the retrieval floor an artefact of choosing k = 25?

E13 fixes the neighbourhood size at k = 25 and E14 reads every trained arm
against the floor that choice produces. The conclusions that follow are strong
ones -- at S0 and S1 neither classical baseline clears a parameter-free lookup
-- and they rest on a number nobody derived. A referee is entitled to ask what
happens at k = 1 or k = 100, and the honest answer has to be measured, not
asserted.

So this re-runs the E14 comparison once per k that E13 holds and reports two
things:

* the floor itself as a function of k, per rung; and
* whether any **verdict** moves. A verdict is the dual standard E14 applies:
  an arm clears the floor only when the mean delta is positive AND every seed
  agrees. If those verdicts are constant over k spanning two orders of
  magnitude, the paper's claims do not depend on the tuning constant. If one
  flips, the paper has to say at which k it flips and why.

What this experiment does NOT do is pick a better k. The floor is a null
hypothesis, not a competitor, and tuning it to be as strong as possible would
turn it into one. k = 25 stays the headline because it was fixed before the
comparison was run; everything here is a robustness check on that choice.

Nothing is retrained. E13 has already written one floor per (rung, seed, k),
and this reads those rows.

### Divergence guard

The arm-assembly and delta logic below mirror E14. Mirrored code drifts, so at
k = 25 -- the one k both experiments cover -- every verdict produced here is
compared against the corresponding row of ``E14_floor_comparison.csv`` and any
disagreement is a hard failure. A sensitivity analysis that quietly stopped
agreeing with the table it defends would be worse than no sensitivity analysis.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..manifest import git_provenance, hardware, library_versions
from .common import RESULTS, base_parser, merge_csv_on, save_csv
from .e14 import DEEP_SOURCES, _filter_corpus, _load, _macro

E18_KEYS = ("analysis", "corpus", "split_id", "arm", "metric", "k")
LADDER = ["S0", "S1", "S2", "S3", "S4"]
HEADLINE_K = 25

# k = 1 is reported but excluded from the headline stability count, and the
# reason was stated in E13's design before any of this was run: a single
# neighbour's label is 0 or 1, so the predicted score takes one of two values
# and average precision becomes a function of tie-breaking rather than of
# ranking. The sweep confirms the prediction rather than discovering it -- the
# floor collapses from 0.690 to 0.295 micro-AP at S0 -- so a verdict that
# holds everywhere except k = 1 is reported as stable over the usable range,
# with the exclusion named in the row rather than applied silently.
DEGENERATE_K = {1}


def assemble_arms(cname: str, proteins) -> pd.DataFrame:
    """Every trained arm as (split_id, seed, arm, micro_AP, macro_AP).

    Mirrors ``e14.main``'s assembly; the k = 25 cross-check at the end of this
    module is what keeps the mirror honest.
    """
    arms: list[pd.DataFrame] = []

    cls = _filter_corpus(_load("E6_classical_baselines.csv"), cname,
                         "E6_classical_baselines.csv")
    cls = cls.assign(arm=cls["variant"], macro_AP=_macro(cls, proteins))
    arms.append(cls[["split_id", "seed", "arm", "micro_AP", "macro_AP",
                     "micro_prevalence"]])

    for fname, sids in DEEP_SOURCES:
        try:
            d = _load(fname)
        except SystemExit:
            print(f"[e18] {fname} unreadable; skipping its rungs")
            continue
        d = _filter_corpus(d, cname, fname)
        d = d[d.split_id.isin(sids)]
        if "variant" in d.columns:
            d = d[d.variant.fillna("FULL") == "FULL"]
        if d.empty:
            continue
        d = d.assign(arm="deep", macro_AP=_macro(d, proteins))
        arms.append(d[["split_id", "seed", "arm", "micro_AP", "macro_AP",
                       "micro_prevalence"]])

    trained = pd.concat(arms, ignore_index=True).dropna(subset=["micro_AP"])
    trained["seed"] = trained["seed"].astype(int)
    return trained


def compare_at_k(trained: pd.DataFrame, floor_k: pd.DataFrame, k: int,
                 cname: str) -> list[dict]:
    """E14's comparison, for one neighbourhood size."""
    f = floor_k.assign(seed=floor_k.seed.astype(int))[
        ["split_id", "seed", "micro_AP", "macro_AP", "micro_prevalence",
         "max_tanimoto_median", "frac_test_with_identical_train_neighbour"]
    ].rename(columns={"micro_AP": "floor_micro_AP",
                      "macro_AP": "floor_macro_AP",
                      "micro_prevalence": "floor_prevalence"})

    j = trained.merge(f, on=["split_id", "seed"], how="inner")
    if j.empty:
        return []

    # Same guard as E14: within a seed the arm and the floor see the same test
    # molecules, so their prevalence is the same number. If it is not, the join
    # lined up rows from different splits.
    bad = j[~np.isclose(j.micro_prevalence, j.floor_prevalence, atol=1e-6)]
    if len(bad):
        raise SystemExit(
            f"k={k}: prevalence disagrees on {len(bad)} joined row(s); "
            f"refusing to report deltas.\n"
            f"{bad[['split_id', 'seed', 'arm', 'micro_prevalence', 'floor_prevalence']].head()}")

    rows: list[dict] = []
    for metric in ("micro_AP", "macro_AP"):
        fcol = f"floor_{metric}"
        for (sid, arm), g in j.groupby(["split_id", "arm"]):
            g = g.dropna(subset=[metric, fcol])
            if g.empty:
                continue
            delta = (g[metric] - g[fcol]).to_numpy()
            n = len(delta)
            n_above = int((delta > 0).sum())
            rows.append({
                "exp_id": "E18", "analysis": "floor_k_sensitivity",
                "corpus": cname, "split_id": sid, "arm": arm, "metric": metric,
                "k": int(k), "n_paired_seeds": n,
                "seeds": ",".join(str(s) for s in sorted(g.seed)),
                "arm_score": float(g[metric].mean()),
                "floor_score": float(g[fcol].mean()),
                "delta": float(delta.mean()),
                "delta_sd_across_seeds": float(delta.std(ddof=1)) if n > 1 else float("nan"),
                "seeds_above_floor": n_above,
                "unanimous": bool(n_above == n or n_above == 0),
                "clears_floor": bool(delta.mean() > 0 and n_above == n),
                "per_seed_delta": ";".join(f"{d:+.4f}" for d in delta),
                "micro_prevalence": float(g.micro_prevalence.mean()),
                "max_tanimoto_median": float(g.max_tanimoto_median.mean()),
                "frac_identical_neighbour": float(
                    g.frac_test_with_identical_train_neighbour.mean()),
                "is_headline_k": bool(int(k) == HEADLINE_K),
                "note": "",
            })
    return rows


def _crosscheck_against_e14(rows: list[dict], cname: str) -> str:
    """At k = 25 this must reproduce E14 exactly. Mirrored code drifts."""
    path = RESULTS / "E14_floor_comparison.csv"
    if not path.exists():
        return "E14_floor_comparison.csv absent; cross-check skipped"
    e14 = pd.read_csv(path)
    e14 = e14[e14.corpus == cname] if "corpus" in e14.columns else e14
    if "floor_k" in e14.columns:
        e14 = e14[e14.floor_k.fillna(HEADLINE_K).astype(int) == HEADLINE_K]
    ref = {(r.split_id, r.arm, r.metric): r for r in e14.itertuples()}

    mine = [r for r in rows if r["k"] == HEADLINE_K]
    if not mine:
        return f"no k={HEADLINE_K} rows computed; cross-check skipped"

    bad: list[str] = []
    for r in mine:
        key = (r["split_id"], r["arm"], r["metric"])
        o = ref.get(key)
        if o is None:
            bad.append(f"{key}: absent from E14")
            continue
        if bool(o.clears_floor) != r["clears_floor"]:
            bad.append(f"{key}: verdict E14={o.clears_floor} E18={r['clears_floor']}")
        elif not np.isclose(float(o.delta), r["delta"], atol=5e-5):
            bad.append(f"{key}: delta E14={o.delta:+.5f} E18={r['delta']:+.5f}")
    if bad:
        raise SystemExit(
            "E18 disagrees with E14 at the shared k=25; the mirrored comparison "
            "logic has drifted and neither table can be trusted until it is "
            "reconciled:\n  " + "\n  ".join(bad))
    return (f"reproduces all {len(mine)} E14 verdicts and deltas at "
            f"k={HEADLINE_K} (atol 5e-5)")


def main(argv: list[str] | None = None) -> int:
    from .. import PROTEINS

    p = base_parser("E18 -- sensitivity of the retrieval floor to k")
    args = p.parse_args(argv)
    cname = "proxy500k" if args.corpus == "500k" else "full3M"

    floor = _filter_corpus(_load("E13_retrieval_floor.csv"), cname,
                           "E13_retrieval_floor.csv")
    if "k" not in floor.columns:
        raise SystemExit("E13_retrieval_floor.csv has no k column")
    ks = sorted(int(v) for v in floor.k.dropna().unique())
    if len(ks) < 2:
        raise SystemExit(
            f"E13 holds only k={ks}; run e13 at further k before the "
            f"sensitivity analysis means anything")
    print(f"[e18] E13 holds k in {ks}")

    trained = assemble_arms(cname, PROTEINS)

    rows: list[dict] = []
    for k in ks:
        rows += compare_at_k(trained, floor[floor.k == k], k, cname)
    if not rows:
        raise SystemExit("no (split_id, seed) pairs shared between E13 and the arms")

    check = _crosscheck_against_e14(rows, cname)
    print(f"[e18] cross-check: {check}")

    merge_csv_on(rows, RESULTS / "E18_floor_k_sensitivity.csv", E18_KEYS)

    # --- the question the experiment exists to answer -----------------------
    d = pd.DataFrame(rows)
    stab: list[dict] = []
    for (sid, arm, metric), g in d.groupby(["split_id", "arm", "metric"]):
        g = g.sort_values("k")
        verdicts = g.clears_floor.tolist()
        kvals = [int(v) for v in g.k]
        stable = len(set(verdicts)) == 1
        usable = [(k, v) for k, v in zip(kvals, verdicts) if k not in DEGENERATE_K]
        stable_usable = len({v for _, v in usable}) == 1 if usable else False
        if HEADLINE_K in kvals:
            ref = verdicts[kvals.index(HEADLINE_K)]
            flips = [k for k, v in zip(kvals, verdicts) if v != ref]
            flips_usable = [k for k, v in usable if v != ref]
        else:
            flips = []
            flips_usable = []
        stab.append({
            "exp_id": "E18", "analysis": "verdict_stability", "corpus": cname,
            "split_id": sid, "arm": arm, "metric": metric,
            "ks": ",".join(str(int(v)) for v in g.k),
            "n_k": int(len(g)),
            "verdict_at_headline_k": bool(
                g[g.k == HEADLINE_K].clears_floor.iloc[0]) if HEADLINE_K in list(g.k) else None,
            "verdict_stable_over_k": bool(stable),
            "verdict_stable_over_usable_k": bool(stable_usable),
            "usable_k": ",".join(str(k) for k, _ in usable),
            "k_where_verdict_differs": ",".join(str(v) for v in flips),
            "usable_k_where_verdict_differs": ",".join(str(v) for v in flips_usable),
            "delta_min": float(g.delta.min()), "delta_max": float(g.delta.max()),
            "delta_min_usable": float(g[~g.k.isin(DEGENERATE_K)].delta.min()),
            "delta_max_usable": float(g[~g.k.isin(DEGENERATE_K)].delta.max()),
            "delta_range": float(g.delta.max() - g.delta.min()),
            "floor_min": float(g.floor_score.min()),
            "floor_max": float(g.floor_score.max()),
            "best_k_for_floor": int(g.loc[g.floor_score.idxmax(), "k"]),
            "note": "" if stable_usable else
                    "CONTRADICTS-PAPER-CLAIM: this arm's floor verdict depends "
                    "on the neighbourhood size k within the usable range, so "
                    "the claim about it holds only at the k values where the "
                    "verdict is as reported."
                    if stable else
                    "k=1 only: the verdict is constant over the usable range "
                    "and differs only at k=1, which E13's design excluded in "
                    "advance because a single binary neighbour label makes "
                    "average precision a function of tie-breaking.",
        })
    save_csv(stab, RESULTS / "E18_verdict_stability.csv")

    s = pd.DataFrame(stab)
    unstable = s[~s.verdict_stable_over_usable_k]
    unstable_all = s[~s.verdict_stable_over_k]
    (RESULTS / "E18_floor_k_sensitivity.manifest.json").write_text(json.dumps({
        "exp_id": "E18", "corpus": cname, "k_values": ks,
        "headline_k": HEADLINE_K, "n_rows": len(rows),
        "n_verdicts": int(len(s)),
        "n_verdicts_unstable_over_k": int(len(unstable_all)),
        "n_verdicts_unstable_over_usable_k": int(len(unstable)),
        "degenerate_k_excluded": sorted(DEGENERATE_K),
        "degenerate_k_reason": "a single binary neighbour label makes average "
                               "precision a function of tie-breaking; stated "
                               "in E13's design before the sweep was run",
        "e14_crosscheck": check,
        "question": "does any arm's clears-floor verdict depend on k?",
        "dual_standard": "an arm clears the floor only when the mean delta is "
                         "positive AND every seed agrees",
        "retrained": False,
        "source": "E13_retrieval_floor.csv rows at each k; no new training",
        "git": git_provenance(), "libraries": library_versions(),
        "hardware": hardware(),
    }, indent=2), encoding="utf-8")

    # --- console report -----------------------------------------------------
    piv = d[d.metric == "micro_AP"].pivot_table(
        index="split_id", columns="k", values="floor_score", aggfunc="mean")
    piv = piv.reindex([s for s in LADDER if s in piv.index])
    print("\n" + "=" * 92)
    print("  E18: the retrieval floor (micro-AP) as a function of k")
    print("=" * 92)
    print(piv.round(4).to_string())

    for metric in ("micro_AP", "macro_AP"):
        g = d[d.metric == metric].pivot_table(
            index=["split_id", "arm"], columns="k", values="delta", aggfunc="mean")
        print("\n" + "=" * 92)
        print(f"  arm minus floor ({metric}), by k")
        print("=" * 92)
        print(g.round(4).to_string())

    usable_ks = [k for k in ks if k not in DEGENERATE_K]
    print("\n" + "=" * 92)
    if len(unstable):
        print(f"  {len(unstable)} of {len(s)} verdicts MOVE over the usable "
              f"range k in {usable_ks}:")
        for _, r in unstable.iterrows():
            print(f"    {r.split_id} {r.arm:9s} {r.metric:9s} "
                  f"headline={r.verdict_at_headline_k} differs at k="
                  f"{r.usable_k_where_verdict_differs}  "
                  f"delta {r.delta_min_usable:+.4f}..{r.delta_max_usable:+.4f}")
    else:
        print(f"  All {len(s)} verdicts are INVARIANT over k in {usable_ks}.")
    k1_only = s[s.verdict_stable_over_usable_k & ~s.verdict_stable_over_k]
    if len(k1_only):
        print(f"  A further {len(k1_only)} verdict(s) hold over {usable_ks} and "
              f"differ only at k=1, which E13 excluded in advance.")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
