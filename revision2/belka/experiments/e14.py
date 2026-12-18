"""E14 -- every trained arm against the retrieval floor, paired within seed.

E13 measures what a parameter-free similarity-weighted k-NN over ECFP4 scores
at each rung of the ladder. This joins that floor to the trained arms and asks
the only question that matters afterwards: at each rung, does the learning buy
anything over the lookup?

The join is per (split_id, seed), never per rung mean. A rung mean hides the
thing the campaign cares about, because S3 and S4 draw a different split for
every seed: two arms at the same rung and the same seed are scored on exactly
the same test molecules, and two arms at the same rung and different seeds are
not. So the delta is formed within seed and the dual standard is applied -- an
effect counts when the mean is non-zero AND the per-seed direction is unanimous.

What this is for. The paper's claim is that what you conclude about modality
value is a function of your split. E6b establishes that the deep-minus-classical
gap decays 16x across the ladder. On its own that is a statement about two
learned models, and a reader can accept it while still believing both models
learned chemistry and merely lost their edge. The floor removes that reading:
it says how much of each arm's number at each rung was available without
learning anything at all. A rung where a trained arm does not clear the floor
is a rung where that arm's reported performance is a lookup.

Reading notes:

* Both micro-AP and macro-AP are reported, because E6b's own S4 row records
  them disagreeing in sign and this comparison inherits that. Where they
  disagree the row says so rather than the text picking the convenient one.
* Deltas are in AP, not lift, because the arms share a test set within a seed
  and therefore share a prevalence exactly. Prevalence is still in the row
  (campaign rule 4) so the AP is never read naked.
* ``note`` carries CONTRADICTS-PAPER-CLAIM wherever an arm sits at or below the
  floor, per campaign rule 6.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..manifest import git_provenance, hardware, library_versions
from .common import RESULTS, base_parser, merge_csv_on

E14_KEYS = ("analysis", "corpus", "split_id", "arm", "metric")

# Where each rung's deep arm lives. E1 built S0/S1 for the equivalence test,
# E2 built the S2/S3/S4 ladder. Same architecture, same recipe.
DEEP_SOURCES = [("E1_split_equivalence.csv", {"S0", "S1"}),
                ("E2_split_ladder.csv", {"S2", "S3", "S4"})]


def _load(fname: str) -> pd.DataFrame:
    d = pd.read_csv(RESULTS / fname)
    for c in ("split_id", "seed", "micro_AP"):
        if c not in d.columns:
            raise SystemExit(f"{fname}: expected column {c!r}; got {list(d.columns)[:12]}")
    return d


def _filter_corpus(d: pd.DataFrame, cname: str, fname: str) -> pd.DataFrame:
    """Keep this corpus's rows, tolerating a null ``corpus`` column.

    E1 and E4 wrote their CSVs with ``corpus`` unset, so a plain equality test
    silently drops every row and the experiment reports a table with a whole
    rung missing rather than raising. The corpus is recoverable from the
    ``run_id`` prefix, which every row carries, so that is the fallback -- and
    an empty result after filtering is now an error, not a quiet gap.
    """
    before = len(d)
    col = d["corpus"] if "corpus" in d.columns else pd.Series(np.nan, index=d.index)
    known = col.notna()
    from_id = d["run_id"].astype(str).str.split("_").str[0] if "run_id" in d.columns else None
    if from_id is None:
        keep = known & (col == cname)
    else:
        keep = np.where(known, col == cname, from_id == cname)
    out = d[keep]
    if out.empty and before:
        raise SystemExit(
            f"{fname}: all {before} row(s) filtered out for corpus {cname!r}. "
            f"corpus column populated on {int(known.sum())}/{before} rows; "
            f"run_id prefixes seen: {sorted(set(from_id)) if from_id is not None else 'n/a'}")
    return out


def _macro(d: pd.DataFrame, proteins: tuple[str, ...]) -> pd.Series:
    """Unweighted mean of the per-target APs -- E6b's definition of macro."""
    cols = [f"{p}_AP" for p in proteins]
    missing = [c for c in cols if c not in d.columns]
    if missing:
        return pd.Series(np.nan, index=d.index)
    return d[cols].mean(axis=1)


def main(argv: list[str] | None = None) -> int:
    from .. import PROTEINS

    p = base_parser("E14 -- trained arms against the E13 retrieval floor")
    p.add_argument("--k", type=int, default=25,
                   help="which E13 neighbourhood size to compare against when "
                        "the floor has been computed for several")
    args = p.parse_args(argv)
    cname = "proxy500k" if args.corpus == "500k" else "full3M"

    floor = _filter_corpus(_load("E13_retrieval_floor.csv"), cname,
                           "E13_retrieval_floor.csv")
    if floor.empty:
        raise SystemExit("E13_retrieval_floor.csv has no rows for this corpus; run e13 first")

    # --- assemble every trained arm as (split_id, seed, arm, micro_AP, macro_AP)
    arms: list[pd.DataFrame] = []

    cls = _filter_corpus(_load("E6_classical_baselines.csv"), cname,
                         "E6_classical_baselines.csv")
    cls = cls.assign(arm=cls["variant"], macro_AP=_macro(cls, PROTEINS))
    arms.append(cls[["split_id", "seed", "arm", "micro_AP", "macro_AP",
                     "micro_prevalence"]])

    for fname, sids in DEEP_SOURCES:
        try:
            d = _load(fname)
        except SystemExit:
            print(f"[e14] {fname} unreadable; skipping its rungs")
            continue
        d = _filter_corpus(d, cname, fname)
        d = d[d.split_id.isin(sids)]
        if "variant" in d.columns:
            d = d[d.variant.fillna("FULL") == "FULL"]
        if d.empty:
            continue
        d = d.assign(arm="deep", macro_AP=_macro(d, PROTEINS))
        arms.append(d[["split_id", "seed", "arm", "micro_AP", "macro_AP",
                       "micro_prevalence"]])

    trained = pd.concat(arms, ignore_index=True).dropna(subset=["micro_AP"])
    trained["seed"] = trained["seed"].astype(int)

    # E13's CSV is keyed on k, so a sensitivity sweep leaves several rows per
    # (split_id, seed). Merging on (split_id, seed) alone would then duplicate
    # every trained arm once per k and quietly inflate the table, so one k is
    # selected here and recorded in the output.
    if "k" in floor.columns and floor.k.nunique() > 1:
        ks = sorted(floor.k.unique())
        chosen = args.k if args.k in ks else min(ks, key=lambda v: abs(v - 25))
        print(f"[e14] E13 holds k in {ks}; comparing against k={chosen}")
        floor = floor[floor.k == chosen]
    floor_k = int(floor.k.iloc[0]) if "k" in floor.columns and len(floor) else -1

    f = floor.assign(seed=floor.seed.astype(int))[
        ["split_id", "seed", "micro_AP", "macro_AP", "micro_prevalence",
         "max_tanimoto_median"]].rename(columns={
            "micro_AP": "floor_micro_AP", "macro_AP": "floor_macro_AP",
            "micro_prevalence": "floor_prevalence"})

    j = trained.merge(f, on=["split_id", "seed"], how="inner")
    if j.empty:
        raise SystemExit("no (split_id, seed) pairs shared between E13 and the trained arms")

    # The two tables must agree on prevalence, because within a seed they are
    # scored on the same test molecules. A mismatch means the join lined up
    # rows from different splits and every delta below would be meaningless.
    bad = j[~np.isclose(j.micro_prevalence, j.floor_prevalence, atol=1e-6)]
    if len(bad):
        raise SystemExit(
            f"prevalence disagrees on {len(bad)} joined row(s) -- the arms and the "
            f"floor are not on the same test set; refusing to report deltas.\n"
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
            unanimous = bool(n_above == n or n_above == 0)
            clears = bool(delta.mean() > 0 and n_above == n)
            note = ""
            if not clears:
                note = ("CONTRADICTS-PAPER-CLAIM: this arm does not clear a "
                        "parameter-free nearest-neighbour lookup on the same "
                        "ECFP4 bits at this rung "
                        + (f"(mean {delta.mean():+.4f}, {n_above}/{n} seeds above)."
                           if n else "."))
            rows.append({
                "exp_id": "E14", "analysis": "arm_vs_retrieval_floor",
                "corpus": cname, "split_id": sid, "arm": arm, "metric": metric,
                "n_paired_seeds": n, "seeds": ",".join(str(s) for s in sorted(g.seed)),
                "arm_score": float(g[metric].mean()),
                "floor_score": float(g[fcol].mean()),
                "delta": float(delta.mean()),
                "delta_sd_across_seeds": float(delta.std(ddof=1)) if n > 1 else float("nan"),
                "seeds_above_floor": n_above, "unanimous": unanimous,
                "clears_floor": clears,
                "per_seed_delta": ";".join(f"{d:+.4f}" for d in delta),
                "min_attainable_wilcoxon_p": float(2.0 ** (1 - n)) if n else float("nan"),
                "micro_prevalence": float(g.micro_prevalence.mean()),
                "max_tanimoto_median": float(g.max_tanimoto_median.mean()),
                "floor_k": floor_k,
                "pairing": "within (split_id, seed): the floor and the arm are "
                           "scored on identical test molecules, verified by "
                           "requiring their prevalence to match",
                "note": note,
            })

    merge_csv_on(rows, RESULTS / "E14_floor_comparison.csv", E14_KEYS)
    (RESULTS / "E14_floor_comparison.manifest.json").write_text(json.dumps({
        "exp_id": "E14", "corpus": cname, "n_rows": len(rows),
        "floor": "E13 similarity-weighted k-NN over ECFP4 Tanimoto, no fitted "
                 "parameters, against each run's own training split",
        "deep_sources": {f: sorted(s) for f, s in DEEP_SOURCES},
        "classical_source": "E6_classical_baselines.csv",
        "macro_definition": "unweighted mean of per-target APs (E6b's definition)",
        "dual_standard": "an arm clears the floor only when the mean delta is "
                         "positive AND every seed agrees",
        "git": git_provenance(), "libraries": library_versions(),
        "hardware": hardware(),
    }, indent=2), encoding="utf-8")

    d = pd.DataFrame(rows)
    order = ["S0", "S1", "S2", "S3", "S4"]
    for metric in ("micro_AP", "macro_AP"):
        g = d[d.metric == metric].copy()
        g["o"] = g.split_id.map({s: i for i, s in enumerate(order)})
        g = g.sort_values(["o", "arm"])
        print("\n" + "=" * 104)
        print(f"  E14: trained arms minus the parameter-free retrieval floor ({metric})")
        print("=" * 104)
        print(g[["split_id", "arm", "n_paired_seeds", "arm_score", "floor_score",
                 "delta", "delta_sd_across_seeds", "seeds_above_floor",
                 "clears_floor", "micro_prevalence", "max_tanimoto_median"]
                ].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n" + "=" * 104)
    fails = d[~d.clears_floor]
    if len(fails):
        print("  Arms that do NOT clear a lookup table:")
        for _, r in fails.iterrows():
            print(f"    {r.split_id} {r.arm:9s} {r.metric:9s} "
                  f"{r.delta:+.4f}  ({r.seeds_above_floor}/{r.n_paired_seeds} seeds above)")
    else:
        print("  Every arm clears the floor at every rung.")
    print("=" * 104)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
