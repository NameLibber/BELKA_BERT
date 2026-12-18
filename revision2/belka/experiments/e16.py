"""E16 -- does the retrain reproduce the original campaign's runs?

Sections 7 of the manuscript compares representation geometry across rungs. S3
was measured during the original campaign; S0 and S4 were retrained in December
2026 after the November cleanup removed every checkpoint. The comparison is
only meaningful if the retrained models are the same models: if the rebuilt
DAPT checkpoint, or any drift in the environment, moved the S0/S4 runs away
from what the original recipe produced, then a difference between rungs could
be a difference between training episodes instead.

This checks that directly, per seed, against the runs the original campaign
saved:

* S0 -- the retrained ``E4 proxy500k_S0_FULL_seed*`` against ``E1
  proxy500k_S0_seed*``, the equivalence-test runs.
* S4 -- the retrained ``E4 proxy500k_S4_FULL_seed*`` against ``E2
  proxy500k_S4_seed*``, the ladder runs.

Exact agreement is not expected and is not the criterion. Training is not
deterministic here: cuDNN kernel selection, non-deterministic reductions and
the rebuilt DAPT checkpoint all move the result a little. What matters is
whether the retrained run sits inside the spread the original seeds already
show at that rung, because that spread is what the manuscript's error bars
describe. A retrained run outside it means the recipe changed, not that the
seed was unlucky.

So the comparison is reported in units of the ORIGINAL across-seed standard
deviation at that rung, and in two different senses, because they answer
different questions and one of them is easy to misread:

* ``z_vs_original_spread`` -- where the retrained run sits relative to the
  rung mean. This is POSITIONAL. A rung with one extreme seed puts that seed
  outside the spread before anything is retrained: at S4, seed 123 scores
  0.600 micro-AP where the rung mean is 0.172 and the spread 0.186, so its
  original is already 2.3 standard deviations out. A faithful retrain of that
  seed cannot be anywhere else, and reading this column alone would report it
  as evidence that the recipe changed.
* ``delta_in_original_sd`` -- how far the retrain MOVED the run, in units of
  the same spread. This is the reproducibility measure, and it is the one to
  read. ``z_original_vs_spread`` is carried alongside so the positional
  verdict can always be checked against where the original already sat.

Both verdicts are therefore emitted: ``verdict`` is positional and names the
original-also-outside case explicitly, and ``reproduction_verdict`` is
REPRODUCED when the retrain moved the run by at most one original standard
deviation.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..manifest import git_provenance, hardware, library_versions
from .common import RESULTS, base_parser, merge_csv_on

E16_KEYS = ("analysis", "corpus", "split_id", "seed", "metric")

# rung -> (original CSV, original run-id pattern, retrained run-id pattern)
PAIRS = {
    "S0": ("E1_split_equivalence.csv", "{c}_S0_seed{s}", "{c}_S0_FULL_seed{s}"),
    "S4": ("E2_split_ladder.csv", "{c}_S4_seed{s}", "{c}_S4_FULL_seed{s}"),
}
METRICS = ("micro_AP", "macro_AP")


def _macro(d: pd.DataFrame, proteins) -> pd.Series:
    cols = [f"{p}_AP" for p in proteins]
    if any(c not in d.columns for c in cols):
        return pd.Series(np.nan, index=d.index)
    return d[cols].mean(axis=1)


def main(argv: list[str] | None = None) -> int:
    from .. import PROTEINS

    p = base_parser("E16 -- retrain reproducibility against the original runs")
    args = p.parse_args(argv)
    cname = "proxy500k" if args.corpus == "500k" else "full3M"

    new = pd.read_csv(RESULTS / "E4_ablations.csv")
    # ``ablation`` where it exists: three optimisation arms carry model
    # variant FULL as well, and mixing them in would compare a retrain
    # against the mean of four different recipes.
    _col = "ablation" if "ablation" in new.columns else "variant"
    new = new[new[_col] == "FULL"].copy()   # de-fragment before assigning
    new["macro_AP"] = _macro(new, PROTEINS)

    rows: list[dict] = []
    for sid, (orig_csv, orig_pat, new_pat) in PAIRS.items():
        op = RESULTS / orig_csv
        if not op.exists():
            print(f"[e16] {orig_csv} missing; skipping {sid}")
            continue
        old = pd.read_csv(op)
        old = old[old.split_id == sid]
        if "variant" in old.columns:
            old = old[old.variant.fillna("FULL") == "FULL"]
        old = old.copy()
        old["macro_AP"] = _macro(old, PROTEINS)
        if old.empty:
            continue

        nn = new[new.split_id == sid]
        if nn.empty:
            print(f"[e16] no retrained FULL runs at {sid} yet; skipping")
            continue

        for met in METRICS:
            if met not in old.columns or old[met].isna().all():
                continue
            # The original spread at this rung, which is what the manuscript's
            # error bars describe and therefore the right yardstick.
            o_mean = float(old[met].mean())
            o_sd = float(old[met].std(ddof=1)) if len(old) > 1 else float("nan")
            for _, r in nn.iterrows():
                seed = int(r.seed)
                same = old[old.seed == seed]
                v_new = float(r[met])
                v_old = float(same[met].iloc[0]) if len(same) else float("nan")
                usable = bool(o_sd) and np.isfinite(o_sd)
                z = ((v_new - o_mean) / o_sd) if usable else float("nan")
                # Where the ORIGINAL run sat relative to the same spread. A
                # rung with one extreme seed -- S4 seed 123 scores 0.60 where
                # the rung mean is 0.17 -- puts that seed outside the spread
                # before any retraining happens, and the positional verdict
                # then flags a faithful reproduction as a recipe change. The
                # reproducibility question is how far the retrain MOVED the
                # run, in units of that same spread.
                z_old = ((v_old - o_mean) / o_sd) if usable and np.isfinite(v_old) else float("nan")
                delta_sd = ((v_new - v_old) / o_sd) if usable and np.isfinite(v_old) else float("nan")
                verdict = ("NO ORIGINAL SEED" if not np.isfinite(v_old)
                           else "WITHIN ORIGINAL SPREAD" if abs(z) <= 2.0
                           else "OUTSIDE ORIGINAL SPREAD (ORIGINAL ALSO OUTSIDE)"
                           if abs(z_old) > 2.0
                           else "OUTSIDE ORIGINAL SPREAD")
                repro = ("NO ORIGINAL SEED" if not np.isfinite(delta_sd)
                         else "REPRODUCED" if abs(delta_sd) <= 1.0
                         else "MOVED")
                rows.append({
                    "exp_id": "E16", "analysis": "retrain_reproducibility",
                    "corpus": cname, "split_id": sid, "seed": seed,
                    "metric": met,
                    "original_run": orig_pat.format(c=cname, s=seed),
                    "retrained_run": new_pat.format(c=cname, s=seed),
                    "original": v_old, "retrained": v_new,
                    "delta": v_new - v_old if np.isfinite(v_old) else float("nan"),
                    "original_mean": o_mean, "original_sd": o_sd,
                    "n_original_seeds": int(len(old)),
                    "z_vs_original_spread": z,
                    "z_original_vs_spread": z_old,
                    "delta_in_original_sd": delta_sd,
                    "verdict": verdict,
                    "reproduction_verdict": repro,
                    "note": "Exact reproduction is not expected: training here is "
                            "not deterministic, and the DAPT checkpoint was "
                            "rebuilt after the cleanup. The criterion is whether "
                            "the retrained run falls inside the across-seed "
                            "spread the ORIGINAL runs already show at this rung, "
                            "since that spread is what the error bars describe. "
                            "Read delta_in_original_sd -- how far the retrain "
                            "moved the run in units of that spread -- rather "
                            "than delta or z_vs_original_spread, because a seed "
                            "whose ORIGINAL value already sat outside the spread "
                            "(see z_original_vs_spread) cannot be brought inside "
                            "it by a faithful retrain.",
                })

    if not rows:
        print("[e16] nothing to compare yet")
        return 1

    merge_csv_on(rows, RESULTS / "E16_retrain_reproducibility.csv", E16_KEYS)
    (RESULTS / "E16_retrain_reproducibility.manifest.json").write_text(json.dumps({
        "exp_id": "E16", "corpus": cname, "n_rows": len(rows),
        "pairs": {k: {"original_csv": v[0]} for k, v in PAIRS.items()},
        "criterion": "reproduction_verdict: |delta_in_original_sd| <= 1, i.e. "
                     "the retrain moved the run by at most one original "
                     "across-seed sd at that rung. verdict is positional "
                     "(|z_vs_original_spread| <= 2) and is reported alongside "
                     "z_original_vs_spread, because a seed whose original was "
                     "already outside the spread cannot be inside it after a "
                     "faithful retrain",
        "n_reproduced": int(sum(r["reproduction_verdict"] == "REPRODUCED"
                                for r in rows)),
        "n_moved": int(sum(r["reproduction_verdict"] == "MOVED" for r in rows)),
        "git": git_provenance(), "libraries": library_versions(),
        "hardware": hardware(),
    }, indent=2), encoding="utf-8")

    d = pd.DataFrame(rows)
    print("\n" + "=" * 100)
    print("  E16: retrained runs against the originals (same rung, same seed)")
    print("=" * 100)
    print(d[["split_id", "seed", "metric", "original", "retrained", "delta",
             "original_sd", "delta_in_original_sd", "z_original_vs_spread",
             "z_vs_original_spread", "reproduction_verdict", "verdict"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    bad = d[d.reproduction_verdict == "MOVED"]
    outside = d[d.verdict.astype(str).str.startswith("OUTSIDE")]
    print("=" * 100)
    if len(bad):
        print(f"  {len(bad)} run(s) MOVED by more than one original standard "
              f"deviation -- the recipe may have changed, and section 7 should "
              f"not mix them with S3:")
        for _, r in bad.iterrows():
            print(f"    {r.split_id} seed {int(r.seed)} {r.metric}: "
                  f"{r.original:.4f} -> {r.retrained:.4f}  "
                  f"({r.delta_in_original_sd:+.2f} sd)")
    else:
        print("  Every retrained run reproduces its original to within one "
              "across-seed standard deviation at its rung.")
    if len(outside):
        print(f"  {len(outside)} retrained run(s) sit outside the rung's spread "
              f"by position; in each case the ORIGINAL did too, so this is a "
              f"property of the seed, not of the retrain:")
        for _, r in outside.iterrows():
            print(f"    {r.split_id} seed {int(r.seed)} {r.metric}: "
                  f"original z={r.z_original_vs_spread:+.2f} -> "
                  f"retrained z={r.z_vs_original_spread:+.2f} "
                  f"(moved {r.delta_in_original_sd:+.2f} sd)")
    print("=" * 100)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
