"""E4 pooled statistics -- the ablation family tested with an instrument that
can actually reject.

**The problem this fixes.** ``e4.statistics`` reports, per component, six
per-seed paired bootstrap CIs plus one Wilcoxon signed-rank across seeds. The
Wilcoxon is the only across-seed test, and the smallest two-sided p the exact
test can return is ``2**(1-n)`` = 0.03125 at the six seeds E4 can afford.
Holm across the six components the manuscript claims then requires
6 x 0.03125 = 0.1875, so **no ablation result can be significant** -- not the
fingerprint branch helping in 6/6 seeds, not ``pos_weight`` hurting in 6/6.
That is a property of the test at n=6, not a statement about the data, and
reporting it without saying so would be the same class of error the original
submission was rejected for.

**What this module adds.** A pooled paired bootstrap: molecules are resampled
inside each seed's own test set, the per-draw deltas are averaged across
seeds, and the CI and p come from that pooled distribution. Resolution is
``1/n_boot``, so with 2,000 draws a two-sided p of 0.001 is reachable and
Holm over six comparisons clears alpha=0.05 at 0.006. It also answers the
question a reviewer asks out loud -- "would this gap survive a different
sample of molecules?" -- which the Wilcoxon does not address at all.

**Pairing is within seed and never across it.** On S3 the split is
seed-dependent: different seeds hold out different building blocks, so the
test sets differ in both size (150,318-153,204 molecules) and prevalence
(0.0314-0.0369). Arms at the same seed share molecules and are paired; arms at
different seeds share nothing and are not. Every arm at a given seed is drawn
from ``default_rng(seed)``, so all ten arms see the identical sequence of
molecule resamples and the deltas are genuinely paired rather than
coincidentally similar.

**The comparison family is declared, not chosen.** See
``COMPARISON_FAMILIES.md``. The family is the six components the submitted
manuscript lists as contributions -- it is fixed by the manuscript's own claim
list, which predates every run in this campaign, and not by which p-values
came out small. The three single-branch arms (``SMILES_only``, ``ECFP_only``,
``BB_only``) are reference points, not hypothesis tests about a component, so
they get CIs and no family membership. Holm over all nine is reported as well,
in rows labelled ``family=all-9``, so a reviewer who rejects the narrower
family can read the conservative numbers off the same table.

Both tests stay in the output. The bootstrap has the power; the Wilcoxon
speaks to seed variance, which the bootstrap does not cover. A component is
called real here only when the pooled CI excludes zero *and* the per-seed
direction is consistent.

Outputs ``results/E4_pooled_bootstrap.csv`` and
``results/E4_pooled_bootstrap.manifest.json``. Needs no GPU.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from ..config import ModelConfig, SplitConfig
from ..manifest import git_provenance, hardware, library_versions
from ..metrics import _weighted_ap
from ..progress import progress_bar
from ..splits import split
from ..stats import (
    ap_bootstrap_draws,
    holm_bonferroni,
    pooled_paired_bootstrap,
    wilcoxon_across_seeds,
)
from .common import RESULTS, base_parser, corpus_of, get_corpus, get_features, save_csv, seeds_of
from .e4 import FAMILY, TESTS_CLAIM, _load_probs

# The declared primary family: one member per component the manuscript claims
# as a contribution. Fixed by the manuscript, not by the results.
DECLARED_FAMILY = ("w/o_FP", "w/o_BB", "w/o_DAPT", "w/o_FT", "w/o_pos_weight", "w/o_promisc_reg")

# Reported with CIs, excluded from the correction: these compare whole
# architectures against FULL rather than testing a claim about one component.
DESCRIPTIVE = ("SMILES_only", "ECFP_only", "BB_only")


def _collect(df, feats: dict, cname: str, sid: str, variants: list[str],
             seeds: list[int], n_boot: int) -> tuple[dict, dict, dict, dict]:
    """Observed AP and ``n_boot`` bootstrap APs for every (variant, seed).

    One pass over the predictions on disk. The bootstrap for every arm at a
    given seed is seeded with that seed, so the draws are shared and the
    comparisons are paired.
    """
    obs: dict[tuple[str, int], float] = {}
    draws: dict[tuple[str, int], np.ndarray] = {}
    prov: dict[tuple[str, int], str] = {}
    meta: dict[int, dict] = {}

    total = len(seeds) * len(variants)
    done = 0
    for seed in seeds:
        sp = split(df, seed, SplitConfig(split_id=sid, seed=seed))
        test_idx = sp.test_idx
        y = feats["y"][test_idx]
        meta[seed] = {"n_test_molecules": int(len(test_idx)),
                      "prevalence": float(y.mean())}
        for v in variants:
            done += 1
            got = _load_probs(cname, sid, v, seed, test_idx, feats)
            if got is None:
                print(progress_bar(done, total, f"E4pool MISSING {v} seed={seed}"), flush=True)
                continue
            probs, order_prov = got
            obs[(v, seed)] = _weighted_ap(y.reshape(-1), probs.reshape(-1))
            draws[(v, seed)] = ap_bootstrap_draws(y, probs, n_boot=n_boot, seed=seed)
            prov[(v, seed)] = order_prov
            print(progress_bar(done, total, f"E4pool {v} seed={seed} AP={obs[(v, seed)]:.4f}"),
                  flush=True)
    return obs, draws, prov, meta


def analyse(obs: dict, draws: dict, prov: dict, meta: dict, sid: str,
            variants: list[str], seeds: list[int], n_boot: int) -> list[dict]:
    rows: list[dict] = []
    full_seeds = [s for s in seeds if ("FULL", s) in draws]
    if not full_seeds:
        raise SystemExit("no FULL predictions found; FULL is the reference arm")

    pooled: dict[str, dict] = {}
    for v in variants:
        if v == "FULL":
            continue
        common = [s for s in full_seeds if (v, s) in draws]
        if not common:
            continue
        # delta = FULL - variant, so delta > 0 means removing the component
        # hurt, i.e. the component earns its place.
        pb = pooled_paired_bootstrap(
            [draws[("FULL", s)] for s in common],
            [draws[(v, s)] for s in common],
            [obs[("FULL", s)] for s in common],
            [obs[(v, s)] for s in common],
        )
        w = wilcoxon_across_seeds([obs[("FULL", s)] for s in common],
                                  [obs[(v, s)] for s in common])
        per_seed_delta = [obs[("FULL", s)] - obs[(v, s)] for s in common]
        n_pos = sum(1 for x in per_seed_delta if x > 0)
        pooled[v] = pb
        rows.append({
            "exp_id": "E4", "test": "pooled paired bootstrap (molecules, within seed)",
            "split_id": sid, "comparison": f"FULL - {v}", "variant_removed": v,
            "family": "declared-6" if v in DECLARED_FAMILY else "descriptive (not in family)",
            "tests_claim": TESTS_CLAIM.get(v, ""),
            "seeds": ",".join(str(s) for s in common),
            "AP_FULL": float(np.mean([obs[("FULL", s)] for s in common])),
            "AP_variant": float(np.mean([obs[(v, s)] for s in common])),
            "seeds_favouring_FULL": f"{n_pos}/{len(common)}",
            "direction_unanimous": bool(n_pos in (0, len(common))),
            "per_seed_delta": ";".join(f"{x:+.5f}" for x in per_seed_delta),
            **{k: pb[k] for k in ("delta", "boot_mean", "boot_sd", "ci_lo", "ci_hi",
                                  "frac_favouring_a", "p_value", "p_at_floor",
                                  "min_resolvable_p", "n_boot", "verdict")},
            "wilcoxon_p": w.get("p_value", float("nan")),
            "wilcoxon_floor": w.get("min_attainable_p", float("nan")),
            "mean_prevalence": float(np.mean([meta[s]["prevalence"] for s in common])),
            "mean_n_test": float(np.mean([meta[s]["n_test_molecules"] for s in common])),
            "order_provenance": "/".join(sorted({prov[(v, s)] for s in common}
                                                | {prov[("FULL", s)] for s in common})),
            "note": "delta>0 means removing the component hurt (component helps). "
                    "p is the doubled bootstrap tail, resolution 1/n_boot; it has no "
                    "attainable floor, unlike the Wilcoxon column next to it.",
        })

    # ---- Holm, twice: the declared family, and all nine ------------------
    families = (("declared-6", DECLARED_FAMILY),
                ("all-9", tuple(v for v in variants if v != "FULL")))
    for fam_name, members in families:
        present = [v for v in members if v in pooled]
        if not present:
            continue
        adj = holm_bonferroni([pooled[v]["p_value"] for v in present],
                              [f"FULL-{v}" for v in present])
        for v, a in zip(present, adj):
            rows.append({
                "exp_id": "E4", "test": f"Holm-Bonferroni, family={fam_name}",
                "split_id": sid, "comparison": a["label"], "variant_removed": v,
                "family": fam_name, "m_comparisons": len(present),
                "tests_claim": TESTS_CLAIM.get(v, ""),
                "delta": pooled[v]["delta"],
                "ci_lo": pooled[v]["ci_lo"], "ci_hi": pooled[v]["ci_hi"],
                **{k: a[k] for k in a if k != "label"},
                "note": f"Holm over the {fam_name} family on pooled bootstrap p-values. "
                        + ("The declared family is the manuscript's own contribution "
                           "list; see COMPARISON_FAMILIES.md."
                           if fam_name == "declared-6" else
                           "Conservative alternative: every arm counted, including the "
                           "three single-branch references that test no component claim."),
            })
    return rows


def _report(rows: list[dict], sid: str, n_boot: int) -> None:
    pool = [r for r in rows if str(r.get("test", "")).startswith("pooled")]
    holm6 = {r["variant_removed"]: r for r in rows
             if str(r.get("test", "")).endswith("family=declared-6")}
    holm9 = {r["variant_removed"]: r for r in rows
             if str(r.get("test", "")).endswith("family=all-9")}
    pool.sort(key=lambda r: r["delta"])
    print("\n" + "=" * 112)
    print(f"  E4 pooled paired bootstrap on {sid}  ({n_boot} draws, molecules resampled "
          f"within each seed's own test set)")
    print("=" * 112)
    print(f"  {'component removed':<17} {'delta':>9} {'95% CI':>21} {'p_boot':>8} "
          f"{'Holm6':>8} {'Holm9':>8} {'seeds':>6}  verdict")
    for r in pool:
        v = r["variant_removed"]
        h6 = holm6.get(v, {}).get("p_adjusted", float("nan"))
        h9 = holm9.get(v, {}).get("p_adjusted", float("nan"))
        tag = "" if v in DECLARED_FAMILY else "  [descriptive]"
        print(f"  {v:<17} {r['delta']:+9.5f} [{r['ci_lo']:+8.5f},{r['ci_hi']:+8.5f}] "
              f"{r['p_value']:8.4f} {h6:8.4f} {h9:8.4f} {r['seeds_favouring_FULL']:>6}  "
              f"{r['verdict']}{tag}")
    print("-" * 112)
    print("  delta > 0: the component earns its place.  delta < 0: removing it IMPROVES "
          "the model.")
    print("  A component is called real only where the CI excludes zero AND the per-seed "
          "direction is unanimous.")
    print("=" * 112 + "\n")


def main(argv: list[str] | None = None) -> int:
    p = base_parser("E4 pooled statistics: a test that can reject at n=6")
    p.add_argument("--split", default="S3", choices=("S0", "S1", "S2", "S3", "S4"))
    p.add_argument("--variants", default="all")
    p.add_argument("--n-boot", type=int, default=2_000,
                   help="bootstrap draws; two-sided p resolution is 2/n_boot "
                        "(default 2000 -> 0.001, clears Holm over 6 at alpha=0.05)")
    args = p.parse_args(argv)

    seeds = seeds_of(args)
    variants = list(FAMILY) if args.variants == "all" else [
        v.strip() for v in args.variants.split(",")]
    if "FULL" not in variants:
        raise SystemExit("FULL is the reference arm; every comparison needs it")
    sid = args.split

    t0 = time.time()
    dcfg, cname = corpus_of(args)
    df, corpus_prov = get_corpus(dcfg, cname, rebuild=args.rebuild)
    feats = get_features(df, cname, ModelConfig(), rebuild=args.rebuild)

    obs, draws, prov, meta = _collect(df, feats, cname, sid, variants, seeds, args.n_boot)
    rows = analyse(obs, draws, prov, meta, sid, variants, seeds, args.n_boot)
    save_csv(rows, RESULTS / "E4_pooled_bootstrap.csv")

    manifest: dict[str, Any] = {
        "exp_id": "E4_pooled",
        "what": "pooled paired bootstrap over test molecules for the E4 ablation family",
        "corpus": cname, "split_id": sid, "seeds": seeds, "variants": variants,
        "n_boot": args.n_boot,
        "declared_family": list(DECLARED_FAMILY),
        "descriptive_arms": list(DESCRIPTIVE),
        "family_justification":
            "The declared family is the set of components the submitted manuscript "
            "lists as contributions (see COMPARISON_FAMILIES.md). It is fixed by that "
            "claim list, which predates every run in this campaign, and not by the "
            "observed p-values. Holm over all nine arms is reported alongside it.",
        "pairing":
            "Within seed only. S3 is a seed-dependent split, so arms at one seed share "
            "test molecules while arms at different seeds do not. Every arm at seed s "
            "draws from default_rng(s), so all arms see identical molecule resamples.",
        "estimand":
            "Mean over seeds of the paired micro-AP delta FULL minus variant. Covers "
            "molecule sampling; does NOT cover seed-to-seed training variance, for "
            "which the Wilcoxon column across seeds is the companion test.",
        "runs_used": {f"{v}|seed{s}": prov[(v, s)] for (v, s) in sorted(prov, key=str)},
        "per_seed_test_sets": {str(s): meta[s] for s in meta},
        "data_config": dcfg.__dict__,
        "corpus_provenance": corpus_prov,
        "wall_clock_s": None,
        "git": git_provenance(), "libraries": library_versions(), "hardware": hardware(),
    }
    manifest["wall_clock_s"] = round(time.time() - t0, 1)
    (RESULTS / "E4_pooled_bootstrap.manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(f"[write] {RESULTS / 'E4_pooled_bootstrap.manifest.json'}")

    _report(rows, sid, args.n_boot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
