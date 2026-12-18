"""E4 -- the ablation family at the headline model's training budget.

**What this experiment is for.** The submitted paper leads on micro-AP 0.9722
and then calls a 0.9535 run "the reference configuration" for every ablation.
That 0.019 gap is not noise: tracing both numbers back to the notebooks, the
headline model trained for 32,196 + 96,588 steps with DAPT over 1,000,000
SMILES, while the ablation reference trained for 1,200 + 1,200 steps with DAPT
capped at 5,000 steps over 250,000 SMILES. A 54x budget difference, nowhere
disclosed. So *every* ablation conclusion in the paper -- including the
abstract's claim that the fingerprint branch is essential -- was measured on a
54x-undertrained encoder, and the corroborating tell is visible in the old
table: it prices fine-tuning at +0.0035 when real fine-tuning is worth +0.019,
a 5.4x understatement of the one component whose budget it cut hardest.

E4 re-runs the family with **no budget difference between arms and the
headline**, so that a variant's delta measures the variant.

**Three design choices worth arguing with.**

1.  *Six seeds, not the five in the brief.* An exact two-sided Wilcoxon on n
    paired seeds cannot return a p below ``2**(1-n)``, so at n=5 the floor is
    0.0625 and no five-seed test can clear alpha=0.05 however cleanly the
    seeds agree. Since the reviewers' complaint (section 1.3) was precisely
    the *absence* of a multi-seed test, running one that cannot reach
    significance would answer them with another unusable number. Six seeds
    put the floor at 0.03125.

2.  *S3, not S4, by default.* S4 (all three building blocks unseen) is the
    most honest rung, but on the proxy corpus its test set is 7,219 molecules
    against S3's 151,917. Ablation deltas here are 0.002-0.02; resolving them
    needs the test set, and S4's would put the CI wider than the effects. S3
    still holds out at least one unseen building block per test molecule --
    verified 100% in E2 -- so it is a genuine generalisation test, unlike the
    submitted S1. Override with ``--split`` once E2's ladder has landed.

3.  *DAPT is built, not assumed.* ``use_dapt`` existed in the config and
    nothing ever produced a checkpoint, so ``FULL`` and ``w/o_DAPT`` would
    have been the same model. ``belka.dapt`` builds it once, at the paper's
    budget, and every DAPT arm loads those identical weights -- otherwise the
    ablation measures pre-training variance instead of the component.

Outputs ``results/E4_ablations.csv``, ``results/E4_statistics.csv`` and
``figures/E4_forest_plot.png``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from ..config import REVISION2, ExpConfig, MetricConfig, ModelConfig, SplitConfig, TrainConfig
from ..metrics import _weighted_ap
from ..progress import progress_bar
from ..splits import split
from ..stats import holm_bonferroni, paired_bootstrap, wilcoxon_across_seeds
from .common import (
    RESULTS,
    base_parser,
    corpus_of,
    get_corpus,
    get_features,
    merge_csv,
    merge_csv_on,
    project_cost,
    save_csv,
    seeds_of,
)

# A statistics row is a statement about one comparison, on one rung, for one
# seed, within one corpus. Keyed on that, a single-variant 3M sweep -- which
# has no comparisons to make at all -- adds nothing instead of replacing the
# 500k ablation comparisons, as it did on 2026-11-14.
E4_STAT_KEYS = ("corpus", "split_id", "seed", "comparison", "variant_removed")

# variant -> (model variant in models.VARIANTS, TrainConfig overrides)
#
# Split this way because an ablation is either architectural (a branch is
# removed, which models.VARIANTS expresses) or optimisational (a term in the
# loss, a schedule), and conflating the two is how the old ablation ended up
# changing training budget while claiming to change architecture.
FAMILY: dict[str, tuple[str, dict[str, Any]]] = {
    "FULL":            ("FULL",        {}),
    "w/o_FP":          ("w/o_FP",      {}),
    "w/o_BB":          ("w/o_BB",      {}),
    "w/o_DAPT":        ("w/o_DAPT",    {}),
    "SMILES_only":     ("SMILES_only", {}),
    "ECFP_only":       ("ECFP_only",   {}),
    "BB_only":         ("BB_only",     {}),
    # Optimisation arms keep the FULL architecture. w/o_FT skips phase B, so
    # it genuinely costs less; that is the ablation, not a budget cut applied
    # on top of one.
    "w/o_FT":          ("FULL",        {"do_finetune": False}),
    "w/o_pos_weight":  ("FULL",        {"use_pos_weight": False, "pos_weight_mode": "none"}),
    "w/o_promisc_reg": ("FULL",        {"lambda_promiscuity": 0.0}),
}

# Which paper claim each arm tests, written into the CSV so a reader does not
# have to reconstruct the intent from the variant name.
TESTS_CLAIM = {
    "w/o_FP": "abstract: the ECFP4 branch is essential",
    "w/o_BB": "section 4.3: the building-block branch contributes performance",
    "w/o_DAPT": "section 3.2: domain-adaptive pre-training helps",
    "w/o_FT": "section 3.3: two-phase fine-tuning helps",
    "w/o_pos_weight": "section 3.4: positive weighting helps (old table: HARMFUL)",
    "w/o_promisc_reg": "section 3.5: the promiscuity regulariser helps",
    "SMILES_only": "single-branch reference",
    "ECFP_only": "single-branch reference (and E7 baseline)",
    "BB_only": "single-branch reference; if strong, BB ids leak split structure",
    "FULL": "the reference configuration, at the headline's budget",
}

# Arms whose architecture includes the SMILES encoder; the others train an MLP
# only and cost a small fraction of a full run.
HAS_ENCODER = {"FULL", "w/o_FP", "w/o_BB", "w/o_DAPT", "SMILES_only", "w/o_FT",
               "w/o_pos_weight", "w/o_promisc_reg"}


def run_id_for(cname: str, sid: str, variant: str, seed: int) -> str:
    return f"{cname}_{sid}_{variant.replace('/', '')}_seed{seed}"


def _load_probs(cname: str, sid: str, variant: str, seed: int,
                test_idx: np.ndarray, feats: dict) -> tuple[np.ndarray, str] | None:
    """Saved predictions for one run, mapped back to dataset order.

    Imports from ``belka.order`` so ``--stats-only`` needs no torch. Raises if
    the run's own saved labels disagree with the split, because a paired
    bootstrap over misaligned rows returns a confident, meaningless number --
    which is exactly what happened in E1 before the loader permutation was
    understood.
    """
    from ..order import load_emission_order, to_dataset_order

    d = REVISION2 / "runs" / "E4" / run_id_for(cname, sid, variant, seed)
    fp = d / "test_probs.npy"
    if not fp.exists():
        return None
    tcfg = TrainConfig()
    if tcfg.length_bucketing:
        lengths = np.asarray(feats["am"][test_idx].sum(axis=1)).astype(np.int32)
        perm, prov = load_emission_order(d, lengths, tcfg.batch_size,
                                         tcfg.bucket_pool_batches)
        probs = to_dataset_order(np.load(fp), perm)
        labels = to_dataset_order(np.load(d / "test_labels.npy"), perm) \
            if (d / "test_labels.npy").exists() else None
    else:
        probs, prov = np.load(fp), "not bucketed"
        labels = np.load(d / "test_labels.npy") if (d / "test_labels.npy").exists() else None
    if labels is not None:
        want = feats["y"][test_idx]
        if labels.shape != want.shape or not np.array_equal(labels, want):
            raise RuntimeError(
                f"E4 {variant} seed{seed}: saved labels do not match the split; "
                "refusing to compute statistics on misaligned rows"
            )
    return probs, prov


def statistics(df, feats: dict, cname: str, sid: str, variants: list[str],
               seeds: list[int]) -> list[dict]:
    """Each arm against FULL: paired bootstrap per seed, Wilcoxon across seeds.

    Paired is the right test here and unpaired would be wrong: every arm at a
    given seed is evaluated on the *same* molecules, so pairing removes
    test-set difficulty from the comparison. (The split ladder in E2 is the
    opposite case -- different test sets, hence unpaired there.)
    """
    rows: list[dict] = []
    per_seed: dict[str, list[float]] = {v: [] for v in variants}
    test_idx = {seed: split(df, seed, SplitConfig(split_id=sid, seed=seed)).test_idx
                for seed in seeds}

    loaded: dict[tuple[str, int], tuple[np.ndarray, str]] = {}
    for seed in seeds:
        for v in variants:
            got = _load_probs(cname, sid, v, seed, test_idx[seed], feats)
            if got is not None:
                loaded[(v, seed)] = got
                per_seed[v].append(
                    _weighted_ap(feats["y"][test_idx[seed]].reshape(-1), got[0].reshape(-1))
                )

    prevalence = {seed: float(feats["y"][test_idx[seed]].mean()) for seed in seeds}

    for seed in seeds:
        if ("FULL", seed) not in loaded:
            continue
        full, full_prov = loaded[("FULL", seed)]
        y = feats["y"][test_idx[seed]]
        for v in variants:
            if v == "FULL" or (v, seed) not in loaded:
                continue
            arm, prov = loaded[(v, seed)]
            # delta = FULL - variant, so a positive delta means the removed
            # component helped. SUPPORTED therefore reads as "this component
            # earns its place", which is the question being asked.
            pb = paired_bootstrap(y, full, arm, n_boot=2_000, seed=seed)
            rows.append({
                "exp_id": "E4", "split_id": sid, "seed": seed,
                "comparison": f"FULL - {v}", "variant_removed": v,
                "tests_claim": TESTS_CLAIM.get(v, ""),
                "prevalence": prevalence[seed],
                "n_test_molecules": int(len(test_idx[seed])), **pb,
                "order_provenance": "/".join(sorted({full_prov, prov})),
                "note": "paired bootstrap over test molecules; delta>0 means "
                        "removing the component hurt, i.e. the component helps",
            })

    # Across seeds, per arm, then Holm-Bonferroni over the family.
    across, labels = [], []
    for v in variants:
        if v == "FULL" or len(per_seed[v]) != len(per_seed["FULL"]) or not per_seed[v]:
            continue
        w = wilcoxon_across_seeds(per_seed["FULL"], per_seed[v])
        across.append(w)
        labels.append(f"FULL-{v}")
        rows.append({
            "exp_id": "E4", "split_id": sid, "comparison": f"FULL - {v} (across seeds)",
            "variant_removed": v, "tests_claim": TESTS_CLAIM.get(v, ""), **w,
            "note": "Wilcoxon signed-rank on per-seed micro-AP. mean_a=FULL, "
                    "mean_b=variant; read min_attainable_p before the p-value.",
        })

    if across:
        for adj in holm_bonferroni([w.get("p_value", float("nan")) for w in across],
                                   labels):
            rows.append({"exp_id": "E4", "split_id": sid, "comparison": adj["label"],
                         **adj,
                         "note": "Holm-Bonferroni across the E4 ablation family"})

    # A plain-language verdict per component, driven by the CIs rather than by
    # narrative -- the brief's requirement, and the thing the old table lacked.
    print("\n" + "=" * 78)
    print(f"  E4 verdicts on {sid}, {len(seeds)} seeds "
          f"(prevalence {np.mean(list(prevalence.values())):.5f})")
    print("=" * 78)
    for v in variants:
        if v == "FULL":
            continue
        vr = [r for r in rows if r.get("variant_removed") == v and "verdict" in r]
        if not vr:
            continue
        verdicts = [r["verdict"] for r in vr]
        deltas = [r["delta"] for r in vr]
        if all(x == "SUPPORTED" for x in verdicts):
            call = "EARNS ITS PLACE"
        elif all(x == "INDISTINGUISHABLE" for x in verdicts):
            call = "NO MEASURABLE CONTRIBUTION -- drop the performance claim"
        elif all(x == "HARMFUL" for x in verdicts):
            call = "ACTIVELY HARMFUL -- removing it improves the model"
        else:
            call = f"INCONSISTENT across seeds: {verdicts}"
        print(f"  {v:<16} mean delta {np.mean(deltas):+.5f}  {call}")
    print("=" * 78 + "\n")
    return rows


def forest_plot(rows: list[dict], path: Path) -> None:
    """Delta with CI per component -- the clearest possible answer to
    'is this contribution real'."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[figure] skipped ({exc})")
        return
    per = {}
    for r in rows:
        if "delta" not in r or not r.get("variant_removed"):
            continue
        per.setdefault(r["variant_removed"], []).append((r["delta"], r["ci_lo"], r["ci_hi"]))
    if not per:
        return
    names = sorted(per, key=lambda k: np.mean([d for d, _, _ in per[k]]))
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(names) + 1.6))
    for i, n in enumerate(names):
        d = np.mean([x[0] for x in per[n]])
        lo = np.mean([x[1] for x in per[n]])
        hi = np.mean([x[2] for x in per[n]])
        colour = "tab:green" if lo > 0 else "tab:red" if hi < 0 else "tab:grey"
        ax.plot([lo, hi], [i, i], color=colour, lw=2)
        ax.plot([d], [i], "o", color=colour)
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("micro-AP delta: FULL minus variant  (>0 = component helps)")
    ax.set_title("E4 ablation family, full training budget\n"
                 "grey = CI contains zero (no measurable contribution)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[figure] {path}")


def main(argv: list[str] | None = None) -> int:
    p = base_parser("E4: the ablation family at the headline's training budget")
    p.add_argument("--split", default="S3", choices=("S0", "S1", "S2", "S3", "S4"),
                   help="rung to ablate on (default S3; see module docstring)")
    p.add_argument("--variants", default="all",
                   help="comma-separated subset of the family, or 'all'")
    p.add_argument("--stats-only", action="store_true",
                   help="recompute statistics from saved predictions, no GPU")
    p.add_argument("--no-dapt", action="store_true",
                   help="skip building the DAPT checkpoint; FULL and w/o_DAPT "
                        "then become the same model and the DAPT arm is dropped")
    args = p.parse_args(argv)

    seeds = seeds_of(args)
    variants = list(FAMILY) if args.variants == "all" else [
        v.strip() for v in args.variants.split(",")]
    unknown = [v for v in variants if v not in FAMILY]
    if unknown:
        raise SystemExit(f"unknown variant(s) {unknown}; known: {list(FAMILY)}")
    if "FULL" not in variants:
        raise SystemExit("FULL is the reference arm; every comparison needs it")
    sid = args.split

    if len(seeds) < 6:
        print(f"[warn] {len(seeds)} seeds: the exact Wilcoxon floor is "
              f"{2.0 ** (1 - len(seeds)):.5f}, so the across-seed test cannot "
              f"reach alpha=0.05. Per-seed bootstraps are unaffected.", flush=True)

    dcfg, cname = corpus_of(args)
    mcfg = ModelConfig()
    df, _prov = get_corpus(dcfg, cname, rebuild=args.rebuild)
    feats = get_features(df, cname, mcfg, rebuild=args.rebuild)

    if args.stats_only:
        rows = statistics(df, feats, cname, sid, variants, seeds)
        merge_csv_on(rows, RESULTS / "E4_statistics.csv", E4_STAT_KEYS)
        forest_plot(rows, RESULTS / "figures" / "E4_forest_plot.png")
        return 0

    # ---- DAPT, once, shared by every arm that uses it --------------------
    dapt_path = None
    if args.no_dapt:
        variants = [v for v in variants if v != "w/o_DAPT"]
        print("[dapt] skipped; w/o_DAPT dropped from the family because without "
              "a checkpoint it is identical to FULL", flush=True)
    else:
        from ..dapt import DaptConfig, build, is_built, path_for

        dcfg_dapt = DaptConfig()
        if not is_built(dcfg_dapt):
            print(f"[dapt] building {dcfg_dapt.tag()} "
                  f"({dcfg_dapt.n_smiles:,} SMILES x {dcfg_dapt.epochs} epoch) -- "
                  "once, shared by every DAPT arm", flush=True)
            build(dcfg_dapt)
        dapt_path = str(path_for(dcfg_dapt))
        print(f"[dapt] using {dapt_path}", flush=True)

    res0 = split(df, seeds[0], SplitConfig(split_id=sid, seed=seeds[0]))
    n_tr, n_va, n_te = len(res0.train_idx), len(res0.val_idx), len(res0.test_idx)
    print(f"\n{sid}: train={n_tr:,} val={n_va:,} test={n_te:,} "
          f"prevalence={feats['y'][res0.test_idx].mean():.5f}\n")

    # Cost: the encoder-free arms (ECFP_only, BB_only) are a small fraction of
    # a full run, and w/o_FT skips phase B, so a flat per-run estimate would
    # overstate the total by roughly a third.
    tc = TrainConfig()
    buckets = []
    for v in variants:
        _, over = FAMILY[v]
        epochs = tc.epochs_head + (0 if over.get("do_finetune") is False else tc.epochs_finetune)
        scale = 1.0 if v in HAS_ENCODER else 0.08  # MLP-only arms
        buckets.append((f"E4 {v} x{len(seeds)} seeds", len(seeds),
                        int(n_tr * scale), int(n_va * scale), int(n_te * scale), epochs))
    project_cost(buckets, confirm=args.confirm)

    from ..featurize import build_bb_vocab, encode_bb_ids
    from ..train import train_run

    rows: list[dict] = []
    total, n_done = len(seeds) * len(variants), 0
    for seed in seeds:
        res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
        vocab = build_bb_vocab(df, res.train_idx)      # train rows only
        bb = encode_bb_ids(df, vocab)
        arrays = {**feats, "bb": bb, "train_idx": res.train_idx,
                  "val_idx": res.val_idx, "test_idx": res.test_idx}
        for v in variants:
            mvar, over = FAMILY[v]
            rid = run_id_for(cname, sid, v, seed)
            # Rule 7: assume interruption. A manifest means the run finished
            # (it is written last and atomically), so skip it rather than
            # letting train_run resume into a redundant re-evaluation. A power
            # cut 5 runs into this sweep is what made the difference matter.
            if (REVISION2 / "runs" / "E4" / rid / "manifest.json").exists():
                n_done += 1
                print(f"{progress_bar(n_done, total, f'E4 skip {v} seed={seed} (done)')}",
                      flush=True)
                continue
            exp = ExpConfig(
                exp_id="E4", run_id=rid, variant=mvar,
                note=f"E4 ablation {v} at FULL budget; corpus={cname}; rung={sid}; "
                     f"tests: {TESTS_CLAIM.get(v, '')}",
                data=dcfg, split=SplitConfig(split_id=sid, seed=seed),
                model=ModelConfig(),
                train=TrainConfig(seed=seed, **over),
                metrics=MetricConfig(n_bootstrap=2_000),
            )
            print(f"\n{progress_bar(n_done, total, f'E4 {v} seed={seed}')}"
                  f"\n=== E4 {v} seed={seed} on {sid} ===", flush=True)
            row = train_run(exp, arrays, res.meta, bb_vocab_size=len(vocab),
                            dapt_path=dapt_path)
            row.update(corpus=cname, ablation=v, tests_claim=TESTS_CLAIM.get(v, ""),
                       budget="full (same as headline); no max_steps cap")
            rows.append(row)
            merge_csv(rows, RESULTS / "E4_ablations.csv")
            n_done += 1
            print(progress_bar(n_done, total, "E4"), flush=True)

    # Skipped runs contributed no row to ``rows``, so rebuild the table from
    # every manifest on disk. Keeps the CSV whole across interruptions instead
    # of holding only the runs this invocation happened to execute.
    from .common import rebuild_from_manifests

    rebuild_from_manifests("E4", RESULTS / "E4_ablations.csv")

    stat_rows = statistics(df, feats, cname, sid, variants, seeds)
    merge_csv_on(stat_rows, RESULTS / "E4_statistics.csv", E4_STAT_KEYS)
    forest_plot(stat_rows, RESULTS / "figures" / "E4_forest_plot.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
