"""E1 -- prove the triplet-grouping defect.

The paper's submitted methodological contribution is that
``StratifiedGroupKFold(groups=bb_triplet)`` "prevents synthesis-provenance
train/test leakage". In a combinatorial DEL the BB triplet *is* the molecule's
primary key, so every group has size exactly 1 and the grouped splitter
reduces to the ungrouped one. This experiment establishes that as a
measurement rather than an argument.

Two separate claims, deliberately kept apart:

1.  **Structural (exact, no GPU).** Group sizes are all 1, and no building
    block in test is unseen in train. This is a proof, not an estimate.
2.  **Empirical (needs training).** S0 and S1 are statistically
    indistinguishable in difficulty. Note they are *not* the same partition --
    they are different random draws (measured assignment agreement ~0.55) --
    so the claim is about equivalent difficulty, not identical splits.

Acceptance: max triplet group size == 1 **and** the S0-vs-S1 delta CI contains
zero. If either fails, stop: the diagnosis is wrong.

    python -m belka.experiments.e1 --corpus 500k --confirm
    python -m belka.experiments.e1 --structural-only      # CPU, seconds
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import REVISION2, ExpConfig, MetricConfig, ModelConfig, SplitConfig, TrainConfig
from ..metrics import _weighted_ap
from ..progress import progress_bar
from ..splits import assignment_agreement, audit_overlap, split, triplet_group_sizes
from ..stats import paired_bootstrap, wilcoxon_across_seeds
from .common import (
    FIGURES,
    RESULTS,
    base_parser,
    corpus_of,
    get_corpus,
    get_features,
    project_cost,
    merge_csv,
    save_csv,
    seeds_of,
)


# Which runs used the recorded emission order and which fell back to
# recomputing it, keyed by "<split>_seed<n>". Carried into E1_statistics.csv so
# a reviewer can see per comparison whether the alignment was read or inferred.
_ORDER_PROVENANCE: dict[str, str] = {}


def _to_dataset_order(
    probs: np.ndarray, test_idx: np.ndarray, am: np.ndarray, run_dir: Path
) -> tuple[np.ndarray, str]:
    """Undo the length-bucketed loader permutation on saved predictions.

    ``train_run`` evaluates through a ``LengthBucketSampler``, which reorders
    rows by token length within each pool even when ``shuffle=False``, and
    saves ``test_probs.npy`` in that order. Metrics computed inside
    ``train_run`` are unaffected (labels are permuted identically), but any
    join back to ``test_idx`` needs this.

    Imported from ``belka.order``, not ``belka.train``: this is a CPU-only
    re-analysis of predictions already on disk and must not need torch to be
    importable. Prefers the order the sampler recorded at train time, falls
    back to recomputing it, and returns which of the two it used so the
    results table can say so.
    """
    from ..order import load_emission_order, to_dataset_order

    tcfg = TrainConfig()
    if not tcfg.length_bucketing:
        return probs, "not bucketed"
    lengths = np.asarray(am[test_idx].sum(axis=1)).astype(np.int32)
    perm, prov = load_emission_order(
        run_dir, lengths, tcfg.batch_size, tcfg.bucket_pool_batches
    )
    return to_dataset_order(probs, perm), prov


def load_run_probs(
    cname: str, sid: str, seed: int, test_idx: np.ndarray, feats: dict
) -> np.ndarray | None:
    """Load one run's test predictions from disk, in dataset order.

    Reading from disk rather than from memory is deliberate: it makes the
    statistics step reproducible on its own (``--stats-only``) after a crash,
    a resume, or -- as actually happened -- a bug fix that landed while a
    sweep was already in flight. ``train_run`` always writes these files, so
    there is nothing to lose and one code path instead of two.

    Returns ``None`` if the run has not finished. Raises if the run's own
    saved labels disagree with the split, because a paired bootstrap over
    misaligned rows yields a confident, meaningless answer.
    """
    d = REVISION2 / "runs" / "E1" / f"{cname}_{sid}_seed{seed}"
    fp = d / "test_probs.npy"
    if not fp.exists():
        return None
    probs, prov = _to_dataset_order(np.load(fp), test_idx, feats["am"], d)
    _ORDER_PROVENANCE[f"{sid}_seed{seed}"] = prov

    lab = d / "test_labels.npy"
    if lab.exists():
        ref, _ = _to_dataset_order(np.load(lab), test_idx, feats["am"], d)
        want = feats["y"][test_idx]
        if ref.shape != want.shape or not np.array_equal(ref, want):
            raise RuntimeError(
                f"{sid} seed{seed}: saved test labels do not match the split. "
                "The run and this analysis disagree about which molecules were "
                "evaluated; refusing to compute statistics on misaligned rows."
            )
    return probs


def statistics(df, feats: dict, cname: str, seeds: list[int]) -> list[dict]:
    """Paired bootstrap per seed plus the across-seed Wilcoxon, from disk."""
    stat_rows: list[dict] = []
    per_seed: dict[str, list[float]] = {"S0": [], "S1": []}

    for seed in seeds:
        idx = {sid: split(df, seed, SplitConfig(split_id=sid)).test_idx for sid in ("S0", "S1")}
        got = {sid: load_run_probs(cname, sid, seed, idx[sid], feats) for sid in ("S0", "S1")}
        if any(v is None for v in got.values()):
            continue
        for sid in ("S0", "S1"):
            per_seed[sid].append(_weighted_ap(feats["y"][idx[sid]].reshape(-1),
                                              got[sid].reshape(-1)))

        shared = np.intersect1d(idx["S0"], idx["S1"])
        if len(shared) < 100:
            stat_rows.append({"exp_id": "E1", "seed": seed, "n_shared": int(len(shared)),
                              "note": "too few shared test molecules for a paired test"})
            continue
        # test_idx is ascending for S0/S1 and intersect1d returns sorted, so
        # boolean selection yields all three arrays in the same molecule order.
        a = got["S0"][np.isin(idx["S0"], shared)]
        b = got["S1"][np.isin(idx["S1"], shared)]
        y = feats["y"][shared]
        assert len(a) == len(b) == len(y) == len(shared), (
            f"paired alignment broken: {len(a)}/{len(b)}/{len(y)}/{len(shared)}"
        )
        pb = paired_bootstrap(y, a, b, n_boot=2_000, seed=seed)
        prov = {_ORDER_PROVENANCE.get(f"{sid}_seed{seed}", "unknown") for sid in ("S0", "S1")}
        stat_rows.append({"exp_id": "E1", "seed": seed, "comparison": "S0 - S1",
                          "n_shared_test_molecules": int(len(shared)), **pb,
                          "order_provenance": "/".join(sorted(prov)),
                          "note": "paired bootstrap on test molecules common to both splits"})
        print(f"  seed {seed}: delta={pb['delta']:+.5f} "
              f"CI=[{pb['ci_lo']:+.5f},{pb['ci_hi']:+.5f}] -> {pb['verdict']}")

    if per_seed["S0"] and len(per_seed["S0"]) == len(per_seed["S1"]):
        w = wilcoxon_across_seeds(per_seed["S0"], per_seed["S1"])
        stat_rows.append({"exp_id": "E1", "comparison": "S0 - S1 (across seeds)", **w,
                          "note": "Wilcoxon signed-rank on per-seed micro-AP, "
                                  "recomputed from saved predictions"})
        print(f"\n== across seeds (n={w['n_seeds']}): S0 mean={w['mean_a']:.5f} "
              f"S1 mean={w['mean_b']:.5f} delta={w['mean_delta']:+.5f} p={w['p_value']}")
    return stat_rows


def report_verdicts(stat_rows: list[dict]) -> None:
    verdicts = [r.get("verdict") for r in stat_rows if "verdict" in r]
    if verdicts and all(v == "INDISTINGUISHABLE" for v in verdicts):
        print("\n[accept] S0 vs S1 delta CI contains zero in every seed: "
              "the grouped split is equivalent to the random split. "
              "This is the expected and publishable result.")
    elif verdicts:
        print(f"\n[ATTENTION] not all seeds indistinguishable: {verdicts}. "
              "Review before claiming equivalence.")


def group_size_figure(gs: dict, path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[figure] skipped ({exc})")
        return
    hist = {int(k): int(v) for k, v in gs["group_size_histogram"].items()}
    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=160)
    ax.bar(list(hist), list(hist.values()), color="#2b6cb0", width=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("molecules sharing one building-block triplet")
    ax.set_ylabel("number of triplets (log)")
    ax.set_title("BB-triplet group sizes\nevery group has size 1: grouping is vacuous", fontsize=9)
    ax.set_xticks(sorted(hist))
    for k, v in hist.items():
        ax.annotate(f"{v:,}", (k, v), ha="center", va="bottom", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"[figure] {path}")


def structural(df: pd.DataFrame, seeds: list[int]) -> tuple[list[dict], list[dict], dict]:
    """The exact part: group sizes, overlap audit, split similarity. No GPU."""
    gs = triplet_group_sizes(df)
    print("\n== structural: BB-triplet group sizes ==")
    print(f"  molecules            {gs['n_molecules']:,}")
    print(f"  unique triplets      {gs['n_unique_triplets']:,}")
    print(f"  max group size       {gs['max_group_size']}")
    print(f"  mean group size      {gs['mean_group_size']:.6f}")
    print(f"  histogram            {gs['group_size_histogram']}")
    print(f"  grouping is vacuous  {gs['grouping_is_vacuous']}")

    audit_rows: list[dict] = []
    sim_rows: list[dict] = []
    for seed in seeds:
        res = {sid: split(df, seed, SplitConfig(split_id=sid)) for sid in ("S0", "S1")}
        for sid, r in res.items():
            a = audit_overlap(df, r)
            a.insert(0, "exp_id", "E1")
            audit_rows.extend(a.to_dict("records"))
        agree = assignment_agreement(res["S0"], res["S1"], len(df))
        sim_rows.append({"exp_id": "E1", "seed": seed, **agree,
                         "note": "S0 and S1 are different random draws, not the same "
                                 "partition; equivalence is about difficulty."})
        print(f"  seed {seed}: S0/S1 assignment agreement={agree['assignment_agreement']:.4f} "
              f"test Jaccard={agree['test_set_jaccard']:.4f}")

    aud = pd.DataFrame(audit_rows)
    bb = aud[(aud.split_id == "S1") & (aud.pair == "train/test")
             & (aud.entity.isin(["bb1", "bb2", "bb3"]))]
    print("\n== structural: does S1 hold out any building block? ==")
    for _, r in bb.iterrows():
        print(f"  {r['entity']}: n_train={int(r['n_train'])} n_test={int(r['n_test'])} "
              f"jaccard={r['jaccard']:.4f} test-only={int(r['n_b_only'])} "
              f"frac_test_unseen={r['frac_b_unseen']:.6f}")
    max_unseen = float(bb.frac_b_unseen.max())
    print(f"  -> max fraction of test BBs unseen in train: {max_unseen:.6f}")
    return audit_rows, sim_rows, {**gs, "max_frac_test_bb_unseen": max_unseen}


def main(argv: list[str] | None = None) -> int:
    ap = base_parser("E1: prove the BB-triplet grouping defect")
    ap.add_argument("--stats-only", action="store_true",
                    help="recompute E1_statistics.csv from saved predictions; no training")
    ap.add_argument("--splits", default="S0,S1",
                    help="which splits to train. S0 alone is the cheap way to add seeds "
                         "for an across-seed test, since E1 established S0 and S1 are "
                         "equivalent in difficulty.")
    args = ap.parse_args(argv)
    seeds = seeds_of(args)
    dcfg, cname = corpus_of(args)

    df, prov = get_corpus(dcfg, cname, rebuild=args.rebuild)

    if args.stats_only:
        feats = get_features(df, cname, ModelConfig(), rebuild=False)
        stat_rows = statistics(df, feats, cname, seeds)
        save_csv(stat_rows, RESULTS / "E1_statistics.csv")
        report_verdicts(stat_rows)
        return 0

    audit_rows, sim_rows, gs = structural(df, seeds)

    save_csv(audit_rows, RESULTS / "E1_overlap_audit.csv")
    group_size_figure(gs, FIGURES / "E1_group_size_hist.png")

    # Acceptance criterion (a), the half that needs no GPU.
    if gs["max_group_size"] != 1:
        print(f"\nSTOP: max triplet group size is {gs['max_group_size']}, not 1. "
              "The diagnosis that grouping is vacuous does NOT hold on this corpus.")
        return 2
    print("\n[accept] max triplet group size == 1: S1 is provably equivalent to S0 "
          "as a grouping constraint.")

    if args.structural_only:
        save_csv(sim_rows, RESULTS / "E1_split_similarity.csv")
        print("\n[structural-only] skipping training.")
        return 0

    n_train = int(round(len(df) * (1 - 2 / SplitConfig().n_splits)))
    project_cost([(f"E1 {sid} x seeds", len(seeds), n_train)
                  for sid in (x.strip() for x in args.splits.split(",")) if sid],
                 confirm=args.confirm)

    mcfg = ModelConfig()
    feats = get_features(df, cname, mcfg, rebuild=args.rebuild)

    from ..featurize import build_bb_vocab, encode_bb_ids
    from ..train import train_run

    rows: list[dict] = []
    train_splits = tuple(x.strip() for x in args.splits.split(",") if x.strip())
    n_done = 0
    total_runs = len(seeds) * len(train_splits)

    for seed in seeds:
        for sid in train_splits:
            if args.max_runs is not None and n_done >= args.max_runs:
                break
            res = split(df, seed, SplitConfig(split_id=sid))
            # Vocabulary from training rows only, every time.
            vocab = build_bb_vocab(df, res.train_idx)
            bb = encode_bb_ids(df, vocab)
            exp = ExpConfig(
                exp_id="E1", run_id=f"{cname}_{sid}_seed{seed}", variant="FULL",
                note=f"E1 split equivalence; corpus={cname}",
                data=dcfg, split=SplitConfig(split_id=sid, seed=seed), model=mcfg,
                train=TrainConfig(seed=seed), metrics=MetricConfig(n_bootstrap=2_000),
            )
            print(f"\n{progress_bar(n_done, total_runs, f'E1 {sid} seed={seed}')}"
                  f"\n=== E1 {sid} seed={seed} "
                  f"(train={len(res.train_idx):,} val={len(res.val_idx):,} "
                  f"test={len(res.test_idx):,}) ===", flush=True)
            arrays = {**feats, "bb": bb, "train_idx": res.train_idx,
                      "val_idx": res.val_idx, "test_idx": res.test_idx}
            row = train_run(exp, arrays, res.meta, bb_vocab_size=len(vocab))
            row["corpus"] = cname
            rows.append(row)
            merge_csv(rows, RESULTS / "E1_split_equivalence.csv")  # checkpoint after each run
            n_done += 1
            print(progress_bar(n_done, total_runs, "E1 complete" if n_done == total_runs
                               else "E1"), flush=True)

    stat_rows = statistics(df, feats, cname, seeds)
    save_csv(stat_rows, RESULTS / "E1_statistics.csv")
    save_csv(sim_rows, RESULTS / "E1_split_similarity.csv")
    report_verdicts(stat_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
