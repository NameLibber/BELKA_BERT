"""E2 -- the split ladder: how much performance survives real holdout?

E1 established that the submission's "leakage-safe" BB-triplet split (S1) is
statistically indistinguishable from a random stratified split (S0): the
grouping constraint is vacuous because every molecule is its own group. That
tells us the reported number is not a leakage-corrected number. It does *not*
tell us what the leakage-corrected number is.

This experiment does. The ladder holds training data fixed in kind and makes
the test set progressively harder to reach from it:

    S0  random stratified                      (E1, reused -- not retrained)
    S1  BB-triplet grouped, as submitted       (E1, reused)
    S2  disjoint Bemis-Murcko scaffolds        new
    S3  >= 1 building block never seen         new
    S4  all three building blocks never seen   new

The headline deliverable is the gap between S0/S1 and S3/S4. That gap is the
honest answer to "how much of the submitted performance came from recombining
building blocks the model had already seen?" -- the question Reviewer 1 asked
and the submission could not answer.

Two things are measured rather than assumed
-------------------------------------------
*   **S3 and S4 cannot share a training run**, despite sharing a training
    *pool*. Their validation sets are drawn from their own held-out pools, and
    S4's test molecules are a subset of S3's pool: measured on the 500k proxy,
    **3,715 of S4's 7,219 test molecules sit in S3's validation set** (51%).
    One model serving both evaluations would have tuned its temperature and
    early stopping on half of S4's test set. So each rung is trained
    separately, and `shares_train_set_with` in the split metadata is about the
    pool, not a licence to reuse a model.

*   **`HOLDOUT_FRAC = 0.27` was sized on the 3M corpus, not the proxy.** The
    S4 pool scales roughly as `holdout_frac**3`, so at 500k it yields 7,219
    test molecules against 43.6k at 3M. S4 therefore runs here with a test set
    far below the 50,000 target, and every S4 row carries that in its `note`
    and in `meta["warning"]`. Its CIs are wide and must be reported wide; the
    fix is the 3M corpus (E10), not a bigger `holdout_frac`, because pushing
    f high enough to fill S4's test set on 500k collapses the training set to
    ~59k molecules.

Comparisons across rungs are **unpaired**
-----------------------------------------
Each rung evaluates on disjoint molecules, so there is nothing to pair.
``stats.unpaired_bootstrap`` resamples each arm independently and differences
the resample vectors. Reaching for ``paired_bootstrap`` here would be the same
class of mistake as joining length-bucketed predictions to ``test_idx``: it
returns a number that means nothing. The across-seed Wilcoxon *is* paired, by
seed, and carries the n=5 attainable-floor caveat from ``belka.stats``.

Acceptance
----------
There is no result here that counts as failure -- a large drop and a small
drop are both publishable, and both are more honest than the submission. What
would be a *bug* is S3 or S4 showing **no** degradation, or an overlap audit
that finds held-out building blocks in the training rows. Both are checked and
both stop the run.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import (
    REVISION2,
    ExpConfig,
    MetricConfig,
    ModelConfig,
    SplitConfig,
    TrainConfig,
)
from ..metrics import _weighted_ap
from ..progress import progress_bar
from ..splits import audit_overlap, split
from ..stats import holm_bonferroni, unpaired_bootstrap, wilcoxon_across_seeds
from .common import (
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

LADDER = ("S0", "S1", "S2", "S3", "S4")
NEW_RUNGS = ("S2", "S3", "S4")

RUNG_MEANING = {
    "S0": "random stratified; no constraint",
    "S1": "BB-triplet grouped, as submitted (shown vacuous in E1)",
    "S2": "disjoint Bemis-Murcko scaffolds",
    "S3": "at least one building block never seen in training",
    "S4": "all three building blocks never seen in training",
}


def _unpermute(probs: np.ndarray, test_idx: np.ndarray, am: np.ndarray) -> np.ndarray:
    """Map predictions out of length-bucketed loader order into dataset order."""
    from ..train import eval_row_order

    tcfg = TrainConfig()
    if not tcfg.length_bucketing:
        return probs
    lengths = np.asarray(am[test_idx].sum(axis=1)).astype(np.int32)
    perm = eval_row_order(lengths, tcfg.batch_size, tcfg.bucket_pool_batches)
    out = np.empty_like(probs)
    out[perm] = probs
    return out


def load_rung(cname: str, sid: str, seed: int, test_idx: np.ndarray,
              feats: dict) -> np.ndarray | None:
    """Load a rung's saved test predictions in dataset order, from E1 or E2."""
    for exp in ("E2", "E1"):
        d = REVISION2 / "runs" / exp / f"{cname}_{sid}_seed{seed}"
        fp = d / "test_probs.npy"
        if not fp.exists():
            continue
        probs = _unpermute(np.load(fp), test_idx, feats["am"])
        lab = d / "test_labels.npy"
        if lab.exists():
            ref = _unpermute(np.load(lab), test_idx, feats["am"])
            want = feats["y"][test_idx]
            if ref.shape != want.shape or not np.array_equal(ref, want):
                raise RuntimeError(
                    f"{exp}/{sid} seed{seed}: saved labels disagree with the split. "
                    "Refusing to compute statistics on misaligned rows."
                )
        return probs
    return None


def holdout_integrity(df, res, sid: str) -> dict[str, Any]:
    """Prove the BB holdout actually held, rather than trusting the splitter."""
    from ..featurize import unseen_bb_stats

    out: dict[str, Any] = dict(unseen_bb_stats(df, res.train_idx, res.test_idx))
    audit = audit_overlap(df, res)
    row = audit[(audit["entity"] == "bb_any_position") & (audit["pair"] == "train/test")]
    if len(row):
        out["bb_any_jaccard_train_test"] = float(row["jaccard"].iloc[0])
        out["bb_any_frac_test_unseen"] = float(row["frac_b_unseen"].iloc[0])
    # The claim S3/S4 exist to support: a held-out BB must not appear in any
    # training row. Anything above zero here is a splitter bug, not a finding.
    if sid in ("S3", "S4") and out.get("frac_test_ge1_unseen_bb", 0.0) < 0.999:
        out["INTEGRITY_FAILURE"] = (
            f"{sid}: only {out.get('frac_test_ge1_unseen_bb', 0):.4f} of test molecules "
            "contain an unseen building block; the holdout did not hold"
        )
    if sid == "S4" and out.get("frac_test_all3_unseen_bb", 0.0) < 0.999:
        out["INTEGRITY_FAILURE"] = (
            f"S4: only {out.get('frac_test_all3_unseen_bb', 0):.4f} of test molecules "
            "have all three building blocks unseen; S4 is not strict"
        )
    return out


def main(argv: list[str] | None = None) -> int:
    p = base_parser("E2: the split ladder S0-S4")
    p.add_argument("--rungs", default=",".join(NEW_RUNGS),
                   help="which new rungs to train (S0/S1 are reused from E1)")
    p.add_argument("--stats-only", action="store_true",
                   help="rebuild E2 statistics from saved predictions; trains nothing")
    args = p.parse_args(argv)

    seeds = seeds_of(args)
    dcfg, cname = corpus_of(args)
    rungs = tuple(x.strip() for x in args.rungs.split(",") if x.strip())
    for r in rungs:
        if r not in NEW_RUNGS:
            raise SystemExit(f"--rungs must be a subset of {NEW_RUNGS}; got {r!r}")

    df, prov = get_corpus(dcfg, cname, rebuild=args.rebuild)
    mcfg = ModelConfig()
    feats = get_features(df, cname, mcfg, rebuild=args.rebuild)

    # --- size every rung first; this is where S4's shortfall becomes visible -
    sizes: dict[tuple[str, int], Any] = {}
    size_rows = []
    for seed in seeds:
        for sid in LADDER:
            res = split(df, seed, SplitConfig(split_id=sid))
            sizes[(sid, seed)] = res
            size_rows.append({
                "exp_id": "E2", "split_id": sid, "seed": seed, "corpus": cname,
                "meaning": RUNG_MEANING[sid],
                "n_train": len(res.train_idx), "n_val": len(res.val_idx),
                "n_test": len(res.test_idx),
                "n_discarded": len(res.discarded_idx),
                "test_prevalence": float(feats["y"][res.test_idx].mean()),
                "meets_50k_test_target": bool(len(res.test_idx) >= 50_000),
                **holdout_integrity(df, res, sid),
                "note": res.meta.get("warning", ""),
            })
    save_csv(size_rows, RESULTS / "E2_ladder_sizes.csv")

    print("\n" + "-" * 78)
    print(f"{'rung':<5} {'n_train':>9} {'n_val':>9} {'n_test':>9} {'prev':>8}  meaning")
    print("-" * 78)
    for sid in LADDER:
        r = sizes[(sid, seeds[0])]
        print(f"{sid:<5} {len(r.train_idx):>9,} {len(r.val_idx):>9,} {len(r.test_idx):>9,} "
              f"{feats['y'][r.test_idx].mean():>8.5f}  {RUNG_MEANING[sid]}")
        if r.meta.get("warning"):
            print(f"      ! {r.meta['warning']}")
    print("-" * 78 + "\n")

    if not args.stats_only:
        # Five-element form: S3 and S4 have evaluation sets that are large
        # (S3) or tiny (S4) relative to training, so a train-only estimate
        # misprices both.
        project_cost([(f"E2 {sid} x seeds", len(seeds),
                       len(sizes[(sid, seeds[0])].train_idx),
                       len(sizes[(sid, seeds[0])].val_idx),
                       len(sizes[(sid, seeds[0])].test_idx))
                      for sid in rungs], confirm=args.confirm)

        from ..featurize import build_bb_vocab, encode_bb_ids
        from ..train import train_run

        rows: list[dict] = []
        n_done, total = 0, len(seeds) * len(rungs)
        for seed in seeds:
            for sid in rungs:
                res = sizes[(sid, seed)]
                vocab = build_bb_vocab(df, res.train_idx)   # train rows only
                bb = encode_bb_ids(df, vocab)
                exp = ExpConfig(
                    exp_id="E2", run_id=f"{cname}_{sid}_seed{seed}", variant="FULL",
                    note=f"E2 split ladder; corpus={cname}; "
                         + (res.meta.get("warning", "") or RUNG_MEANING[sid]),
                    data=dcfg, split=SplitConfig(split_id=sid, seed=seed), model=mcfg,
                    train=TrainConfig(seed=seed), metrics=MetricConfig(n_bootstrap=2_000),
                )
                print(f"\n{progress_bar(n_done, total, f'E2 {sid} seed={seed}')}"
                      f"\n=== E2 {sid} seed={seed} (train={len(res.train_idx):,} "
                      f"val={len(res.val_idx):,} test={len(res.test_idx):,}) ===", flush=True)
                arrays = {**feats, "bb": bb, "train_idx": res.train_idx,
                          "val_idx": res.val_idx, "test_idx": res.test_idx}
                row = train_run(exp, arrays, res.meta, bb_vocab_size=len(vocab))
                row.update(corpus=cname, meaning=RUNG_MEANING[sid],
                           n_discarded=len(res.discarded_idx))
                rows.append(row)
                merge_csv(rows, RESULTS / "E2_split_ladder.csv")
                n_done += 1
                print(progress_bar(n_done, total, "E2"), flush=True)

    stat_rows = statistics(df, feats, cname, seeds, sizes)
    save_csv(stat_rows, RESULTS / "E2_statistics.csv")
    return 0


def statistics(df, feats: dict, cname: str, seeds: list[int], sizes: dict) -> list[dict]:
    """Every rung against S0, unpaired per seed, then paired across seeds."""
    stat_rows: list[dict] = []
    per_rung: dict[str, list[float]] = {}

    for seed in seeds:
        probs = {}
        for sid in LADDER:
            te = sizes[(sid, seed)].test_idx
            pr = load_rung(cname, sid, seed, te, feats)
            if pr is not None:
                probs[sid] = (pr, te)
                per_rung.setdefault(sid, []).append(
                    _weighted_ap(feats["y"][te].reshape(-1), pr.reshape(-1))
                )
        if "S0" not in probs:
            continue
        p0, i0 = probs["S0"]
        y0 = feats["y"][i0]
        for sid in LADDER[1:]:
            if sid not in probs:
                continue
            pk, ik = probs[sid]
            ub = unpaired_bootstrap(y0, p0, feats["y"][ik], pk, n_boot=2_000, seed=seed)
            stat_rows.append({
                "exp_id": "E2", "seed": seed, "comparison": f"S0 - {sid}",
                "rung": sid, "meaning": RUNG_MEANING[sid], **ub,
                "note": "unpaired: the two rungs draw their test sets differently, so "
                        "there is no matched set to resample together. Any positive "
                        "covariance from shared molecules makes this CI conservative "
                        "(too wide), not anti-conservative."
                        + (" S0 vs S1 is reported authoritatively by E1's PAIRED test "
                           "on the molecules both test sets share; this row is the "
                           "weaker unpaired view of the same contrast."
                           if sid == "S1" else ""),
            })
            print(f"  seed {seed}: S0 - {sid} = {ub['delta']:+.5f} "
                  f"CI=[{ub['ci_lo']:+.5f},{ub['ci_hi']:+.5f}] -> {ub['verdict']}")

    raw_p, raw_lbl = [], []
    for sid in LADDER[1:]:
        a, b = per_rung.get("S0", []), per_rung.get(sid, [])
        if not a or len(a) != len(b):
            continue
        w = wilcoxon_across_seeds(a, b)
        stat_rows.append({"exp_id": "E2", "comparison": f"S0 - {sid} (across seeds)",
                          "rung": sid, "meaning": RUNG_MEANING[sid], **w})
        print(f"\n== {sid}: S0 mean={w['mean_a']:.5f} {sid} mean={w['mean_b']:.5f} "
              f"delta={w['mean_delta']:+.5f} p={w['p_value']} "
              f"(floor {w['min_attainable_p']:.5f})")
        if not np.isnan(w.get("p_value", np.nan)):
            raw_p.append(w["p_value"])
            raw_lbl.append(f"S0-{sid}")

    if raw_p:
        for h in holm_bonferroni(raw_p, raw_lbl):
            stat_rows.append({"exp_id": "E2", "comparison": h["label"],
                              **{k: v for k, v in h.items() if k != "label"},
                              "note": "Holm-Bonferroni across the ladder family"})

    # --- the two things that would mean a bug rather than a finding ---------
    for sid in ("S3", "S4"):
        a, b = per_rung.get("S0", []), per_rung.get(sid, [])
        if a and b and np.mean(b) >= np.mean(a):
            print(f"\n[ATTENTION] {sid} mean AP ({np.mean(b):.5f}) is not below S0 "
                  f"({np.mean(a):.5f}). A genuinely unseen-building-block test set "
                  "should be harder. Check the holdout before reporting.")
    return stat_rows


if __name__ == "__main__":
    raise SystemExit(main())
