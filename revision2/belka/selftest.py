"""E0 acceptance test: the whole pipeline on a smoke subset, under 5 minutes.

Run it with::

    .venv/Scripts/python.exe -m belka.selftest

It exercises every module that E1 and E2 depend on, and writes exactly one CSV
and one manifest so that the campaign's "a result without a manifest does not
exist" rule is enforced from the very first run.

Deliberately checks correctness, not performance: the smoke corpus is far too
small for its AP to mean anything, so the assertions are about invariants
(does the weighted AP estimator agree with sklearn, is the triplet grouping
provably vacuous, does an unseen-BB split actually contain unseen BBs).
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import BB_COLS, PROTEINS, SMILES_COL
from .config import (
    REVISION2,
    DataConfig,
    ExpConfig,
    MetricConfig,
    ModelConfig,
    SplitConfig,
    TrainConfig,
)

OK, FAIL = "  [ok]  ", "  [FAIL]"
_failures: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print((OK if cond else FAIL) + f" {name}" + (f" -- {detail}" if detail else ""), flush=True)
    if not cond:
        _failures.append(name)


def main() -> int:
    t0 = time.time()
    print("=" * 72)
    print("BELKA revision2 selftest (E0 acceptance)")
    print("=" * 72)

    # -- 1. metric estimator agreement -------------------------------------
    from sklearn.metrics import average_precision_score

    from .metrics import _ap_from_sorted, _weighted_ap, evaluate
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.04).astype(float)
    s = np.clip(y * 0.4 + rng.random(5000) * 0.6, 0, 1)
    mine, theirs = _weighted_ap(y, s), average_precision_score(y, s)
    check("weighted AP matches sklearn", abs(mine - theirs) < 1e-9, f"{mine:.10f} vs {theirs:.10f}")

    # The bootstrap sorts once and re-indexes weights per resample. Guard that
    # the fast path stays bit-identical to the sort-every-call reference.
    w = rng.integers(0, 4, len(y)).astype(float)
    order = np.argsort(-s, kind="stable")
    fast = _ap_from_sorted(y[order], w[order])
    slow = _weighted_ap(y, s, w)
    check("sorted-once bootstrap path is exact", fast == slow, f"{fast!r} vs {slow!r}")
    check("AP is invariant to monotone score transforms",
          abs(_weighted_ap(y, s) - _weighted_ap(y, np.clip(s * 0.8 + 0.05, 0, 1))) < 1e-12,
          "confirms AP is rank-based")

    # train.eval_row_order duplicates LengthBucketSampler's arithmetic so that
    # saved predictions can be mapped back to dataset positions. If the two
    # ever diverge, every paired comparison silently compares mismatched rows.
    from .train import LengthBucketSampler, eval_row_order

    lens = rng.integers(8, 96, 4_321).astype(np.int32)
    for bs, pool in ((32, 50), (16, 3), (7, 1), (64, 10)):
        sampler = LengthBucketSampler(lens, bs, pool, seed=42, shuffle=False)
        from_sampler = np.concatenate([np.asarray(b) for b in sampler])
        helper = eval_row_order(lens, bs, pool)
        check(f"eval_row_order matches the sampler (bs={bs}, pool={pool})",
              np.array_equal(from_sampler, helper),
              "guards the un-permutation used by every paired comparison")
    check("eval_row_order is a true permutation",
          np.array_equal(np.sort(eval_row_order(lens, 32, 50)), np.arange(len(lens))),
          "every test row appears exactly once")

    # The sampler now records what it emitted, which is what train_run saves;
    # these pin the recorded path, the reconstruction fallback, and the
    # refusal to reorder with an order that does not fit the data.
    from .order import load_emission_order, to_dataset_order

    sampler = LengthBucketSampler(lens, 32, 50, seed=42, shuffle=False)
    emitted = np.concatenate([np.asarray(b) for b in sampler])
    check("sampler records the order it emitted",
          sampler.last_order is not None and np.array_equal(sampler.last_order, emitted),
          "this recorded order is what train_run writes to test_row_order.npy")

    shuffled = LengthBucketSampler(lens, 32, 50, seed=42, shuffle=True)
    emitted_shuf = np.concatenate([np.asarray(b) for b in shuffled])
    check("recorded order is correct under shuffling too",
          np.array_equal(shuffled.last_order, emitted_shuf)
          and np.array_equal(np.sort(shuffled.last_order), np.arange(len(lens))),
          "eval_row_order cannot reconstruct this case; only the record can")

    values = rng.random((len(lens), 3))
    permuted = values[emitted]
    check("to_dataset_order inverts the loader permutation",
          np.array_equal(to_dataset_order(permuted, emitted), values),
          "the operation E1's paired bootstrap was missing")
    for bad, why in ((emitted[:-1], "wrong length"), (np.r_[emitted[:-1], emitted[0]], "not a permutation")):
        try:
            to_dataset_order(permuted, bad)
            ok = False
        except ValueError:
            ok = True
        check(f"to_dataset_order refuses an order that is {why}", ok,
              "a silently-wrong reorder is the failure mode being guarded")

    tmp = Path(tempfile.mkdtemp())
    order, prov = load_emission_order(tmp, lens, 32, 50)
    check("load_emission_order falls back to reconstruction and says so",
          prov == "reconstructed" and np.array_equal(order, emitted))
    np.save(tmp / "test_row_order.npy", emitted)
    order, prov = load_emission_order(tmp, lens, 32, 50)
    check("load_emission_order prefers the recorded order and says so",
          prov == "recorded" and np.array_equal(order, emitted))
    np.save(tmp / "test_row_order.npy", emitted[::-1].copy())
    try:
        load_emission_order(tmp, lens, 32, 50)
        ok = False
    except RuntimeError:
        ok = True
    check("load_emission_order raises when record and reconstruction disagree", ok,
          "that disagreement means every reconstructed-order analysis is suspect")
    shutil.rmtree(tmp, ignore_errors=True)

    # -- 2. corpus construction (real pivot, real prevalence control) ------
    from .data import build_corpus
    # Sample row groups spread across the file, not the head: train.parquet is
    # ordered by building block, so its first 100,000 molecules share nearly
    # every BB and carry a ~0.6% positive rate against the global 1.53%.
    dcfg = DataConfig(row_group_stride=60, neg_sample_frac=0.02,
                      binder_cap=1_500, negative_ratio=9.0)
    print("\n[1/6] building smoke corpus from train.parquet ...", flush=True)
    df, prov = build_corpus(dcfg)
    ach = prov["achieved"]
    print(f"      n={ach['n_molecules']:,} molecule_pos_rate={ach['molecule_pos_rate']:.4f} "
          f"micro_prev={ach['micro_pair_prevalence']:.4f}")
    check("pivot produced molecule-level rows", df[SMILES_COL].is_unique)
    check("prevalence control hit ~10% molecule rate", 0.08 <= ach["molecule_pos_rate"] <= 0.12,
          f"{ach['molecule_pos_rate']:.4f}")
    check("micro prevalence is ~1/3 of molecule rate",
          0.2 < ach["micro_pair_prevalence"] / ach["molecule_pos_rate"] < 0.45,
          f"ratio={ach['micro_pair_prevalence'] / ach['molecule_pos_rate']:.3f}")

    # -- 3. the split ladder ------------------------------------------------
    from .splits import assignment_agreement, audit_overlap, split, triplet_group_sizes
    print("\n[2/6] split ladder ...", flush=True)
    gs = triplet_group_sizes(df)
    check("bb_triplet group size max == 1 (grouping is vacuous)", gs["grouping_is_vacuous"],
          f"max={gs['max_group_size']} mean={gs['mean_group_size']:.4f}")

    # holdout_frac=0.5 for the smoke corpus only: S4's pool scales as f**3, and
    # the campaign value of 0.27 yields too few molecules at n=15k to test.
    results = {}
    for sid in ("S0", "S1", "S2", "S3", "S4"):
        res = split(df, 42, SplitConfig(split_id=sid, holdout_frac=0.5))
        results[sid] = res
        rc = res.row_counts
        print(f"      {sid}: train={rc['n_train']:,} val={rc['n_val']:,} "
              f"test={rc['n_test']:,} discard={rc['n_discarded']:,}")
        check(f"{sid} partitions are disjoint",
              len(set(res.train_idx) & set(res.test_idx)) == 0
              and len(set(res.train_idx) & set(res.val_idx)) == 0)
        check(f"{sid} has a non-empty test set", len(res.test_idx) > 0)

    agree = assignment_agreement(results["S0"], results["S1"], len(df))
    print(f"      S0 vs S1 assignment agreement={agree['assignment_agreement']:.4f} "
          f"test Jaccard={agree['test_set_jaccard']:.4f}")

    aud = audit_overlap(df, results["S1"])
    bb_rows = aud[(aud.pair == "train/test") & (aud.entity.isin(["bb1", "bb2", "bb3"]))]
    # The leakage-relevant direction is frac_b_unseen (test BBs absent from
    # train), not Jaccard. On the full 3M corpus both say the same thing
    # (Jaccard 1.0, frac_unseen 0.0), but on a small corpus the test set simply
    # contains fewer distinct BBs than train, which depresses Jaccard without
    # any BB being held out. Asserting on Jaccard would make this check a
    # corpus-size test rather than a leakage test.
    check("S1 leaves essentially no test building block unseen in train",
          bool((bb_rows.frac_b_unseen < 0.01).all()),
          f"frac_unseen={[round(v, 4) for v in bb_rows.frac_b_unseen]} "
          f"jaccard={[round(v, 4) for v in bb_rows.jaccard]}")

    aud4 = audit_overlap(df, results["S4"])
    row4 = aud4[aud4.pair == "test_only"].iloc[0]
    check("S4 test molecules have all 3 BBs unseen",
          row4["frac_test_all3_unseen_bb"] > 0.95,
          f"frac={row4['frac_test_all3_unseen_bb']:.3f}")

    # -- 4. featurisation ---------------------------------------------------
    from .featurize import build_bb_vocab, build_fp_memmap, build_token_memmaps, encode_bb_ids, unseen_bb_stats
    print("\n[3/6] featurising ...", flush=True)
    mcfg = ModelConfig()
    work = REVISION2 / "runs" / "E0" / "selftest"
    work.mkdir(parents=True, exist_ok=True)
    smiles = df[SMILES_COL].tolist()
    fp_path = build_fp_memmap(smiles, work / "fp_packed.npy", mcfg, log_every=0)
    ids_path, am_path = build_token_memmaps(smiles, work / "tok", mcfg)
    res0 = results["S0"]
    vocab = build_bb_vocab(df, res0.train_idx, work / "bb_vocab.json")
    bb = encode_bb_ids(df, vocab)
    ids = np.load(ids_path, mmap_mode="r")
    am = np.load(am_path, mmap_mode="r")
    fp = np.load(fp_path, mmap_mode="r")
    labels = df[list(PROTEINS)].to_numpy().astype(np.float32)
    check("token lengths below max_len", int(am.sum(1).max()) <= mcfg.max_len,
          f"max={int(am.sum(1).max())} mean={am.sum(1).mean():.1f}")
    check("ECFP is not all zeros", int(np.unpackbits(np.asarray(fp[:256]), axis=1).sum()) > 0)
    check("BB vocab built from train rows only", len(vocab) <= 2 + len(
        set(df.iloc[res0.train_idx][BB_COLS[0]]) | set(df.iloc[res0.train_idx][BB_COLS[1]])
        | set(df.iloc[res0.train_idx][BB_COLS[2]])), f"|vocab|={len(vocab)}")

    s4 = results["S4"]
    oov = unseen_bb_stats(df, s4.train_idx, s4.test_idx)
    bb_s4 = encode_bb_ids(df, build_bb_vocab(df, s4.train_idx))
    frac_unk = float((bb_s4[s4.test_idx] == 1).mean())
    print(f"      S4 OOV: {oov['frac_test_all3_unseen_bb']:.3f} of test has all 3 unseen; "
          f"{frac_unk:.3f} of test BB ids resolve to [UNK]")
    check("S4 unseen BBs route to [UNK]", frac_unk > 0.9, f"{frac_unk:.3f}")

    # -- 5. statistics ------------------------------------------------------
    from .stats import holm_bonferroni, paired_bootstrap, verdict_from_ci, wilcoxon_across_seeds
    print("\n[4/6] statistics ...", flush=True)
    yy = labels[:2000]
    sa = np.clip(yy * 0.5 + rng.random(yy.shape) * 0.5, 0, 1)
    sb = np.clip(yy * 0.2 + rng.random(yy.shape) * 0.8, 0, 1)
    pb = paired_bootstrap(yy, sa, sb, n_boot=200, seed=1)
    check("paired bootstrap finds a real difference", pb["verdict"] == "SUPPORTED",
          f"delta={pb['delta']:.4f} CI=[{pb['ci_lo']:.4f},{pb['ci_hi']:.4f}]")
    check("identical scores are indistinguishable",
          paired_bootstrap(yy, sa, sa.copy(), n_boot=100, seed=1)["verdict"] == "INDISTINGUISHABLE")
    w = wilcoxon_across_seeds([0.79, 0.80, 0.78, 0.81, 0.80], [0.74, 0.75, 0.73, 0.76, 0.75])
    check("Wilcoxon runs with n=5 seeds", np.isfinite(w["p_value"]), f"p={w['p_value']:.4f}")
    check("Wilcoxon refuses to over-claim at n=3",
          "n>=5" in wilcoxon_across_seeds([1, 2, 3], [1, 2, 4])["note"])
    hb = holm_bonferroni([0.001, 0.02, 0.04, 0.3], ["a", "b", "c", "d"])
    check("Holm-Bonferroni is monotone and adjusts upward",
          all(hb[i]["p_adjusted"] >= hb[i]["p_raw"] for i in range(4))
          and hb[0]["p_adjusted"] <= hb[1]["p_adjusted"])
    check("verdict vocabulary is CI-driven",
          verdict_from_ci(0.01, -0.01, 0.03) == "INDISTINGUISHABLE"
          and verdict_from_ci(-0.05, -0.08, -0.02) == "HARMFUL")

    # -- 6. a real (tiny) training run -------------------------------------
    print("\n[5/6] training one smoke run ...", flush=True)
    import torch
    from .train import train_run
    exp = ExpConfig(
        exp_id="E0", run_id="selftest", variant="FULL",
        note="E0 smoke run; corpus far too small for the AP to be meaningful",
        data=dcfg,
        split=SplitConfig(split_id="S0"),
        model=mcfg,
        train=TrainConfig(epochs_head=1, epochs_finetune=1, batch_size=32, resume=False,
                          amp_dtype="bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "fp32"),
        metrics=MetricConfig(n_bootstrap=200),
    )
    arrays = {"ids": ids, "am": am, "fp": fp, "bb": bb, "y": labels,
              "train_idx": res0.train_idx, "val_idx": res0.val_idx, "test_idx": res0.test_idx}
    row = train_run(exp, arrays, res0.meta, bb_vocab_size=len(vocab))

    print(f"      test micro AP={row['micro_AP']:.4f} prevalence={row['micro_prevalence']:.4f} "
          f"lift={row['micro_AP_lift']:.2f} EF@1%={row['micro_EF@1%']:.2f}")
    required = ["micro_prevalence", "micro_AP", "micro_AP_lift", "micro_ROC_AUC",
                "micro_EF@0p1%", "micro_EF@1%", "micro_EF@5%", "micro_ECE", "micro_MCE",
                "micro_Brier", "cardinality_MAE", "cardinality_bias", "cardinality_confusion",
                "micro_n", "micro_n_pos", "micro_AP_ci_lo", "micro_AP_ci_hi"]
    missing = [k for k in required if k not in row]
    check("metric suite is complete", not missing, f"missing={missing}")
    for p in PROTEINS:
        check(f"{p} has prevalence beside AP", f"{p}_AP" in row and f"{p}_prevalence" in row)
    check("cardinality confusion is 4x4", np.asarray(row["cardinality_confusion"]).shape == (4, 4))
    check("AP beats prevalence on the smoke run", row["micro_AP"] > row["micro_prevalence"],
          f"AP={row['micro_AP']:.4f} vs prev={row['micro_prevalence']:.4f}")

    # -- 7. outputs: exactly one CSV and one manifest -----------------------
    print("\n[6/6] writing outputs ...", flush=True)
    out_csv = REVISION2 / "results" / "E0_selftest.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    flat = {k: (str(v) if isinstance(v, list) else v) for k, v in row.items()}
    pd.DataFrame([flat]).to_csv(out_csv, index=False)
    man = exp.run_dir / "manifest.json"
    check("CSV written", out_csv.exists(), str(out_csv))
    check("manifest written", man.exists(), str(man))
    import json
    md = json.loads(man.read_text(encoding="utf-8"))
    for key in ("git", "libraries", "hardware", "config", "seed", "split_id", "row_counts", "wall_clock_s"):
        check(f"manifest records {key}", key in md and md[key] not in (None, {}))
    check("manifest records GPU", "gpu_name" in md["hardware"] or not md["hardware"].get("cuda_available"),
          md["hardware"].get("gpu_name", "cpu-only"))
    check("manifest records per-epoch val metrics", len(md["epoch_metrics"]) >= 1,
          f"{len(md['epoch_metrics'])} epochs")

    elapsed = time.time() - t0
    print("\n" + "=" * 72)
    check("completed within the 5 minute budget", elapsed < 300, f"{elapsed:.1f}s")
    if _failures:
        print(f"SELFTEST FAILED: {len(_failures)} check(s): {', '.join(_failures)}")
        return 1
    print(f"SELFTEST PASSED in {elapsed:.1f}s")
    print(f"  CSV      {out_csv}")
    print(f"  manifest {man}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
