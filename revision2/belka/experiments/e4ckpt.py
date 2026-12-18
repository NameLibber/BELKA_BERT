"""E4ckpt -- rebuild a deleted FULL checkpoint so geometry can be measured.

Why this module exists
----------------------
E19 (embedding geometry) and E8 (branch probes) read weights, not predictions.
Most of the campaign's analyses read ``test_probs.npy``, which survived the
checkpoint cleanup; these two do not. After the cleanup only S0 and S4 FULL
weights remained, so the geometry story had a hole exactly in the middle of
the ladder -- at S3, the rung where the architecture's value has already
decayed but has not yet reversed.

Re-running ``e4 --split S3 --variants FULL`` does not fill it. E4 skips any run
whose manifest exists, by design: Rule 7 says assume interruption, and a
manifest means the run finished. The manifests are all there; only the weights
are gone. E4 therefore reported three skips in thirteen seconds and E19 still
found nothing to load.

What this does instead
----------------------
Retrains those runs into ``runs/E4ckpt/``, a separate experiment directory, and
leaves everything about the original E4 run untouched -- its manifest, its
predictions, its row in ``E4_ablations.csv``, and the statistics derived from
it. ``rebuild_from_manifests("E4", ...)`` globs ``runs/E4/*/manifest.json`` and
so cannot see these, which is the point: a checkpoint rebuild must not be able
to edit the published ablation table.

The rebuilt run is a different draw from the same recipe, not a bit-exact copy
-- cuDNN kernel selection and non-deterministic reductions alone rule that out.
So this module also asks E16's question of its own output: how far did the
rebuild move, measured in the across-seed spread of the ORIGINAL S3 FULL arm?
A rebuild that lands outside that spread is a warning that the weights being
handed to E19 are not representative of the model the paper reports, and it is
written into the CSV's ``note`` column as one.

Usage
-----
    python -m belka.experiments.e4ckpt --split S3 --seeds 42,123,456
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ..config import ExpConfig, MetricConfig, ModelConfig, SplitConfig, TrainConfig
from ..progress import progress_bar
from ..splits import split
from .common import (
    RESULTS,
    base_parser,
    corpus_of,
    get_corpus,
    get_features,
    merge_csv_on,
    project_cost,
    seeds_of,
)
from .e4 import FAMILY

EXP_ID = "E4ckpt"
KEYS = ("corpus", "split_id", "variant", "seed")

# Keep this in step with e8.extract_embeddings, which looks for these two names
# in this order. A rebuild that writes weights under some third name would run
# to completion, cost GPU hours, and still leave E19 reporting "no checkpoint".
CKPT_NAMES = ("best.pt", "last.pt")


def _run_id(cname: str, sid: str, variant: str, seed: int) -> str:
    return f"{cname}_{sid}_{variant}_seed{seed}"


def _has_weights(run_dir) -> bool:
    return any((run_dir / n).exists() for n in CKPT_NAMES)


def _e4_arm(d: pd.DataFrame, cname: str, sid: str, variant: str) -> pd.DataFrame:
    """Rows of ONE E4 arm, on one corpus, at one rung.

    Three things here were wrong on the first pass and each returned an empty
    frame rather than an error. ``corpus`` is absent from a table rebuilt from
    manifests, and ``d.get("corpus") == cname`` on a missing column compares
    None to a string and silently matches nothing. ``variant`` is the model
    variant, which FULL shares with three optimisation arms. And the run_id
    prefix is the only corpus marker that has always been present.
    """
    if "run_id" in d.columns:
        d = d[d.run_id.astype(str).str.startswith(f"{cname}_")]
    elif "corpus" in d.columns:
        d = d[d.corpus.astype(str) == cname]
    col = "ablation" if "ablation" in d.columns else "variant"
    return d[(d.split_id == sid) & (d[col].astype(str) == variant)]


def _original_spread(cname: str, sid: str, variant: str) -> tuple[float, float, int]:
    """Mean, SD and n of the original arm's micro-AP, from the E4 table.

    The SD is the yardstick the move is measured in, so it comes from every
    seed of the original arm, not only from the seeds being rebuilt.
    """
    path = RESULTS / "E4_ablations.csv"
    if not path.exists():
        return float("nan"), float("nan"), 0
    d = _e4_arm(pd.read_csv(path), cname, sid, variant)
    if "micro_AP" not in d.columns or d.empty:
        return float("nan"), float("nan"), 0
    v = d.micro_AP.dropna().to_numpy(dtype=float)
    if len(v) < 2:
        return (float(v.mean()) if len(v) else float("nan")), float("nan"), len(v)
    return float(v.mean()), float(v.std(ddof=1)), len(v)


def _original_seed_score(cname: str, sid: str, variant: str, seed: int) -> float:
    path = RESULTS / "E4_ablations.csv"
    if not path.exists():
        return float("nan")
    d = _e4_arm(pd.read_csv(path), cname, sid, variant)
    d = d[d.seed == seed]
    if d.empty or "micro_AP" not in d.columns:
        return float("nan")
    return float(d.micro_AP.iloc[0])


def _row(cname: str, sid: str, variant: str, seed: int, new: float,
         wall, o_mean: float, o_sd: float, o_n: int) -> dict:
    """One fidelity comparison: how far did the rebuild move, in the
    ORIGINAL arm's across-seed SD?"""
    orig = _original_seed_score(cname, sid, variant, seed)
    delta = new - orig
    delta_sd = delta / o_sd if np.isfinite(o_sd) and o_sd > 0 else float("nan")
    ok = bool(np.isfinite(delta_sd)) and abs(delta_sd) <= 1.0
    return {
        "exp_id": EXP_ID, "analysis": "checkpoint_rebuild",
        "corpus": cname, "split_id": sid, "variant": variant, "seed": seed,
        "run_id": _run_id(cname, sid, variant, seed),
        "micro_AP_rebuilt": new,
        "micro_AP_original": orig,
        "delta": delta,
        "original_arm_mean": o_mean,
        "original_arm_sd": o_sd,
        "original_arm_n_seeds": o_n,
        "delta_in_original_sd": delta_sd,
        "rebuild_verdict": ("REPRESENTATIVE" if ok
                            else "NO ORIGINAL SD" if not np.isfinite(delta_sd)
                            else "MOVED"),
        "wall_clock_s": wall,
        "note": ("weights restored for E19/E8; the published E4 row is "
                 "unchanged and this score is not used for any claim"
                 + ("" if ok else
                    "  CONTRADICTS-REBUILD-FIDELITY: the rebuilt run lands "
                    "more than one across-seed SD from the original, so the "
                    "geometry measured on these weights may not describe "
                    "the model the paper reports")),
    }


def _compare_only(cname: str, sid: str, variant: str, seeds: list[int]) -> int:
    """Recompute the fidelity table from manifests already on disk.

    The weights cost GPU hours; the comparison costs nothing, and the first
    run of this module produced the weights but not a usable comparison. A
    retrain to recover a number that is already written down would be waste.
    """
    from ..config import REVISION2

    o_mean, o_sd, o_n = _original_spread(cname, sid, variant)
    rows = []
    for seed in seeds:
        man = (REVISION2 / "runs" / EXP_ID / _run_id(cname, sid, variant, seed)
               / "manifest.json")
        if not man.exists():
            print(f"[e4ckpt] no manifest for seed {seed}; skipping")
            continue
        d = json.loads(man.read_text(encoding="utf-8"))
        tm = d.get("extra", {}).get("test_metrics", {}) or {}
        rows.append(_row(cname, sid, variant, seed,
                         float(tm.get("micro_AP", float("nan"))),
                         d.get("wall_clock_s"), o_mean, o_sd, o_n))
    if not rows:
        print("[e4ckpt] nothing to compare")
        return 1
    merge_csv_on(rows, RESULTS / "E4ckpt_rebuild.csv", KEYS)
    return _report(rows, o_sd, o_n)


def _report(rows: list[dict], o_sd: float, o_n: int) -> int:
    d = pd.DataFrame(rows)
    print("\n" + "=" * 78)
    print("  E4ckpt: rebuilt weights against the original arm")
    print("=" * 78)
    print(d[["seed", "micro_AP_original", "micro_AP_rebuilt", "delta",
             "delta_in_original_sd", "rebuild_verdict"]].to_string(
                 index=False, float_format=lambda x: f"{x:.4f}"))
    moved = d[d.rebuild_verdict == "MOVED"]
    unknown = d[d.rebuild_verdict == "NO ORIGINAL SD"]
    # A check that could not run is not a check that passed. The first version
    # of this block printed "every rebuilt run lands within one across-seed
    # SD" while every delta was NaN and the SD was NaN over zero seeds,
    # because len(moved) was zero either way.
    if len(unknown):
        print(f"\n  [WARN] {len(unknown)} of {len(d)} rebuilt run(s) could not "
              f"be checked: no original score was found for that arm, so "
              f"fidelity is UNKNOWN, not confirmed.")
    elif len(moved):
        print(f"\n  {len(moved)} rebuilt run(s) landed outside one across-seed "
              f"SD of the original arm. The geometry computed on these weights "
              f"carries that caveat.")
    else:
        print(f"\n  Every rebuilt run lands within one across-seed SD of the "
              f"original arm (SD = {o_sd:.4f} over {o_n} seeds).")
    print("=" * 78)
    return 1 if len(unknown) else 0


def main(argv: list[str] | None = None) -> int:
    p = base_parser("E4ckpt: retrain a FULL arm whose weights were deleted, "
                    "into a separate run directory, so E19/E8 can read them")
    p.add_argument("--split", default="S3",
                   choices=("S0", "S1", "S2", "S3", "S4"),
                   help="rung whose checkpoint is missing (default S3)")
    p.add_argument("--variant", default="FULL",
                   help="arm to rebuild; FULL is the one the geometry uses")
    p.add_argument("--force", action="store_true",
                   help="retrain even if this module already built the weights")
    p.add_argument("--compare-only", action="store_true",
                   help="recompute the fidelity comparison from manifests "
                        "already on disk; no GPU, no retraining")
    args = p.parse_args(argv)

    seeds = seeds_of(args)
    sid, variant = args.split, args.variant
    if variant not in FAMILY:
        raise SystemExit(f"unknown variant {variant!r}; known: {list(FAMILY)}")
    mvar, over = FAMILY[variant]

    dcfg, cname = corpus_of(args)

    if args.compare_only:
        return _compare_only(cname, sid, variant, seeds)

    mcfg = ModelConfig()
    df, _prov = get_corpus(dcfg, cname, rebuild=args.rebuild)
    feats = get_features(df, cname, mcfg, rebuild=args.rebuild)

    from ..config import REVISION2
    todo, already = [], []
    for seed in seeds:
        rd = REVISION2 / "runs" / EXP_ID / _run_id(cname, sid, variant, seed)
        (todo if args.force or not _has_weights(rd) else already).append(seed)
    if already:
        print(f"[e4ckpt] weights already rebuilt for seed(s) "
              f"{', '.join(map(str, already))}; use --force to redo", flush=True)
    if not todo:
        print("[e4ckpt] nothing to do")
        return 0

    # ---- DAPT, exactly as E4 builds it -----------------------------------
    from ..dapt import DaptConfig, build, is_built, path_for

    dcfg_dapt = DaptConfig()
    if not is_built(dcfg_dapt):
        print(f"[dapt] building {dcfg_dapt.tag()}", flush=True)
        build(dcfg_dapt)
    dapt_path = str(path_for(dcfg_dapt))
    print(f"[dapt] using {dapt_path}", flush=True)

    res0 = split(df, todo[0], SplitConfig(split_id=sid, seed=todo[0]))
    n_tr, n_va, n_te = len(res0.train_idx), len(res0.val_idx), len(res0.test_idx)
    print(f"\n{sid}: train={n_tr:,} val={n_va:,} test={n_te:,} "
          f"prevalence={feats['y'][res0.test_idx].mean():.5f}\n", flush=True)

    tc = TrainConfig()
    epochs = tc.epochs_head + (0 if over.get("do_finetune") is False
                               else tc.epochs_finetune)
    project_cost([(f"E4ckpt {variant} x{len(todo)} seeds", len(todo),
                   n_tr, n_va, n_te, epochs)], confirm=args.confirm)

    from ..featurize import build_bb_vocab, encode_bb_ids
    from ..train import train_run

    o_mean, o_sd, o_n = _original_spread(cname, sid, variant)

    rows: list[dict] = []
    for i, seed in enumerate(todo):
        res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
        vocab = build_bb_vocab(df, res.train_idx)
        bb = encode_bb_ids(df, vocab)
        arrays = {**feats, "bb": bb, "train_idx": res.train_idx,
                  "val_idx": res.val_idx, "test_idx": res.test_idx}
        rid = _run_id(cname, sid, variant, seed)
        exp = ExpConfig(
            exp_id=EXP_ID, run_id=rid, variant=mvar,
            note=(f"E4ckpt: retrain of E4 {variant} {sid} seed{seed} for the sole "
                  f"purpose of restoring weights E19/E8 can read. The original "
                  f"E4 run's manifest, predictions and CSV row are untouched; "
                  f"this run contributes nothing to E4_ablations.csv."),
            data=dcfg, split=SplitConfig(split_id=sid, seed=seed),
            model=ModelConfig(),
            train=TrainConfig(seed=seed, **over),
            metrics=MetricConfig(n_bootstrap=2_000),
        )
        print(f"\n{progress_bar(i, len(todo), f'E4ckpt {variant} seed={seed}')}"
              f"\n=== E4ckpt {variant} seed={seed} on {sid} ===", flush=True)
        row = train_run(exp, arrays, res.meta, bb_vocab_size=len(vocab),
                        dapt_path=dapt_path)

        rows.append(_row(cname, sid, variant, seed,
                         float(row.get("micro_AP", float("nan"))),
                         row.get("wall_clock_s"), o_mean, o_sd, o_n))
        merge_csv_on(rows, RESULTS / "E4ckpt_rebuild.csv", KEYS)
        print(progress_bar(i + 1, len(todo), "E4ckpt"), flush=True)

    (RESULTS / "E4ckpt_rebuild.manifest.json").write_text(json.dumps({
        "exp_id": EXP_ID, "corpus": cname, "split_id": sid, "variant": variant,
        "seeds": todo, "n_rows": len(rows),
        "purpose": ("restore deleted FULL weights so E19 embedding geometry and "
                    "E8 branch probes can be computed at this rung"),
        "isolation": ("writes to runs/E4ckpt/ and results/E4ckpt_rebuild.csv "
                      "only; rebuild_from_manifests('E4', ...) globs "
                      "runs/E4/*/manifest.json and cannot reach these runs"),
        "criterion": ("rebuild_verdict REPRESENTATIVE when "
                      "|delta_in_original_sd| <= 1, where the SD is the "
                      "across-seed SD of the ORIGINAL arm"),
        "n_representative": int(sum(r["rebuild_verdict"] == "REPRESENTATIVE"
                                    for r in rows)),
        "n_moved": int(sum(r["rebuild_verdict"] == "MOVED" for r in rows)),
    }, indent=2), encoding="utf-8")

    return _report(rows, o_sd, o_n)


if __name__ == "__main__":
    sys.exit(main())
