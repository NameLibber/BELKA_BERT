"""E10 -- the official Kaggle test split, the gap the rejection called fatal.

**What this closes.** The submission reported no comparison to the competition
whose data it used. Reviewer 2's first point is that omission, and it is the
single most damaging gap in the paper: a leaderboard exists, 1,951 teams are on
it, and the manuscript neither places itself on it nor says why not.

**The external-validation argument, and why it is the real prize.** The
official test set was built from building blocks and reactions deliberately
withheld from training. Structurally that is our S4 rung -- all three blocks
unseen -- not our S0 one. So the split ladder makes a *falsifiable prediction*
about the Kaggle score before we ever see it: it should land near the S4 result,
far below the S0 number the paper led with. If it does, the ladder is validated
by an external, blind, pre-existing benchmark, and that is a far stronger claim
than any internal split comparison. If it lands near S0 instead, the ladder is
wrong and we say so.

This file therefore measures the S4-likeness of the official set directly --
what fraction of its molecules contain a building block the model never saw --
rather than asserting it from the competition description.

**Scoring.** The official labels are private. This module writes a valid
submission and reports the prediction; it does **not** submit. The brief is
explicit that submission needs the user's hands and account, and
``print_submission_instructions`` prints the exact steps.

**On the metric.** Whether the competition's average precision is the same
estimand as our micro-AP has to be confirmed against the competition's own
evaluation page, not assumed. ``METRIC_NOTE`` records what still needs
verifying so the comparison is not quietly apples-to-oranges.

Outputs ``results/E10_kaggle.csv``, ``results/E10_leaderboard_comparison.csv``,
``results/E10_coverage.csv`` and ``submissions/``.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from .. import BB_COLS, PROTEINS
from ..config import REVISION2, ModelConfig, SplitConfig
from ..manifest import git_provenance, hardware, library_versions
from ..progress import progress_bar
from ..splits import split
from .common import (
    FEATURES,
    RESULTS,
    base_parser,
    corpus_of,
    get_corpus,
    merge_csv,
    merge_csv_on,
    save_csv,
    seeds_of,
)

# An E10 prediction row is about one submission FILE; a coverage row is about
# one corpus/rung/seed vocabulary. Keyed on those, running the 500k arm after
# the 3M arm leaves the 3M rows standing -- which it did not, and because 4
# rows replaced 4 rows the shrink guard never fired.
E10_KAGGLE_KEYS = ("analysis", "corpus", "path")
E10_COV_KEYS = ("corpus", "split_id_of_vocab", "seed")

REPO = REVISION2.parent
TEST_PARQUET = REPO / "test.parquet"
SAMPLE_SUB = REPO / "sample_submission.csv"
SUBMISSIONS = REVISION2 / "submissions"

SMILES = "molecule_smiles"
PROTEIN = "protein_name"

METRIC_NOTE = (
    "VERIFY BEFORE PUBLISHING: the competition scored submissions with average "
    "precision, but whether it pooled all (molecule, protein) rows into ONE "
    "ranking (our micro-AP) or averaged per-protein APs (our macro-AP) changes "
    "the number, and so does any per-protein weighting. Both are computed here "
    "so the comparison can be stated in whichever form the official evaluation "
    "page defines. Do not claim leaderboard-comparability until that page is "
    "checked."
)


# -------------------------------------------------------------- the test set ---
def load_kaggle_test() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read the official test set and verify it against sample_submission.

    Returns ``(pairs, molecules, provenance)``: the full (molecule, protein)
    row set in submission order, the unique molecules to featurise once, and
    the schema facts the paper's Methods has to state.
    """
    if not TEST_PARQUET.exists():
        raise SystemExit(f"missing {TEST_PARQUET}")
    pairs = pd.read_parquet(TEST_PARQUET)
    for col in ("id", SMILES, PROTEIN, *BB_COLS):
        if col not in pairs.columns:
            raise SystemExit(f"{TEST_PARQUET.name} lacks required column {col!r}")

    prov: dict = {
        "test_parquet": str(TEST_PARQUET),
        "n_rows": int(len(pairs)),
        "n_unique_molecules": int(pairs[SMILES].nunique()),
        "proteins": {k: int(v) for k, v in pairs[PROTEIN].value_counts().items()},
        "id_min": int(pairs["id"].min()), "id_max": int(pairs["id"].max()),
    }

    # The submission must be in sample_submission's id order, exactly. Getting
    # this wrong scores as noise and looks like a modelling failure.
    if SAMPLE_SUB.exists():
        sub = pd.read_csv(SAMPLE_SUB, usecols=["id"])
        prov["sample_submission_rows"] = int(len(sub))
        same_set = set(sub["id"]) == set(pairs["id"])
        same_order = bool(len(sub) == len(pairs)
                          and np.array_equal(sub["id"].to_numpy(), pairs["id"].to_numpy()))
        prov["id_set_matches_sample_submission"] = bool(same_set)
        prov["id_order_matches_test_parquet"] = same_order
        if not same_set:
            raise SystemExit("test.parquet ids do not match sample_submission.csv ids")
        prov["submission_order_source"] = (
            "test.parquet order (identical to sample_submission)" if same_order
            else "sample_submission.csv order (differs from test.parquet; reindexed)")
    else:
        prov["sample_submission_rows"] = None
        prov["submission_order_source"] = "test.parquet order (no sample_submission found)"

    mols = (pairs[[SMILES, *BB_COLS]]
            .drop_duplicates(subset=[SMILES])
            .reset_index(drop=True))
    prov["n_molecules_featurised"] = int(len(mols))
    return pairs, mols, prov


def featurize_kaggle(mols: pd.DataFrame, mcfg: ModelConfig, rebuild: bool = False) -> dict:
    """Tokens and packed ECFP4 for the official molecules, cached.

    ``common.get_features`` cannot be reused: it reads label columns to build
    its ``y`` array and the official set has none, which is the whole point of
    it being the held-out benchmark.
    """
    from ..featurize import build_fp_memmap, build_token_memmaps

    d = FEATURES / f"kaggle_test_{mcfg.max_len}_{mcfg.fp_bits}_{mcfg.fp_radius}"
    d.mkdir(parents=True, exist_ok=True)
    fp_p, ids_p, am_p = d / "fp_packed.npy", d / "tok_input_ids.npy", d / "tok_attention_mask.npy"
    done = d / "done.json"
    if not (done.exists() and all(p.exists() for p in (fp_p, ids_p, am_p))) or rebuild:
        smiles = mols[SMILES].tolist()
        t0 = time.time()
        print(f"[e10] ECFP for {len(smiles):,} official molecules ...", flush=True)
        build_fp_memmap(smiles, fp_p, mcfg)
        print("[e10] tokenising ...", flush=True)
        build_token_memmaps(smiles, d / "tok", mcfg)
        done.write_text(json.dumps({"n": len(smiles), "sec": round(time.time() - t0, 1)},
                                   indent=2), encoding="utf-8")
        print(f"[e10] features done in {time.time() - t0:.0f}s -> {d}", flush=True)
    else:
        print(f"[e10] cached features {d.name}")
    return {"ids": np.load(ids_p, mmap_mode="r"),
            "am": np.load(am_p, mmap_mode="r"),
            "fp": np.load(fp_p, mmap_mode="r"), "dir": d}


# ---------------------------------------------------------------- coverage ---
def coverage(mols: pd.DataFrame, vocab: dict[str, int], sid: str,
             seed: int) -> dict:
    """How S4-like the official set actually is, measured rather than assumed.

    The ladder's prediction rests on the official set withholding building
    blocks. This counts how many of its molecules carry a block with no trained
    embedding, which is the mechanism by which S3 and S4 collapse.
    """
    known = {k for k in vocab if k not in ("[PAD]", "[UNK]")}
    cols = [mols[c].to_numpy() for c in BB_COLS]
    n_unseen = np.zeros(len(mols), dtype=np.int8)
    per_pos = {}
    for k in range(3):
        unseen = np.fromiter((x not in known for x in cols[k]), bool, len(mols))
        per_pos[f"frac_unseen_bb{k + 1}"] = float(unseen.mean())
        n_unseen += unseen
    return {
        "exp_id": "E10", "analysis": "bb_coverage", "split_id_of_vocab": sid,
        "seed": seed, "n_molecules": int(len(mols)), "vocab_size": len(vocab),
        "frac_ge1_unseen_bb": float((n_unseen >= 1).mean()),
        "frac_ge2_unseen_bb": float((n_unseen >= 2).mean()),
        "frac_all3_unseen_bb": float((n_unseen == 3).mean()),
        "mean_unseen_bb_per_molecule": float(n_unseen.mean()),
        **per_pos,
        "note": "measured S4-likeness of the OFFICIAL test set. S3 holds out >=1 block "
                "(100% of its test molecules affected), S4 holds out all three (100% "
                "all-three). Whichever rung this resembles is the rung whose score "
                "should predict the leaderboard result.",
    }


# --------------------------------------------------------------- inference ---
def predict_official(mols: pd.DataFrame, kfeats: dict, df, cname: str, sid: str,
                     seed: int, variant: str = "FULL") -> tuple[np.ndarray, dict] | None:
    """Score every official molecule against all three targets.

    The BB vocabulary must be the one this checkpoint was trained with -- built
    from its own train split -- or the embedding table is indexed with ids that
    meant something else. Official blocks absent from it route to ``[UNK]``,
    exactly as S3/S4 test molecules do.
    """
    import torch

    from ..featurize import build_bb_vocab
    from ..models import build_model
    from .e7 import _dapt_path

    for exp in ("E10", "E4"):
        run_dir = REVISION2 / "runs" / exp / f"{cname}_{sid}_{variant}_seed{seed}"
        ckpt = run_dir / "best.pt"
        if not ckpt.exists():
            ckpt = run_dir / "last.pt"
        if ckpt.exists():
            break
    else:  # pragma: no cover
        ckpt = None
    if ckpt is None or not ckpt.exists():
        print(f"[e10] no {variant} checkpoint for {cname}/{sid}/seed{seed}", flush=True)
        return None

    res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
    vocab = build_bb_vocab(df, res.train_idx)
    ids_block = np.stack(
        [np.fromiter((vocab.get(x, 1) for x in mols[c].to_numpy()), np.int64, len(mols))
         for c in BB_COLS], axis=1)

    model, _mcfg, _src = build_model(variant, ModelConfig(), len(vocab), _dapt_path())
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()

    n = len(mols)
    out = np.empty((n, len(PROTEINS)), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, 512):
            e = min(s + 512, n)
            logits, _f = model(
                input_ids=torch.as_tensor(np.asarray(kfeats["ids"][s:e])).long().to(dev),
                attention_mask=torch.as_tensor(np.asarray(kfeats["am"][s:e])).long().to(dev),
                # Packed 2048-bit ECFP4 -> 256 uint8/row on disk.
                fp_bits=torch.as_tensor(np.unpackbits(
                    np.asarray(kfeats["fp"][s:e], dtype=np.uint8), axis=1
                ).astype(np.float32)).to(dev),
                bb_ids=torch.as_tensor(ids_block[s:e]).long().to(dev),
            )
            out[s:e] = torch.sigmoid(logits).float().cpu().numpy()
            if (s // 512) % 200 == 0:
                print(progress_bar(e, n, f"E10 predict seed={seed}"), flush=True)
    meta = {
        "checkpoint": str(ckpt.relative_to(REVISION2)), "vocab_size": len(vocab),
        "wall_s": round(time.time() - t0, 1),
        "throughput_mol_per_s": round(n / max(time.time() - t0, 1e-9), 1),
        "temperature_note": "no temperature applied: average precision is rank-based and "
                            "invariant to any monotone transform, so calibration cannot "
                            "change the leaderboard score.",
    }
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out, meta


def write_submission(pairs: pd.DataFrame, mols: pd.DataFrame, probs: np.ndarray,
                     tag: str) -> dict:
    """Expand per-molecule predictions to submission rows, in id order."""
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    col = {p: i for i, p in enumerate(PROTEINS)}
    mol_row = pd.Series(np.arange(len(mols)), index=mols[SMILES].to_numpy())
    ri = mol_row.reindex(pairs[SMILES].to_numpy()).to_numpy()
    if np.isnan(ri).any():
        raise SystemExit("a submission row references a molecule that was not featurised")
    ti = pairs[PROTEIN].map(col).to_numpy()
    if pd.isna(ti).any():
        bad = sorted(set(pairs[PROTEIN]) - set(col))
        raise SystemExit(f"unknown protein name(s) in test.parquet: {bad}")
    binds = probs[ri.astype(np.int64), ti.astype(np.int64)]

    out = pd.DataFrame({"id": pairs["id"].to_numpy(), "binds": binds})
    if SAMPLE_SUB.exists():
        order = pd.read_csv(SAMPLE_SUB, usecols=["id"])["id"].to_numpy()
        out = out.set_index("id").reindex(order).reset_index()
        if out["binds"].isna().any():
            raise SystemExit("submission has gaps after reindexing to sample_submission")
    path = SUBMISSIONS / f"submission_{tag}.csv"
    out.to_csv(path, index=False, float_format="%.6g")
    return {"path": str(path.relative_to(REVISION2)), "n_rows": int(len(out)),
            "mean_pred": float(out["binds"].mean()),
            "frac_above_0p5": float((out["binds"] > 0.5).mean())}


# ------------------------------------------------------- ladder prediction ---
def ladder_prediction(sid_scores: dict[str, float]) -> list[dict]:
    """State the ladder's prediction for the leaderboard, before scoring."""
    rows = []
    for sid, ap in sorted(sid_scores.items()):
        rows.append({
            "exp_id": "E10", "analysis": "ladder_prediction", "rung": sid,
            "internal_micro_AP": ap,
            "note": "the official test set withholds building blocks, so it is "
                    "structurally S3/S4 rather than S0. The ladder predicts the "
                    "leaderboard score lands near the rung whose unseen-block coverage "
                    "matches E10_coverage.csv -- NOT near the S0 number the submission "
                    "led with. This row is written BEFORE the official score is known, "
                    "so the prediction is on the record and falsifiable.",
        })
    return rows


def leaderboard_template() -> list[dict]:
    """A skeleton for the leaderboard table, with no invented numbers.

    Published leaderboard scores are facts about a third party and are not
    reconstructable from anything in this repository, so they are left blank
    rather than filled from memory. A fabricated comparison table is worse than
    an absent one: it is the same class of error as the prevalence claim that
    got the paper rejected.
    """
    return [{
        "exp_id": "E10", "analysis": "leaderboard_comparison",
        "entry": name, "public_score": "", "private_score": "", "source_url": "",
        "note": "TO FILL from the competition's own leaderboard pages. " + METRIC_NOTE,
    } for name in ("rank_1", "rank_2", "rank_3", "rank_10", "median_of_leaderboard",
                   "baseline_in_competition", "ours")]


def print_submission_instructions(tag: str) -> None:
    print()
    print("=" * 88)
    print("  Scoring the submission -- needs your Kaggle account; not done here")
    print("=" * 88)
    print("  The official labels are private, so the only way to a real score is a")
    print("  late submission. The competition accepts them after close; they are")
    print("  scored but do not appear on the ranked leaderboard.")
    print()
    print("  Web UI:")
    print("    1. open the 'Leash Bio - Predict New Medicines with BELKA' competition")
    print("    2. join/accept the rules if you have not already")
    print("    3. Submit Prediction -> upload the CSV below -> Submit")
    print("    4. read the public and private scores off the submissions tab")
    print()
    print("  CLI (needs ~/.kaggle/kaggle.json):")
    print("    pip install kaggle")
    print("    kaggle competitions submit -c leash-BELKA \\")
    print(f"      -f revision2/submissions/submission_{tag}.csv -m 'revision2 {tag}'")
    print("    kaggle competitions submissions -c leash-BELKA")
    print()
    print("  Then paste both scores back and I will fill E10_kaggle.csv and the")
    print("  leaderboard table, and check them against the S4 prediction.")
    print("=" * 88)


# -------------------------------------------------------------------- main ---
def main(argv: list[str] | None = None) -> int:
    p = base_parser("E10: the official Kaggle test split")
    p.add_argument("--split", default="S3", choices=("S0", "S1", "S2", "S3", "S4"),
                   help="which trained rung's model to predict with")
    p.add_argument("--variant", default="FULL")
    p.add_argument("--no-ensemble", action="store_true",
                   help="write per-seed submissions only, no mean-probability blend")
    args = p.parse_args(argv)

    seeds = seeds_of(args)
    sid = args.split
    dcfg, cname = corpus_of(args)
    mcfg = ModelConfig()

    pairs, mols, prov = load_kaggle_test()
    print(f"[e10] official set: {prov['n_rows']:,} rows, "
          f"{prov['n_unique_molecules']:,} molecules")
    print(f"[e10] id order: {prov['submission_order_source']}")

    df, _dp = get_corpus(dcfg, cname, rebuild=args.rebuild)
    kfeats = featurize_kaggle(mols, mcfg, rebuild=args.rebuild)

    from ..featurize import build_bb_vocab

    rows: list[dict] = []
    cov_rows: list[dict] = []
    stack: list[np.ndarray] = []
    for seed in seeds:
        res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
        vocab = build_bb_vocab(df, res.train_idx)
        cov = coverage(mols, vocab, sid, seed)
        cov_rows.append(cov)

        got = predict_official(mols, kfeats, df, cname, sid, seed, args.variant)
        if got is None:
            continue
        probs, meta = got
        sub = write_submission(pairs, mols, probs, f"{cname}_{sid}_seed{seed}")
        stack.append(probs)
        rows.append({
            "exp_id": "E10", "analysis": "official_prediction", "corpus": cname,
            "split_id": sid, "variant": args.variant, "seed": seed,
            **{f"pred_mean_{p}": float(probs[:, i].mean()) for i, p in enumerate(PROTEINS)},
            "frac_ge1_unseen_bb": cov["frac_ge1_unseen_bb"],
            "frac_all3_unseen_bb": cov["frac_all3_unseen_bb"],
            **meta, **sub,
            "official_public_AP": "", "official_private_AP": "",
            "note": "predictions only; the official labels are private. "
                    "official_*_AP are filled in by hand after a late submission. "
                    + METRIC_NOTE,
        })
        print(f"[e10] seed {seed}: wrote {sub['path']} "
              f"({sub['n_rows']:,} rows, mean pred {sub['mean_pred']:.4f})", flush=True)

    tag = f"{cname}_{sid}_ens{len(stack)}"
    if stack and not args.no_ensemble and len(stack) > 1:
        ens = np.mean(np.stack(stack), axis=0)
        sub = write_submission(pairs, mols, ens, tag)
        rows.append({
            "exp_id": "E10", "analysis": "official_prediction_ensemble",
            "corpus": cname, "split_id": sid, "variant": args.variant,
            "seeds": ",".join(str(s) for s in seeds[:len(stack)]),
            "n_models": len(stack), **sub,
            "official_public_AP": "", "official_private_AP": "",
            "note": "mean of per-seed probabilities. Submit THIS one as the headline: a "
                    "seed blend is the fairest single number and is what the per-seed "
                    "spread says a single seed cannot be trusted to give. " + METRIC_NOTE,
        })

    # The ladder's prediction, recorded before any official score exists.
    sid_scores: dict[str, float] = {}
    e2 = RESULTS / "E2_splits.csv"
    if e2.exists():
        d = pd.read_csv(e2)
        if {"split_id", "micro_AP"} <= set(d.columns):
            sid_scores = {k: float(v) for k, v in
                          d.groupby("split_id").micro_AP.mean().items()}
    rows += ladder_prediction(sid_scores)

    merge_csv_on(rows, RESULTS / "E10_kaggle.csv", E10_KAGGLE_KEYS)
    merge_csv_on(cov_rows, RESULTS / "E10_coverage.csv", E10_COV_KEYS)
    lb = RESULTS / "E10_leaderboard_comparison.csv"
    if not lb.exists():
        save_csv(leaderboard_template(), lb)
    (RESULTS / "E10_analysis.manifest.json").write_text(json.dumps({
        "exp_id": "E10", "corpus": cname, "split_id": sid, "variant": args.variant,
        "seeds": seeds, "official_set": prov, "metric_note": METRIC_NOTE,
        "git": git_provenance(), "libraries": library_versions(), "hardware": hardware(),
    }, indent=2), encoding="utf-8")

    print()
    print("=" * 88)
    print("  E10: official test set vs the split ladder")
    print("=" * 88)
    if cov_rows:
        c = cov_rows[0]
        print(f"  official molecules            : {c['n_molecules']:,}")
        print(f"  trained BB vocabulary         : {c['vocab_size']:,}")
        print(f"  with >=1 unseen building block: {c['frac_ge1_unseen_bb']:.4f}")
        print(f"  with  >=2 unseen              : {c['frac_ge2_unseen_bb']:.4f}")
        print(f"  with all 3 unseen             : {c['frac_all3_unseen_bb']:.4f}")
        print(f"  mean unseen blocks / molecule : {c['mean_unseen_bb_per_molecule']:.4f}")
    if sid_scores:
        print()
        print("  internal rungs (micro AP):")
        for k, v in sorted(sid_scores.items()):
            print(f"    {k}  {v:.4f}")
    print("=" * 88)
    print_submission_instructions(tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
