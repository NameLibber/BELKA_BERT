"""E11 -- the transfer curve: performance as a function of building-block novelty.

Every published evaluation of compositional generalisation in a DNA-encoded
library bins test molecules DISCRETELY: two blocks seen / one seen / none seen,
cycle splits, disynthon splits, or this campaign's own S3 and S4 rungs. A
discrete rung answers "does the model work when blocks are held out" with one
number whose error bar, at S4, is larger than most of the effects anyone wants
to measure (baseline macro-AP sd 0.118 across eight seeds).

This replaces the rungs with a CONTINUOUS axis. For each test molecule, each of
its three building blocks is scored by its maximum Tanimoto similarity to any
block the model actually trained on; the molecule's novelty is the MINIMUM of
those three, i.e. the least familiar block it contains, because a single
unknown block is enough to break an identifier lookup (E7). Molecules are then
binned along that axis and average precision is reported per bin, beside the
bin's own prevalence.

Two things this buys that a rung cannot.

First, it LOCATES the collapse instead of asserting it: the quantity of interest
becomes the novelty at which a model's lift reaches 1.0, which is a measurement
rather than a contested comparison between two noisy points.

Second, it can reconcile this campaign's result with the literature. Guo &
Ballester (arXiv:2406.00873) and Leash Biosciences both report the DEEP model
surviving structural shift while fingerprint baselines collapse, which is the
opposite of what our S4 rung shows. If fingerprints fail abruptly while a deep
model decays gently, both findings are true at different places on one axis and
the curves CROSS. Where they cross is then the result, and neither side has to
be wrong.

Design notes that matter for reading the output:

* Novelty is computed against the TRAIN-SPLIT vocabulary of each individual
  run, not against the corpus, because that is what the model saw. The same
  molecule therefore has different novelty under different seeds of S3/S4.
* A block present in the training split scores 1.0 by definition. A molecule
  scores 1.0 only when all three of its blocks were trained, so the 1.0 bin is
  reported separately rather than folded into a quantile.
* Bins are quantiles of the sub-1.0 population, so every bin has comparable
  support. Absolute bin edges differ between splits and are recorded per row.
* AP is bounded below by the bin's positive rate, so ``lift`` (AP / prevalence)
  is the comparable quantity across bins and is what the curve should be read
  on. Rule 4 of this campaign: the prevalence is in the row.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import BB_COLS, PROTEINS
from ..config import REVISION2, ModelConfig, SplitConfig, TrainConfig
from ..featurize import build_bb_vocab
from ..manifest import git_provenance, hardware, library_versions
from ..metrics import evaluate
from ..order import eval_row_order
from ..progress import progress_bar
from ..splits import split
from .common import (RESULTS, base_parser, corpus_of, get_corpus,
                     get_features, merge_csv_on, seeds_of)

RUNS = REVISION2 / "runs"

E11_KEYS = ("analysis", "corpus", "split_id", "seed", "arm", "bin_label")

# Quantile bins over the sub-1.0 novelty population. Ten is as fine as the
# smallest S4 test set supports while keeping a few hundred positives per bin.
N_QUANTILES = 10


# ------------------------------------------------------------- block novelty --
def block_fingerprints(blocks: list[str], mcfg: ModelConfig) -> np.ndarray:
    """ECFP4 bit vectors for the library's building blocks, as float32.

    The blocks are themselves molecules -- fragments carrying salts and a
    ``[Dy]`` attachment marker -- so they go through exactly the generator the
    molecule features use, and anything RDKit rejects is dropped with a warning
    rather than silently becoming a zero vector that would look maximally
    dissimilar to everything.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=mcfg.fp_radius, fpSize=mcfg.fp_bits)
    out = np.zeros((len(blocks), mcfg.fp_bits), dtype=np.float32)
    bad = []
    for i, smi in enumerate(blocks):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            bad.append(i)
            continue
        out[i] = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
    if bad:
        print(f"[e11] WARNING: {len(bad)} building block(s) failed to parse; "
              f"their novelty is left undefined rather than set to zero")
    return out, set(bad)


def nearest_trained_similarity(fps: np.ndarray, trained: np.ndarray) -> np.ndarray:
    """Max Tanimoto from every block to any TRAINED block.

    Tanimoto on bit vectors is |A&B| / (|A|+|B|-|A&B|), and the intersection
    for 0/1 vectors is a plain matrix product, so the whole 1,145 x 1,145
    problem is one GEMM. A trained block's nearest trained block is itself, so
    it scores 1.0 -- which is the definition we want: the model has seen it.
    """
    inter = fps @ trained.T                      # |A & B|
    a = fps.sum(1, keepdims=True)                # |A|
    b = trained.sum(1, keepdims=True).T          # |B|
    union = a + b - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        tan = np.where(union > 0, inter / union, 0.0)
    return tan.max(axis=1)


def molecule_novelty(df: pd.DataFrame, block_index: dict[str, int],
                     block_novelty: np.ndarray, undefined: set[int]) -> np.ndarray:
    """Novelty of each molecule = the LEAST familiar of its three blocks.

    The minimum, not the mean: E7 showed that a single untrained block is
    enough to route an identifier lookup to ``[UNK]``, so the binding
    constraint is the worst block, not the average one.
    """
    cols = [df[c].to_numpy() for c in BB_COLS]
    n = len(df)
    per_pos = np.empty((n, 3), dtype=np.float32)
    for k in range(3):
        idx = np.fromiter((block_index[s] for s in cols[k]), np.int64, n)
        v = block_novelty[idx]
        if undefined:
            bad = np.isin(idx, list(undefined))
            v = np.where(bad, np.nan, v)
        per_pos[:, k] = v
    return np.nanmin(per_pos, axis=1)


# -------------------------------------------------------------- predictions --
def load_arm(exp: str, run_id: str, test_idx: np.ndarray, y_all: np.ndarray,
             recon: np.ndarray | None = None,
             permuted: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return (df_row_index, probs, labels) for one saved run, or None.

    Two storage conventions exist in this campaign and conflating them silently
    scrambles the join, so each is handled explicitly:

    * the deep runs emit predictions in length-bucketed order and record the
      emission order in ``test_row_order.npy``; that file IS the row index.
    * E6's classical runs score a CSR matrix built directly from ``test_idx``,
      so their rows are in ``test_idx`` order and no permutation exists.
    """
    d = RUNS / exp / run_id
    pp = d / "test_probs.npy"
    if not pp.exists():
        return None
    probs = np.load(pp)
    test_idx = np.asarray(test_idx)
    order_p = d / "test_row_order.npy"
    if order_p.exists():
        order = np.load(order_p)
        # test_row_order records a permutation of TEST POSITIONS (0..n_test-1),
        # not of dataframe row indices, so it has to be composed with test_idx.
        # Indexing a per-molecule array by the raw order instead scrambles the
        # molecule-to-value association, and the symptom is subtle: every bin
        # returns the global mean, which reads as a flat curve rather than as
        # an error. That is what this cost before the guard below existed.
        order_src = "recorded"
        if len(order) == len(test_idx) and order.max() < len(test_idx):
            rows = test_idx[order]
        else:
            rows = order                      # already absolute row indices
        if not np.array_equal(np.sort(rows), np.sort(test_idx)):
            print(f"[e11] SKIP {run_id}: recovered rows are not a permutation of "
                  f"this split's test set -- refusing to join on a bad order")
            return None
    elif permuted:
        # A deep run with no recorded order: its predictions ARE length-bucketed,
        # so test_idx order would be wrong. Reconstruct the emission order --
        # validated against all nine E2 runs that carry both, where it matched
        # exactly -- and refuse the run if no reconstruction is available.
        if recon is None or len(recon) != len(test_idx):
            print(f"[e11] SKIP {run_id}: length-bucketed predictions with no "
                  f"recorded or reconstructable emission order")
            return None
        rows = test_idx[recon]
        order_src = "reconstructed"
    else:
        rows = test_idx                        # classical arms are not permuted
    if len(rows) != len(probs):
        print(f"[e11] SKIP {run_id}: {len(probs)} prediction rows against "
              f"{len(rows)} index entries")
        return None
    lp = d / "test_labels.npy"
    labels = np.load(lp) if lp.exists() else y_all[rows]
    return rows, probs, labels, locals().get("order_src", "test_idx_order")


# ------------------------------------------------------------------ the curve --
def curve_rows(novelty: np.ndarray, rows: np.ndarray, probs: np.ndarray,
               labels: np.ndarray, edges: np.ndarray, meta: dict) -> list[dict]:
    """One row per novelty bin: AP, prevalence and lift with their support."""
    nov = novelty[rows]
    out: list[dict] = []
    # The all-blocks-trained population is a bin of its own; a quantile would
    # mix it with partially-novel molecules and hide the step at the boundary.
    groups: list[tuple[str, np.ndarray, float, float]] = [
        ("all_blocks_seen", nov >= 1.0, 1.0, 1.0)]
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        last = i == len(edges) - 2
        m = (nov >= lo) & ((nov <= hi) if last else (nov < hi))
        m &= nov < 1.0
        groups.append((f"q{i + 1}_[{lo:.3f},{hi:.3f}]", m, float(lo), float(hi)))

    for label, mask, lo, hi in groups:
        n = int(mask.sum())
        if n < 50:
            continue
        y, p = labels[mask], probs[mask]
        prev = float(y.mean())
        if y.sum() == 0:
            continue
        # strict=False: a bin whose AP sits below its own prevalence is the
        # FINDING here, not a broken run, and the default guard would abort
        # precisely at the novel end of the axis. with_ci=False because the
        # per-bin bootstrap costs minutes and nothing reads it.
        met = evaluate(y, p, targets=PROTEINS, with_ci=False, strict=False)
        ap = float(met["micro_AP"])
        out.append({
            **meta, "bin_label": label, "bin_lo": lo, "bin_hi": hi,
            "bin_index": 0 if label == "all_blocks_seen" else int(label.split("_")[0][1:]),
            "n_molecules": n, "n_positive_pairs": int(y.sum()),
            "mean_novelty": float(np.nanmean(nov[mask])),
            "micro_prevalence": prev, "micro_AP": ap,
            "micro_AP_lift": ap / prev if prev else float("nan"),
            "micro_ROC_AUC": float(met.get("micro_ROC_AUC", float("nan"))),
            "micro_ECE": float(met.get("micro_ECE", float("nan"))),
            **{f"{t}_AP": float(met.get(f"{t}_AP", float("nan"))) for t in PROTEINS},
            "note": "AP is bounded below by this bin's own prevalence, so compare "
                    "bins on micro_AP_lift, not micro_AP. Novelty = max Tanimoto "
                    "from each building block to the nearest block in THIS run's "
                    "training split, minimised over the molecule's three blocks; "
                    "1.0 means every block was trained. Bins are quantiles of the "
                    "sub-1.0 population, so edges differ between splits and are "
                    "recorded per row.",
        })
    return out


# arm -> candidate (experiment, run-id pattern) pairs, tried in order. The deep
# model's S3 runs are E4's ablation reference; its S2/S4 runs are E2's ladder.
ARMS = {"deep": [("E4", "{corpus}_{sid}_FULL_seed{seed}"),
                 ("E2", "{corpus}_{sid}_seed{seed}")],
        "lightgbm": [("E6", "{corpus}_{sid}_seed{seed}_lightgbm")],
        "logreg": [("E6", "{corpus}_{sid}_seed{seed}_logreg")]}


def main(argv: list[str] | None = None) -> int:
    p = base_parser("E11 -- transfer curve against building-block novelty")
    p.add_argument("--splits", default="S3,S4")
    p.add_argument("--arms", default="deep,lightgbm,logreg")
    args = p.parse_args(argv)

    dcfg, cname = corpus_of(args)
    seeds = seeds_of(args)
    sids = [s.strip() for s in args.splits.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    df, prov = get_corpus(dcfg, cname, rebuild=args.rebuild)
    mcfg = ModelConfig()
    feats = get_features(df, cname, mcfg, rebuild=args.rebuild)
    y_all = feats["y"]

    blocks = sorted({s for c in BB_COLS for s in df[c].unique()})
    block_index = {s: i for i, s in enumerate(blocks)}
    print(f"[e11] {len(blocks):,} distinct building blocks; featurising", flush=True)
    t0 = time.time()
    fps, undefined = block_fingerprints(blocks, mcfg)
    print(f"[e11] block fingerprints in {time.time() - t0:.0f}s "
          f"({fps.sum(1).mean():.1f} bits set per block)", flush=True)

    rows_out: list[dict] = []
    todo = [(sid, seed) for sid in sids for seed in seeds]
    for i, (sid, seed) in enumerate(todo, 1):
        print("\n" + progress_bar(i - 1, len(todo),
                                  f"E11 {sid} seed={seed}"), flush=True)
        res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
        vocab = build_bb_vocab(df, res.train_idx)
        trained = [block_index[s] for s in vocab
                   if s in block_index and s not in ("[PAD]", "[UNK]")]
        bnov = nearest_trained_similarity(fps, fps[np.asarray(trained)])
        nov = molecule_novelty(df, block_index, bnov, undefined)

        tcfg = TrainConfig()
        lengths = np.asarray(feats["am"][res.test_idx]).sum(1)
        recon = eval_row_order(lengths, tcfg.batch_size, tcfg.bucket_pool_batches)

        sub = nov[res.test_idx]
        sub = sub[sub < 1.0]
        if len(sub) > N_QUANTILES * 50:
            edges = np.unique(np.quantile(sub, np.linspace(0, 1, N_QUANTILES + 1)))
        else:
            edges = np.array([np.nanmin(sub), np.nanmax(sub)]) if len(sub) else np.array([0.0, 1.0])
        frac_seen = float((nov[res.test_idx] >= 1.0).mean())
        print(f"      vocab {len(trained)} trained blocks | test molecules with all "
              f"three blocks seen: {frac_seen:.4f} | novelty range "
              f"[{np.nanmin(sub):.3f}, {np.nanmax(sub):.3f}]" if len(sub) else
              f"      vocab {len(trained)} trained blocks | all test blocks seen",
              flush=True)

        for arm in arms:
            got, run_id = None, None
            for exp, pat in ARMS[arm]:
                run_id = pat.format(corpus=cname, sid=sid, seed=seed)
                got = load_arm(exp, run_id, res.test_idx, y_all,
                               recon=recon, permuted=(arm == "deep"))
                if got is not None:
                    break
            if got is None:
                continue
            r, probs, labels, order_src = got
            meta = {"exp_id": "E11", "analysis": "transfer_curve", "corpus": cname,
                    "split_id": sid, "seed": seed, "arm": arm, "run_id": run_id,
                    "n_trained_blocks": len(trained), "order_provenance": order_src,
                    "frac_test_all_blocks_seen": frac_seen}
            new = curve_rows(nov, r, probs, labels, edges, meta)
            rows_out += new
            print(f"      {arm:9s} {len(new)} bin(s)", flush=True)

    if not rows_out:
        print("[e11] no saved predictions matched; nothing written")
        return 1

    merge_csv_on(rows_out, RESULTS / "E11_transfer_curve.csv", E11_KEYS)
    (RESULTS / "E11_transfer_curve.manifest.json").write_text(json.dumps({
        "exp_id": "E11", "corpus": cname, "splits": sids, "seeds": seeds,
        "arms": arms, "n_blocks": len(blocks), "n_quantiles": N_QUANTILES,
        "novelty": "min over a molecule's three blocks of (max Tanimoto to the "
                   "nearest block in that run's training split)",
        "fp": {"radius": mcfg.fp_radius, "bits": mcfg.fp_bits},
        "git": git_provenance(), "libraries": library_versions(),
        "hardware": hardware(), "corpus_provenance": prov.get("achieved", {}),
    }, indent=2), encoding="utf-8")

    d = pd.DataFrame(rows_out)
    print("\n" + "=" * 92)
    print("  E11: lift against building-block novelty (mean over seeds)")
    print("=" * 92)
    for sid in sorted(d.split_id.unique()):
        g = d[d.split_id == sid]
        piv = g.pivot_table(index="bin_index", columns="arm",
                            values="micro_AP_lift", aggfunc="mean")
        sup = g.groupby("bin_index").agg(nov=("mean_novelty", "mean"),
                                         n=("n_molecules", "mean"),
                                         prev=("micro_prevalence", "mean"),
                                         seeds=("seed", "nunique"))
        print()
        print(f"  {sid} -- bin 0 is 'all three blocks trained'")
        print(pd.concat([sup, piv], axis=1).round(3).to_string())
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
