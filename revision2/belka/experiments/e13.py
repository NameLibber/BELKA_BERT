"""E13 -- the retrieval floor: how much of the ladder is nearest-neighbour lookup?

E6b shows the deep model's advantage over ECFP4 + gradient boosting decaying
16x across the split ladder, from +0.115 macro-AP on a random split to +0.007
when all three building blocks are held out. That is a measurement of a gap
closing. It does not say what the gap WAS, and "the architecture stopped
helping" is a description, not a mechanism.

This experiment supplies the null hypothesis that the whole ladder should be
read against: a model that has learned no chemistry at all, only how to look
things up. For every test molecule it finds the most similar TRAINING molecules
by Tanimoto on the same ECFP4 bits the classical baselines use, and predicts a
similarity-weighted average of their labels. No parameters, no training, no
representation -- pure retrieval.

The reading is then direct. Wherever the retrieval floor tracks the trained
models, those models are, behaviourally, doing retrieval. Wherever they pull
away from it, something was learned that retrieval cannot supply. If the floor
is high at S0 and collapses by S4 in step with everything else, the 16x decay
in E6b has a mechanism and the mechanism is that the random split left near
neighbours in the training set.

This is the cheapest possible control and the field almost never reports it,
which is why a reviewer can currently read a scaffold-split number without
knowing how much of it a lookup table would have got.

Design notes that matter for reading the output:

* Similarity is Tanimoto on the SAME ECFP4 bit vectors the LightGBM and
  logistic-regression arms were trained on, so a difference between the floor
  and those arms is attributable to the learning, not to the features.
* k-NN rather than 1-NN. A single neighbour's label is 0 or 1, which makes
  average precision a function of tie-breaking rather than of ranking; a
  similarity-weighted vote over k neighbours produces a genuine score. k is
  recorded in the row and the manifest.
* Similarity is computed against each run's OWN training split, so the floor
  is seed-specific at every rung, exactly like the models it is compared to.
* Predictions are written to ``runs/E13/`` in test_idx order -- the classical
  convention, not the deep length-bucketed one -- so that E12 can pick the
  floor up as an ordinary arm and ask whether the trained models agree with a
  lookup table at the level of individual molecules.
* GPU is used for the similarity GEMM when available, but this is seconds of
  compute, not a training run; it does not approach the campaign's 8 GPU-hour
  gate. A CPU path exists and is exercised by ``--device cpu``.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .. import PROTEINS
from ..config import REVISION2, ModelConfig, SplitConfig
from ..manifest import git_provenance, hardware, library_versions
from ..metrics import evaluate
from ..progress import progress_bar
from ..splits import split
from .common import (RESULTS, base_parser, corpus_of, get_corpus,
                     get_features, merge_csv_on, seeds_of)

RUNS = REVISION2 / "runs"

E13_KEYS = ("analysis", "corpus", "split_id", "seed", "k")

TEST_CHUNK = 4096
TRAIN_CHUNK = 65536


def _unpack(fp_packed: np.ndarray, idx: np.ndarray, n_bits: int) -> np.ndarray:
    """Packed uint8 rows -> float32 bit vectors.

    The campaign stores ECFP4 as 2048 bits in 256 uint8 per row. Forgetting to
    unpack does not raise: it silently computes Tanimoto over byte values,
    which produces a plausible similarity matrix that means nothing.
    """
    sub = np.asarray(fp_packed[idx])
    bits = np.unpackbits(sub, axis=1)[:, :n_bits]
    return bits.astype(np.float32)


def topk_neighbours(fp_packed, test_idx, train_idx, n_bits, k, device):
    """Top-k training neighbours of every test molecule, by Tanimoto.

    Returns (sims, cols) each (n_test, k), where ``cols`` indexes into
    ``train_idx``. The train side is streamed in chunks and a running top-k is
    maintained, so peak memory is set by TRAIN_CHUNK rather than by the size of
    the training split.
    """
    import torch

    n_test, n_train = len(test_idx), len(train_idx)
    kk = min(k, n_train)
    best_s = torch.full((n_test, kk), -1.0, device=device)
    best_c = torch.zeros((n_test, kk), dtype=torch.long, device=device)

    for t0 in range(0, n_test, TEST_CHUNK):
        t1 = min(t0 + TEST_CHUNK, n_test)
        A = torch.from_numpy(_unpack(fp_packed, test_idx[t0:t1], n_bits)).to(device)
        a = A.sum(1, keepdim=True)
        cs = best_s[t0:t1]
        cc = best_c[t0:t1]
        for r0 in range(0, n_train, TRAIN_CHUNK):
            r1 = min(r0 + TRAIN_CHUNK, n_train)
            B = torch.from_numpy(_unpack(fp_packed, train_idx[r0:r1], n_bits)).to(device)
            inter = A @ B.T
            union = a + B.sum(1)[None, :] - inter
            sim = torch.where(union > 0, inter / union, torch.zeros_like(inter))
            del B, inter, union
            m = min(kk, r1 - r0)
            s, c = sim.topk(m, dim=1)
            del sim
            s = torch.cat([cs, s], 1)
            c = torch.cat([cc, c + r0], 1)
            cs, sel = s.topk(kk, dim=1)
            cc = c.gather(1, sel)
        best_s[t0:t1] = cs
        best_c[t0:t1] = cc
        del A
    return best_s.cpu().numpy(), best_c.cpu().numpy()


def main(argv: list[str] | None = None) -> int:
    p = base_parser("E13 -- nearest-neighbour retrieval floor across the ladder")
    p.add_argument("--splits", default="S0,S1,S2,S3,S4")
    p.add_argument("--k", type=int, default=25)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = p.parse_args(argv)

    import torch
    device = (("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else args.device)

    dcfg, cname = corpus_of(args)
    seeds = seeds_of(args)
    sids = [s.strip() for s in args.splits.split(",") if s.strip()]

    df, prov = get_corpus(dcfg, cname, rebuild=args.rebuild)
    mcfg = ModelConfig()
    feats = get_features(df, cname, mcfg, rebuild=args.rebuild)
    y_all, fp = feats["y"], feats["fp"]
    print(f"[e13] device={device} k={args.k} bits={mcfg.fp_bits}", flush=True)

    rows_out: list[dict] = []
    todo = [(sid, seed) for sid in sids for seed in seeds]
    t_all = time.time()

    for i, (sid, seed) in enumerate(todo, 1):
        print("\n" + progress_bar(i - 1, len(todo), f"E13 {sid} seed={seed}"),
              flush=True)
        res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
        tr, te = np.asarray(res.train_idx), np.asarray(res.test_idx)
        t0 = time.time()
        sims, cols = topk_neighbours(fp, te, tr, mcfg.fp_bits, args.k, device)
        wall = time.time() - t0

        # Similarity-weighted vote. Negative slots only appear when the
        # training split is smaller than k, which no rung here reaches, but the
        # clamp keeps a short split from inverting the weights silently.
        w = np.clip(sims, 0.0, None)               # (n_test, k)
        lab = y_all[tr[cols]]                      # (n_test, k, 3)
        # Shapes matter here and the failure is not graceful: the numerator is
        # (n_test, 3) and the denominator must stay (n_test, 1). Adding a third
        # axis to the denominator broadcasts to (n_test, n_test, 3) instead,
        # which on this split asked numpy for 258 GiB.
        num = (w[:, :, None] * lab).sum(axis=1)    # (n_test, 3)
        denom = w.sum(axis=1, keepdims=True)       # (n_test, 1)
        probs = np.where(denom > 0, num / np.maximum(denom, 1e-12),
                         0.0).astype(np.float32)
        assert probs.shape == (len(te), len(PROTEINS)), probs.shape

        y = y_all[te]
        # `evaluate` returns micro_* and per-target keys but no macro. E6b's
        # macro-AP -- the column this floor has to be read against -- is the
        # unweighted mean of the per-target APs, so it is computed the same way
        # here rather than left blank or silently given a different definition.
        # strict=False: the floor scoring at or below prevalence is the result
        # at the hard rungs, not a broken run.
        met = evaluate(y, probs, targets=PROTEINS, with_ci=False, strict=False)
        prev = float(y.mean())
        ap = float(met["micro_AP"])
        maxsim = sims[:, 0]

        run_id = f"{cname}_{sid}_seed{seed}_knn{args.k}"
        d = RUNS / "E13" / run_id
        d.mkdir(parents=True, exist_ok=True)
        # test_idx order, the classical convention, so E12 reads it with
        # permuted=False and no reconstruction is involved.
        np.save(d / "test_probs.npy", probs)
        np.save(d / "test_labels.npy", y.astype(np.float32))
        (d / "manifest.json").write_text(json.dumps({
            "exp_id": "E13", "run_id": run_id, "corpus": cname, "split_id": sid,
            "seed": seed, "k": args.k, "device": device,
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "row_order": "test_idx order (NOT length-bucketed)",
            "wall_s": round(wall, 1), "git": git_provenance(),
            "libraries": library_versions(), "hardware": hardware(),
        }, indent=2), encoding="utf-8")

        rows_out.append({
            "exp_id": "E13", "analysis": "retrieval_floor", "corpus": cname,
            "split_id": sid, "seed": seed, "k": args.k, "run_id": run_id,
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "micro_prevalence": prev, "micro_AP": ap,
            "micro_AP_lift": ap / prev if prev else float("nan"),
            "micro_ROC_AUC": float(met.get("micro_ROC_AUC", float("nan"))),
            "macro_AP": float(np.mean([met[f"{t}_AP"] for t in PROTEINS])),
            "macro_prevalence": float(np.mean(
                [met[f"{t}_prevalence"] for t in PROTEINS])),
            **{f"{t}_AP": float(met.get(f"{t}_AP", float("nan"))) for t in PROTEINS},
            "max_tanimoto_mean": float(maxsim.mean()),
            "max_tanimoto_median": float(np.median(maxsim)),
            "max_tanimoto_p10": float(np.quantile(maxsim, 0.10)),
            "max_tanimoto_p90": float(np.quantile(maxsim, 0.90)),
            "frac_test_with_identical_train_neighbour": float((maxsim >= 0.999).mean()),
            "wall_s": round(wall, 1), "device": device,
            "note": "Similarity-weighted k-NN over ECFP4 Tanimoto against THIS "
                    "run's training split. No parameters are fitted. Read every "
                    "trained arm at this rung against this row: where a model "
                    "does not beat the floor, it is doing retrieval. AP is "
                    "bounded below by micro_prevalence, which is in this row, "
                    "so compare rungs on micro_AP_lift.",
        })
        print(f"      AP {ap:.4f} / prev {prev:.4f} = lift {ap / prev:.2f} | "
              f"max-Tanimoto median {np.median(maxsim):.3f} | "
              f"identical neighbour {100 * (maxsim >= 0.999).mean():.2f}% | "
              f"{wall:.0f}s", flush=True)

    if not rows_out:
        print("[e13] nothing computed")
        return 1

    merge_csv_on(rows_out, RESULTS / "E13_retrieval_floor.csv", E13_KEYS)
    (RESULTS / "E13_retrieval_floor.manifest.json").write_text(json.dumps({
        "exp_id": "E13", "corpus": cname, "splits": sids, "seeds": seeds,
        "k": args.k, "device": device, "n_rows": len(rows_out),
        "wall_s": round(time.time() - t_all, 1),
        "predictor": "similarity-weighted k-NN vote over ECFP4 Tanimoto to the "
                     "run's own training split; no fitted parameters",
        "fp": {"radius": mcfg.fp_radius, "bits": mcfg.fp_bits},
        "git": git_provenance(), "libraries": library_versions(),
        "hardware": hardware(), "corpus_provenance": prov.get("achieved", {}),
    }, indent=2), encoding="utf-8")

    d = pd.DataFrame(rows_out)
    print("\n" + "=" * 92)
    print("  E13: the retrieval floor (mean over seeds)")
    print("=" * 92)
    print(d.groupby("split_id").agg(
        seeds=("seed", "nunique"), prev=("micro_prevalence", "mean"),
        AP=("micro_AP", "mean"), lift=("micro_AP_lift", "mean"),
        macroAP=("macro_AP", "mean"),
        maxTan=("max_tanimoto_median", "mean"),
        identical=("frac_test_with_identical_train_neighbour", "mean"),
    ).round(4).to_string())
    print("=" * 92)
    print("  Compare each rung against E6b's trained arms. Where a trained model")
    print("  does not clear this floor, its number is a lookup, not a model.")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
