"""E12 -- prediction-level agreement between the deep model and the classics.

E6b measures the GAP between architectures: deep minus LightGBM, +0.115 macro-AP
on a random split falling to +0.007 when all three building blocks are held out.
A gap is a difference of two aggregates, and two models can post the same AP
while ranking entirely different molecules. That is the question a reviewer
actually asks of a multimodal claim, and an aggregate cannot answer it.

This experiment asks it directly. For every rung of the ladder it takes the
SAVED per-molecule predictions of each arm, aligns them on the dataframe row
index, and measures whether the arms rank the same molecules and fail on the
same molecules. No GPU: every array this reads was written during the original
campaign and survived the cleanup.

Why it matters for the paper's argument. Section 6 shows the branches are
geometrically orthogonal (linear CKA 0.023) yet informationally redundant
(cross-prediction R^2 0.33). That is a statement about representation space,
and a sceptical reader can reasonably reply that representation geometry need
not determine behaviour. Agreement at the OUTPUT is not open to that reply. If
a 46M-parameter multimodal transformer and ECFP4 + gradient boosting put the
same molecules at the top and get the same ones wrong, "orthogonal modalities"
has failed at the only level that reaches a user.

The reference, and why a bare correlation is uninterpretable without it.
"rho = 0.85 between architectures" means nothing on its own, because no two
models agree perfectly -- not even two training runs of the same model. So every
cross-architecture pair is reported beside a WITHIN-architecture reference: the
FULL model against its own ``wo_BB`` ablation at the same split and seed, which
E4 measured at -0.0002 AP, i.e. the same model wearing a different hat. The
quantity to read is the ratio.

That reference is a yardstick, NOT an upper bound, and the first run proved
why the distinction has to be stated. At S3 seed 42 the reference pair agrees
at rho 0.818, while ``deep_ECFP_only`` and ``deep_woBB`` -- two models that
differ in an entire branch -- agree at 0.894. Two models whose aggregate AP
differs by -0.0002 are therefore measurably LESS alike in behaviour than two
models with different inputs. Aggregate equality does not imply behavioural
equality, in either direction, which is the whole reason this experiment is
not redundant with E4's ablation table.

Design notes that matter for reading the output:

* Arms are aligned by INTERSECTING their recovered row indices, never by
  assuming two files of equal length describe the same molecules. Deep runs
  emit predictions in length-bucketed order; E1's thirteen runs record no
  order at all and are reconstructed. That path is e11's and is reused rather
  than reimplemented, because a scrambled join here does not raise -- it
  returns a plausible, meaningless correlation.
* Top-k sets use k = the number of positives on that axis, so k is the number
  of picks a user would make if they knew the hit rate. Prevalence is in the
  row (campaign rule 4) and k is too.
* False-positive overlap is reported as a Jaccard index over each arm's own
  top-k mistakes. It is the headline: shared successes can come from easy
  molecules, but shared mistakes are shared inductive bias.
* S2 has no classical arm (E6 never ran it) and S0/S1 have no deep ablation,
  so the reference is measured where it exists -- S3 -- and reported as such
  rather than imputed across rungs.
"""
from __future__ import annotations

import json
import time
from itertools import combinations

import numpy as np
import pandas as pd

from .. import PROTEINS
from ..config import REVISION2, ModelConfig, SplitConfig, TrainConfig
from ..manifest import git_provenance, hardware, library_versions
from ..order import eval_row_order
from ..progress import progress_bar
from ..splits import split
from .common import (RESULTS, base_parser, corpus_of, get_corpus,
                     get_features, merge_csv_on, seeds_of)
from .e11 import load_arm

RUNS = REVISION2 / "runs"

E12_KEYS = ("analysis", "corpus", "split_id", "seed", "pair", "axis")

# Arm -> candidate (experiment, run-id pattern) pairs, tried in order.
# The deep model lives in three places across the ladder: E1 built S0 and S1
# for the equivalence test, E2 built the S2/S3/S4 ladder, and E4 rebuilt S3 as
# the ablation reference. They are the same architecture and the same recipe.
ARMS: dict[str, list[tuple[str, str]]] = {
    # E4 is tried FIRST because its runs record the prediction emission order,
    # while E1's thirteen record none and E2 records it for nine of
    # twenty-four. `belka.audit` warns against resting a headline number on a
    # reconstructed order, so where a rung exists in more than one experiment
    # the one with a recorded order should win. After the S0/S4 retrain this
    # moves S0 and S4 off reconstruction entirely; S1 has no E4 run and still
    # falls through to E1.
    "deep": [("E4", "{corpus}_{sid}_FULL_seed{seed}"),
             ("E1", "{corpus}_{sid}_seed{seed}"),
             ("E2", "{corpus}_{sid}_seed{seed}")],
    # The within-architecture reference: FULL minus the building-block branch,
    # an ablation E4 measured at -0.0002 micro-AP. S3 only.
    "deep_woBB": [("E4", "{corpus}_{sid}_wo_BB_seed{seed}")],
    # Single-modality deep runs: the SMILES encoder and the fingerprint branch
    # trained alone, same architecture, same split. Their agreement with each
    # other is the sharpest form of the paper's question -- does the transformer
    # branch see anything the fingerprint branch does not? S3 only.
    "deep_SMILES_only": [("E4", "{corpus}_{sid}_SMILES_only_seed{seed}")],
    "deep_ECFP_only": [("E4", "{corpus}_{sid}_ECFP_only_seed{seed}")],
    "lightgbm": [("E6", "{corpus}_{sid}_seed{seed}_lightgbm")],
    "logreg": [("E6", "{corpus}_{sid}_seed{seed}_logreg")],
}

# Which arms are the same architecture as which. Used only to label a pair, so
# the summary can divide cross-architecture agreement by the reference.
DEEP_ARMS = {"deep", "deep_woBB", "deep_SMILES_only", "deep_ECFP_only"}
CLASSICAL_ARMS = {"lightgbm", "logreg"}


def pair_kind(a: str, b: str) -> str:
    """Label a pair so the ratio in the summary is computed over like with like."""
    if a in DEEP_ARMS and b in DEEP_ARMS:
        # FULL vs its own near-null ablation is the reference; FULL vs a
        # single-modality run is a genuine architectural contrast that merely
        # happens to share a codebase, so it is not the reference.
        if {a, b} == {"deep", "deep_woBB"}:
            return "within_architecture_reference"
        return "within_codebase"
    if a in CLASSICAL_ARMS and b in CLASSICAL_ARMS:
        return "within_classical"
    return "cross_architecture"


# ------------------------------------------------------------------ alignment --
def align(got_a, got_b) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Put two arms' predictions on the same molecules, in the same order.

    Returns (probs_a, probs_b, labels) restricted to the shared rows, or None
    if the overlap is too small to mean anything. Both arms are sorted by the
    dataframe row index, which is the only identifier the two storage
    conventions share -- lengths matching is NOT evidence that the rows do.
    """
    rows_a, probs_a, labels_a, _ = got_a
    rows_b, probs_b, labels_b, _ = got_b

    shared = np.intersect1d(rows_a, rows_b)
    if len(shared) < 0.5 * min(len(rows_a), len(rows_b)):
        return None

    # argsort-based lookup rather than a dict: these are up to 71k rows and
    # this runs for every pair at every rung.
    sa = np.argsort(rows_a)
    sb = np.argsort(rows_b)
    ia = sa[np.searchsorted(rows_a, shared, sorter=sa)]
    ib = sb[np.searchsorted(rows_b, shared, sorter=sb)]

    # The labels are a property of the molecule, so the two arms must agree on
    # them. If they do not, the join is wrong however plausible it looks, and a
    # silent wrong join is exactly the failure mode e11 was bitten by.
    la, lb = labels_a[ia], labels_b[ib]
    if not np.array_equal(la, lb):
        return None
    return probs_a[ia], probs_b[ib], la


# ----------------------------------------------------------------- agreement --
def agreement(pa: np.ndarray, pb: np.ndarray, y: np.ndarray) -> dict:
    """Rank agreement and shared-error overlap on one axis.

    ``k`` is the number of positives, i.e. the number of molecules a user who
    knew the hit rate would pick. Jaccard over each arm's top-k false positives
    is the headline: two models can agree on easy actives by luck, but agreeing
    on which inactives look active is shared inductive bias.
    """
    from scipy.stats import spearmanr

    n = len(y)
    k = int(y.sum())
    out: dict[str, float] = {"n": n, "n_positive": k,
                             "prevalence": float(y.mean()) if n else float("nan")}
    if k < 10 or n < 100:
        return out

    rho = spearmanr(pa, pb).statistic
    out["spearman_rho"] = float(rho)

    top_a = np.argpartition(-pa, k - 1)[:k]
    top_b = np.argpartition(-pb, k - 1)[:k]
    sa, sb = set(top_a.tolist()), set(top_b.tolist())
    inter = len(sa & sb)
    out["k"] = k
    out["topk_overlap"] = inter / k
    out["topk_jaccard"] = inter / len(sa | sb)

    # Each arm's mistakes among its own picks, and its hits among its own picks.
    fp_a = {int(i) for i in top_a if y[i] == 0}
    fp_b = {int(i) for i in top_b if y[i] == 0}
    tp_a = sa - fp_a
    tp_b = sb - fp_b
    out["n_fp_a"], out["n_fp_b"] = len(fp_a), len(fp_b)
    if fp_a or fp_b:
        out["topk_fp_jaccard"] = len(fp_a & fp_b) / len(fp_a | fp_b)
    if tp_a or tp_b:
        out["topk_tp_jaccard"] = len(tp_a & tp_b) / len(tp_a | tp_b)
    return out


NOTE = ("Agreement is measured on SAVED per-molecule predictions, aligned by "
        "dataframe row index and verified by requiring the two arms to carry "
        "identical labels on the shared rows. Read cross_architecture rows "
        "against the within_architecture_reference row at the same split and "
        "seed: a bare rho is uninterpretable because no two models agree "
        "perfectly. That reference is a yardstick, not an upper bound -- "
        "pairs in within_codebase can and do exceed it. k = the number of positives on this axis, so topk_* is the "
        "overlap of the picks a user who knew the hit rate would make. "
        "topk_fp_jaccard is the shared-mistake rate and is the one to read: "
        "shared successes can be easy molecules, shared mistakes are shared "
        "inductive bias.")


def main(argv: list[str] | None = None) -> int:
    p = base_parser("E12 -- prediction-level agreement between arms")
    p.add_argument("--splits", default="S0,S1,S2,S3,S4")
    p.add_argument("--arms", default=",".join(ARMS))
    args = p.parse_args(argv)

    dcfg, cname = corpus_of(args)
    seeds = seeds_of(args)
    sids = [s.strip() for s in args.splits.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip() in ARMS]

    df, prov = get_corpus(dcfg, cname, rebuild=args.rebuild)
    mcfg = ModelConfig()
    feats = get_features(df, cname, mcfg, rebuild=args.rebuild)
    y_all = feats["y"]
    tcfg = TrainConfig()

    rows_out: list[dict] = []
    todo = [(sid, seed) for sid in sids for seed in seeds]
    t0 = time.time()

    for i, (sid, seed) in enumerate(todo, 1):
        print("\n" + progress_bar(i - 1, len(todo), f"E12 {sid} seed={seed}"),
              flush=True)
        res = split(df, seed, SplitConfig(split_id=sid, seed=seed))

        # Deep runs are length-bucketed. E1 recorded no order at all and E2
        # recorded it for only 9 of 24 runs, so the reconstruction path carries
        # most of this experiment. e11 validated it against the 9 runs that
        # hold both and it matched exactly.
        lengths = np.asarray(feats["am"][res.test_idx]).sum(1)
        recon = eval_row_order(lengths, tcfg.batch_size, tcfg.bucket_pool_batches)

        loaded: dict[str, tuple] = {}
        for arm in arms:
            for exp, pat in ARMS[arm]:
                run_id = pat.format(corpus=cname, sid=sid, seed=seed)
                got = load_arm(exp, run_id, res.test_idx, y_all, recon=recon,
                               permuted=(arm in DEEP_ARMS))
                if got is not None:
                    loaded[arm] = got
                    break
        if len(loaded) < 2:
            print(f"      only {len(loaded)} arm(s) present; skipping", flush=True)
            continue
        print(f"      arms: {', '.join(sorted(loaded))}", flush=True)

        for a, b in combinations(sorted(loaded), 2):
            al = align(loaded[a], loaded[b])
            if al is None:
                print(f"      SKIP {a} vs {b}: rows or labels disagree", flush=True)
                continue
            pa, pb, y = al
            # How each arm's row order was recovered. `belka.audit` warns that
            # E1's thirteen runs and fifteen of E2's record no emission order
            # and rest on eval_row_order, and that a headline number should
            # prefer a re-run over trusting it. The whole S0/S1 deep arm is in
            # that category, so the provenance travels in the row rather than
            # living only in a log the paper will never quote.
            prov_a, prov_b = loaded[a][3], loaded[b][3]
            meta = {"exp_id": "E12", "analysis": "prediction_agreement",
                    "corpus": cname, "split_id": sid, "seed": seed,
                    "pair": f"{a}|{b}", "arm_a": a, "arm_b": b,
                    "pair_kind": pair_kind(a, b),
                    "order_provenance_a": prov_a, "order_provenance_b": prov_b,
                    "any_reconstructed": bool("reconstructed" in (prov_a, prov_b)),
                    "note": NOTE}

            # micro: every (molecule, target) pair on one axis, which is the
            # axis E6b's micro-AP is computed on.
            rows_out.append({**meta, "axis": "micro",
                             **agreement(pa.ravel(), pb.ravel(), y.ravel())})
            for t, prot in enumerate(PROTEINS):
                rows_out.append({**meta, "axis": prot,
                                 **agreement(pa[:, t], pb[:, t], y[:, t])})

    if not rows_out:
        print("[e12] no arm pairs matched; nothing written")
        return 1

    merge_csv_on(rows_out, RESULTS / "E12_prediction_agreement.csv", E12_KEYS)
    (RESULTS / "E12_prediction_agreement.manifest.json").write_text(json.dumps({
        "exp_id": "E12", "corpus": cname, "splits": sids, "seeds": seeds,
        "arms": arms, "n_rows": len(rows_out),
        "wall_s": round(time.time() - t0, 1),
        "alignment": "intersect recovered dataframe row indices; require "
                     "identical labels on the shared rows",
        "reference": "deep vs deep_woBB at the same split and seed (E4 measured "
                     "this ablation at -0.0002 micro-AP); a yardstick, not a "
                     "bound -- within_codebase pairs exceed it",
        "git": git_provenance(), "libraries": library_versions(),
        "hardware": hardware(), "corpus_provenance": prov.get("achieved", {}),
    }, indent=2), encoding="utf-8")

    d = pd.DataFrame(rows_out)
    m = d[d.axis == "micro"]
    print("\n" + "=" * 96)
    print("  E12: do the arms rank the same molecules? (micro axis, mean over seeds)")
    print("=" * 96)
    for sid in sorted(m.split_id.unique()):
        g = m[m.split_id == sid]
        piv = g.groupby(["pair_kind", "pair"]).agg(
            seeds=("seed", "nunique"),
            rho=("spearman_rho", "mean"),
            topk=("topk_overlap", "mean"),
            fp_jac=("topk_fp_jaccard", "mean"),
            tp_jac=("topk_tp_jaccard", "mean"),
            prev=("prevalence", "mean"))
        print(f"\n  {sid}")
        print(piv.round(4).to_string())
    print("=" * 96)
    print("  Read cross_architecture against within_architecture_reference at")
    print("  the same rung. A ratio near 1.0 means the architectures are doing")
    print("  the same thing at the output, whatever their representations look")
    print("  like. The reference is a yardstick, not a bound.")
    print("=" * 96)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
