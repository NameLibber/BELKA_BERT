"""E19 -- what the learned representation looks like, and whether that matters.

A projection of an embedding space is the most persuasive figure in molecular
machine learning and the least falsifiable. Points separate, the caption says
the model learned chemistry, and no number in the paper depends on it. The
prior version of this work carried such figures; they were computed on the
split Section 3 shows was degenerate, and they would have looked exactly the
same had the model learned nothing transferable.

So this experiment pairs every projection with a measurement that does not
depend on the projection's hyperparameters:

1. **Neighbourhood label purity.** For each test molecule, the fraction of its
   k nearest neighbours IN EMBEDDING SPACE that share its binding label. This
   is what a picture of separated clusters is supposed to show, stated as a
   number, with the prevalence baseline beside it -- at a positive rate of
   3.5% a random neighbourhood is already 96.5% pure on the negative class,
   so purity is reported against what chance gives.

2. **Effective dimensionality.** The participation ratio of the embedding
   covariance eigenvalues, which says how many directions the branch actually
   uses. A branch that has collapsed reports a low number regardless of how
   its projection is drawn, and a constant branch reports 1.

Both are computed per branch and for the concatenation, at S0 and S4, on
every seed whose checkpoint survived. The 2-D coordinates are saved for one
seed so the figure is reproducible, but no claim rests on them.

The rungs available are the ones whose weights exist: S0 and S4. That is the
contrast the paper needs anyway --- the easiest rung against the hardest ---
and it is the comparison a representation figure in this literature almost
never shows, because the hard rung is not usually run.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .. import PROTEINS
from ..config import REVISION2, ModelConfig
from ..manifest import git_provenance, hardware, library_versions
from .common import (RESULTS, base_parser, corpus_of, get_corpus,
                     get_features, merge_csv_on, seeds_of)
from .e8 import extract_embeddings

E19_KEYS = ("analysis", "corpus", "split_id", "seed", "branch")
PURITY_K = 25
MAX_PURITY_N = 4000      # pairwise distances; quadratic in this
PROJ_N = 2500


def participation_ratio(X: np.ndarray) -> float:
    """How many directions the representation actually uses.

    (sum l)^2 / sum l^2 over covariance eigenvalues: 1 for a rank-one or
    constant block, d for an isotropic one. Unlike a variance-explained
    threshold it needs no cutoff, and unlike a projection it has no
    hyperparameter to tune into a conclusion.
    """
    Xc = X - X.mean(0, keepdims=True)
    if not np.isfinite(Xc).all() or Xc.shape[0] < 2:
        return float("nan")
    s = np.linalg.svd(Xc, compute_uv=False)
    lam = (s ** 2) / max(Xc.shape[0] - 1, 1)
    tot = lam.sum()
    if tot <= 1e-12:
        return 1.0          # a constant branch uses one (degenerate) direction
    return float(tot ** 2 / (lam ** 2).sum())


def neighbourhood_purity(X: np.ndarray, y: np.ndarray, k: int,
                         rng) -> tuple[float, float]:
    """Mean share of a point's k nearest neighbours sharing its label.

    Returns (purity, chance). Chance is the purity a random neighbourhood
    gives at this label's prevalence, which at 3.5% positives is already
    above 0.93 -- quoting purity without it would make every embedding look
    excellent.
    """
    n = len(X)
    if n > MAX_PURITY_N:
        take = np.sort(rng.choice(n, size=MAX_PURITY_N, replace=False))
        X, y = X[take], y[take]
        n = len(X)
    if n <= k + 1:
        return float("nan"), float("nan")
    Xc = X.astype(np.float32)
    # A constant branch has no neighbourhood structure at all; every distance
    # is zero and the "nearest" k are an arbitrary tie. Say so rather than
    # reporting the tie-breaking order as a result.
    if float(np.abs(Xc - Xc[:1]).max()) < 1e-9:
        return float("nan"), float("nan")
    sq = (Xc ** 2).sum(1)
    d = sq[:, None] + sq[None, :] - 2.0 * (Xc @ Xc.T)
    np.fill_diagonal(d, np.inf)
    idx = np.argpartition(d, kth=k, axis=1)[:, :k]
    same = (y[idx] == y[:, None]).mean(1)
    p = float(np.mean(y))
    chance = p * p + (1 - p) * (1 - p)
    return float(same.mean()), float(chance)


def project(X: np.ndarray, seed: int, n: int = PROJ_N):
    """2-D coordinates. PCA first, then t-SNE, which is the usual recipe.

    The projection is for the reader, not for the argument: every claim in
    this experiment is made by `participation_ratio` and
    `neighbourhood_purity`, both of which are projection-free.
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    rng = np.random.default_rng(seed)
    if len(X) > n:
        take = np.sort(rng.choice(len(X), size=n, replace=False))
    else:
        take = np.arange(len(X))
    Z = X[take].astype(np.float32)
    if float(np.abs(Z - Z[:1]).max()) < 1e-9:
        return take, None            # constant: nothing to project
    if Z.shape[1] > 50:
        Z = PCA(n_components=50, random_state=seed).fit_transform(Z)
    ts = TSNE(n_components=2, random_state=seed, init="pca",
              perplexity=min(30, max(5, len(Z) // 100)))
    return take, ts.fit_transform(Z)


def main(argv: list[str] | None = None) -> int:
    p = base_parser("E19 -- embedding geometry at the easiest and hardest rungs")
    p.add_argument("--splits", default="S0,S4")
    p.add_argument("--k", type=int, default=PURITY_K)
    p.add_argument("--proj-seed", type=int, default=42,
                   help="the one seed whose 2-D coordinates are saved")
    args = p.parse_args(argv)

    dcfg, cname = corpus_of(args)
    seeds = seeds_of(args)
    sids = [s.strip() for s in args.splits.split(",") if s.strip()]
    df, prov = get_corpus(dcfg, cname, rebuild=args.rebuild)
    feats = get_features(df, cname, ModelConfig(), rebuild=args.rebuild)

    rows: list[dict] = []
    coords: dict[str, np.ndarray] = {}
    missing: list[str] = []
    t0 = time.time()

    for sid in sids:
        for seed in seeds:
            got = extract_embeddings(df, feats, cname, sid, seed)
            if got is None:
                missing.append(f"{sid} seed {seed}")
                continue
            _tr, _try, te_parts, te_y, names, meta = got
            print(f"[e19] {sid} seed {seed}: {meta['n_test_sample']} test rows, "
                  f"branches {names}", flush=True)
            rng = np.random.default_rng(seed)
            # Any protein for the label; BRD4 is the first and the most
            # common. The purity question is about structure in the space,
            # not about which target.
            y = (te_y[:, 0] > 0.5).astype(np.int8)

            parts = dict(te_parts)
            parts["concat"] = np.concatenate([te_parts[n] for n in names], axis=1)
            for br, X in parts.items():
                pr = participation_ratio(X)
                pur, chance = neighbourhood_purity(X, y, args.k, rng)
                const = bool(float(np.abs(X - X[:1]).max()) < 1e-9)
                rows.append({
                    "exp_id": "E19", "analysis": "embedding_geometry",
                    "corpus": cname, "split_id": sid, "seed": seed,
                    "branch": br, "dim": int(X.shape[1]),
                    "n_test_sample": int(len(X)),
                    "is_constant": const,
                    "participation_ratio": pr,
                    "pr_fraction_of_dim": pr / X.shape[1] if X.shape[1] else float("nan"),
                    "knn_label_purity": pur,
                    "knn_purity_chance": chance,
                    "knn_purity_over_chance": (pur - chance)
                    if np.isfinite(pur) and np.isfinite(chance) else float("nan"),
                    "k": args.k, "prevalence_BRD4": float(y.mean()),
                    "checkpoint": meta["checkpoint"],
                    "note": ("branch emits an identical vector for every "
                             "molecule; neighbourhood purity is undefined and "
                             "the participation ratio is 1 by construction"
                             if const else ""),
                })
            if seed == args.proj_seed:
                for br, X in parts.items():
                    take, Z = project(X, seed)
                    if Z is None:
                        continue
                    coords[f"{sid}__{br}__xy"] = Z.astype(np.float32)
                    coords[f"{sid}__{br}__y"] = y[take].astype(np.int8)

    if not rows:
        print("[e19] no checkpoints found; nothing computed")
        return 1

    merge_csv_on(rows, RESULTS / "E19_embedding_geometry.csv", E19_KEYS)
    if coords:
        np.savez_compressed(RESULTS / "E19_projection.npz", **coords)
    (RESULTS / "E19_embedding_geometry.manifest.json").write_text(json.dumps({
        "exp_id": "E19", "corpus": cname, "splits": sids, "seeds": seeds,
        "k": args.k, "n_rows": len(rows),
        "missing_checkpoints": missing,
        "measures": {
            "participation_ratio": "(sum lambda)^2 / sum lambda^2 over "
                                   "covariance eigenvalues; projection-free",
            "knn_label_purity": "share of the k nearest neighbours in "
                                "EMBEDDING space sharing the BRD4 label, "
                                "reported against the chance value at this "
                                "prevalence",
        },
        "projection": "PCA(50) then t-SNE, saved for one seed, used for the "
                      "figure only; no claim rests on it",
        # Derived, not asserted. This line was a hand-written "S0 and S4 only"
        # that would have kept saying so after a rung was restored.
        "rungs_available": sorted({r["split_id"] for r in rows}),
        "checkpoints_used": sorted({r["checkpoint"] for r in rows}),
        "wall_s": round(time.time() - t0, 1),
        "git": git_provenance(), "libraries": library_versions(),
        "hardware": hardware(), "corpus_provenance": prov.get("achieved", {}),
    }, indent=2), encoding="utf-8")

    d = pd.DataFrame(rows)
    print("\n" + "=" * 96)
    print("  E19: embedding geometry, means over seeds")
    print("=" * 96)
    print(d.groupby(["split_id", "branch"]).agg(
        dim=("dim", "first"),
        PR=("participation_ratio", "mean"),
        PR_frac=("pr_fraction_of_dim", "mean"),
        purity=("knn_label_purity", "mean"),
        chance=("knn_purity_chance", "mean"),
        over=("knn_purity_over_chance", "mean"),
    ).round(4).to_string())
    print("=" * 96)
    if missing:
        print(f"  no checkpoint for: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
