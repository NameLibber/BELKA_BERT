"""E8 -- is the multimodal premise true? Representation overlap and fusion.

**The claim this experiment settles.** The manuscript asserts that the three
branches are "orthogonal and complementary" and that the fusion choice
"materially affects calibration, interpretability, and robustness". Neither
sentence is backed by a measurement: both are inferred from AP deltas, and E4
showed those deltas are mostly seed noise. This experiment measures the
representations directly and trains the fusion variants side by side, so the
two sentences become earned or get withdrawn.

**What "orthogonal" has to mean to be checkable.** Three different things are
conflated in the paper, and they come apart here:

1. *Geometric* overlap -- do the branch embeddings span the same subspace?
   Measured by linear and kernel CKA, and by SVCCA canonical correlations.
2. *Statistical* dependence -- does knowing branch A tell you branch B?
   Measured by cross-prediction R^2 (ridge, A -> B) and by a binned MI
   estimate on the leading principal components.
3. *Task* complementarity -- does combining branches beat the best single one?
   Measured by linear probes on each branch, each pair and all three.

A pair can be geometrically near-orthogonal and still statistically redundant
(ECFP4 and ChemBERTa both encode structure, in different bases), which is
exactly the trap the paper's wording falls into. Reporting all three is what
makes the distinction visible.

**Leakage discipline.** Probes are fitted on embeddings of TRAIN-split
molecules and evaluated on TEST-split molecules, so no probe ever sees a test
label. The encoder itself was trained on the train split, which is the
standard and unavoidable circularity of probing -- stated here rather than
hidden, and it is why the probe numbers are read as relative gaps between
branch subsets, never as absolute performance.

**Prevalence.** Every probe AP is reported beside the prevalence of the rows it
was scored on, and with its lift, per the campaign rule.

Outputs ``results/E8_representation_analysis.csv``,
``results/E8_fusion_comparison.csv``, ``results/E8_probes.csv``,
``figures/E8_cka_matrix.png``, ``figures/E8_probe_bars.png``.
"""

from __future__ import annotations

import itertools
import json
import sys
import time

import numpy as np

from .. import PROTEINS
from ..config import (
    REVISION2,
    ExpConfig,
    MetricConfig,
    ModelConfig,
    SplitConfig,
    TrainConfig,
)
from ..manifest import git_provenance, hardware, library_versions
from ..progress import progress_bar
from ..splits import split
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

# A representation row is about a branch PAIR (or a per-seed summary /
# complementarity statement); a fusion row is about one fusion mechanism.
# Keyed on all of them, --skip-representation no longer deletes the CKA table.
E8_REPR_KEYS = ("analysis", "split_id", "seed", "branch_a", "branch_b",
                "fusion")
E8_PROBE_KEYS = ("analysis", "split_id", "seed", "branches")

# The spec's fixed sample size for the representation analysis. 50k test
# molecules is enough for stable CKA while keeping the 1152-column matrices in
# memory; the kernel variants subsample further because an n x n kernel at
# n=50k is 2.5e9 entries.
N_SAMPLE = 50_000
N_KERNEL = 4_000
# Probe regularisation grid. Selected per branch subset on a validation split
# held out of the TRAIN sample, because the branches differ in width by an
# order of magnitude (smiles 1536, fp 256, bb 128) and one shared C measures
# the penalty budget rather than what is linearly decodable.
C_GRID: tuple[float, ...] = (0.003, 0.01, 0.03, 0.1, 1.0)
PROBE_VAL_FRAC = 0.25
N_PCA = 64          # SVCCA works on the leading subspace, not raw dimensions
N_MI_COMPONENTS = 5
MI_BINS = 16

# Fusion arms. "early" is the submitted model and already trained as E4's FULL
# arm, so only the other three cost GPU time.
FUSION_ARMS: tuple[tuple[str, str], ...] = (
    ("early", "FULL"),
    ("late", "fusion_late"),
    ("gated", "fusion_gated"),
    ("xattn", "fusion_xattn"),
)


# ---------------------------------------------------------------- geometry ---
def _center(x: np.ndarray) -> np.ndarray:
    return x - x.mean(axis=0, keepdims=True)


def cka_linear(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA. 1 means the two representations span the same subspace.

    Computed in feature space (d x d Gram matrices) rather than sample space,
    which is what makes n=50k affordable: the identity
    ||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F) needs no n x n matrix.
    """
    x, y = _center(np.asarray(x, dtype=np.float64)), _center(np.asarray(y, dtype=np.float64))
    xty = x.T @ y
    num = float((xty * xty).sum())
    xtx, yty = x.T @ x, y.T @ y
    den = float(np.sqrt((xtx * xtx).sum()) * np.sqrt((yty * yty).sum()))
    return num / den if den > 0 else float("nan")


def _rbf(x: np.ndarray) -> np.ndarray:
    d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1) if x.shape[0] <= 1500 else None
    if d2 is None:
        sq = (x * x).sum(1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (x @ x.T), 0.0)
    # Median heuristic for the bandwidth: scale-free, and the usual choice.
    med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
    return np.exp(-d2 / (2.0 * med))


def cka_kernel(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> float:
    """RBF-kernel CKA on a subsample, with the median bandwidth heuristic.

    Reported beside the linear value because a pair can be linearly
    near-orthogonal while sharing nonlinear structure; if the two disagree,
    the paper's "orthogonal" claim cannot rest on the linear number alone.
    """
    n = min(N_KERNEL, x.shape[0])
    idx = rng.choice(x.shape[0], size=n, replace=False)
    kx, ky = _rbf(np.asarray(x[idx], dtype=np.float64)), _rbf(np.asarray(y[idx], dtype=np.float64))
    h = np.eye(n) - 1.0 / n
    kx, ky = h @ kx @ h, h @ ky @ h
    num = float((kx * ky).sum())
    den = float(np.sqrt((kx * kx).sum()) * np.sqrt((ky * ky).sum()))
    return num / den if den > 0 else float("nan")


def _pca(x: np.ndarray, k: int) -> np.ndarray:
    xc = _center(np.asarray(x, dtype=np.float64))
    # Economy SVD on the covariance side: d is at most 768 here.
    _u, s, vt = np.linalg.svd(xc, full_matrices=False)
    k = min(k, vt.shape[0])
    return xc @ vt[:k].T


def svcca(x: np.ndarray, y: np.ndarray, k: int = N_PCA) -> tuple[float, float, list[float]]:
    """SVCCA: CCA on the leading k principal subspaces.

    Returns (mean correlation, top correlation, the full spectrum). Raw CCA on
    full dimensions is degenerate when d approaches n in the subsample; the
    PCA step is what SVCCA adds and why it is the standard choice here.
    """
    xp, yp = _pca(x, k), _pca(y, k)
    qx, _ = np.linalg.qr(xp)
    qy, _ = np.linalg.qr(yp)
    s = np.linalg.svd(qx.T @ qy, compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    return float(s.mean()), float(s.max()), [float(v) for v in s[:10]]


def binned_mi(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> float:
    """Mean pairwise MI between leading principal components, in nats.

    An honest estimator with an honest limitation: MI in 768 dimensions is not
    estimable from 50k samples, so this reduces each side to its leading
    components and bins them. It detects dependence between the dominant
    directions, which is the question the paper's "orthogonal" claim actually
    raises, and it is biased upward by binning -- so a LOW value is the
    informative outcome, a high one merely says "dependent".
    """
    xp, yp = _pca(x, N_MI_COMPONENTS), _pca(y, N_MI_COMPONENTS)
    vals = []
    for i in range(xp.shape[1]):
        for j in range(yp.shape[1]):
            a = np.digitize(xp[:, i], np.quantile(xp[:, i], np.linspace(0, 1, MI_BINS + 1)[1:-1]))
            b = np.digitize(yp[:, j], np.quantile(yp[:, j], np.linspace(0, 1, MI_BINS + 1)[1:-1]))
            joint = np.zeros((MI_BINS, MI_BINS))
            np.add.at(joint, (a, b), 1.0)
            joint /= joint.sum()
            px, py = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
            nz = joint > 0
            vals.append(float((joint[nz] * np.log(joint[nz] / (px @ py)[nz])).sum()))
    return float(np.mean(vals)) if vals else float("nan")


def cross_prediction_r2(x: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> float:
    """Ridge R^2 predicting y from x, fitted and scored on disjoint halves.

    This is the evidence the paper needs and never supplied: if branch B can be
    linearly reconstructed from branch A, the two are redundant whatever their
    CKA says. Scored out-of-sample so the 768-column design cannot overfit its
    way to a high R^2.
    """
    n = x.shape[0]
    cut = n // 2
    xa = _center(np.asarray(x[:cut], dtype=np.float64))
    xb = np.asarray(x[cut:], dtype=np.float64) - np.asarray(x[:cut], dtype=np.float64).mean(0)
    ya = _center(np.asarray(y[:cut], dtype=np.float64))
    ymu = np.asarray(y[:cut], dtype=np.float64).mean(0)
    yb = np.asarray(y[cut:], dtype=np.float64) - ymu
    d = xa.shape[1]
    w = np.linalg.solve(xa.T @ xa + alpha * np.eye(d), xa.T @ ya)
    pred = xb @ w
    ss_res = float(((yb - pred) ** 2).sum())
    ss_tot = float((yb ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


# -------------------------------------------------------------- embeddings ---
def extract_embeddings(df, feats: dict, cname: str, sid: str, seed: int,
                       variant: str = "FULL", n_sample: int = N_SAMPLE):
    """Per-branch embeddings for a train sample and a test sample.

    Returns ``(train_parts, train_y, test_parts, test_y, names, meta)`` where
    each ``parts`` maps a branch name to an (n, d) array. Both samples come
    from the same trained model; the train one exists only to fit probes
    without touching test labels.
    """
    import torch

    from ..featurize import build_bb_vocab, encode_bb_ids
    from ..models import build_model
    from .e7 import _dapt_path

    # The original E4 run first. Failing that, a checkpoint rebuilt by
    # e4ckpt: most of the campaign's analyses read test_probs.npy, which
    # survived the checkpoint cleanup, but this one reads weights, and at S3
    # the weights are gone. The rebuild lives in its own experiment directory
    # so that restoring weights can never edit the published ablation table.
    # Whichever file is used is recorded in meta["checkpoint"], so a geometry
    # row always says which model it was measured on.
    stem = f"{cname}_{sid}_{variant}_seed{seed}"
    ckpt = None
    for exp_dir in ("E4", "E4ckpt"):
        run_dir = REVISION2 / "runs" / exp_dir / stem
        for name in ("best.pt", "last.pt"):
            if (run_dir / name).exists():
                ckpt = run_dir / name
                break
        if ckpt is not None:
            break
    if ckpt is None:
        return None

    res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
    vocab = build_bb_vocab(df, res.train_idx)
    bb_ids = encode_bb_ids(df, vocab)
    model, _mcfg, _src = build_model(variant, ModelConfig(), len(vocab), _dapt_path())
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()

    rng = np.random.default_rng(seed)

    def grab(idx: np.ndarray):
        take = rng.choice(idx, size=min(n_sample, len(idx)), replace=False)
        take = np.sort(take)
        chunks: dict[str, list[np.ndarray]] = {}
        names: list[str] = []
        with torch.no_grad():
            for s in range(0, len(take), 256):
                sl = take[s:s + 256]
                parts, nm = model.branches(
                    input_ids=torch.as_tensor(feats["ids"][sl]).long().to(dev),
                    attention_mask=torch.as_tensor(feats["am"][sl]).long().to(dev),
                    # Packed 2048-bit ECFP4 -> 256 uint8/row on disk.
                    fp_bits=torch.as_tensor(np.unpackbits(
                        np.asarray(feats["fp"][sl], dtype=np.uint8), axis=1
                    ).astype(np.float32)).to(dev),
                    bb_ids=torch.as_tensor(bb_ids[sl]).long().to(dev),
                )
                names = nm
                for n, p in zip(nm, parts):
                    chunks.setdefault(n, []).append(p.float().cpu().numpy())
        out = {n: np.concatenate(v) for n, v in chunks.items()}
        y = df.iloc[take][list(PROTEINS)].to_numpy().astype(np.float32)
        return out, y, names

    tr_parts, tr_y, names = grab(res.train_idx)
    te_parts, te_y, _ = grab(res.test_idx)
    meta = {
        "checkpoint": str(ckpt.relative_to(REVISION2)),
        "n_train_sample": int(tr_y.shape[0]),
        "n_test_sample": int(te_y.shape[0]),
        "dims": {n: int(tr_parts[n].shape[1]) for n in names},
    }
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return tr_parts, tr_y, te_parts, te_y, names, meta


# ------------------------------------------------------------------ probes ---
def probe_subsets(tr_parts: dict, tr_y: np.ndarray, te_parts: dict,
                  te_y: np.ndarray, names: list[str], sid: str, seed: int) -> list[dict]:
    """Linear probes on every non-empty subset of branches.

    The measured complementarity is the gap between the best single branch and
    all three. Fitted on train-split embeddings, scored on test-split ones.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from ..metrics import _weighted_ap

    rows: list[dict] = []
    subsets = [c for r in range(1, len(names) + 1)
               for c in itertools.combinations(names, r)]
    # Validation rows carved out of the TRAIN sample, fixed across subsets so
    # every subset is selected and scored on identical rows.
    n_tr = tr_y.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_tr)
    n_val = max(1, int(PROBE_VAL_FRAC * n_tr))
    va_i, fit_i = perm[:n_val], perm[n_val:]

    for combo in subsets:
        xtr = np.concatenate([tr_parts[n] for n in combo], axis=1)
        xte = np.concatenate([te_parts[n] for n in combo], axis=1)
        sc = StandardScaler().fit(xtr[fit_i])
        xfit_s, xva_s = sc.transform(xtr[fit_i]), sc.transform(xtr[va_i])
        xte_s = sc.transform(xte)

        # One fit per target per C; the chosen C is the one with the best
        # VALIDATION AP, and only then is the test set touched.
        per_target: dict[str, float] = {}
        chosen: dict[str, float] = {}
        micro_scores, micro_y = [], []
        for t, name in enumerate(PROTEINS):
            if tr_y[fit_i, t].sum() < 10 or tr_y[va_i, t].sum() < 5:
                per_target[name] = float("nan")
                continue
            best = (-np.inf, None, None)
            for c in C_GRID:
                lr = LogisticRegression(max_iter=3000, C=c)
                lr.fit(xfit_s, tr_y[fit_i, t])
                va_ap = float(_weighted_ap(tr_y[va_i, t],
                                           lr.predict_proba(xva_s)[:, 1]))
                if va_ap > best[0]:
                    best = (va_ap, c, lr)
            _va, c_best, lr = best
            chosen[name] = float(c_best)
            scores = lr.predict_proba(xte_s)[:, 1]
            per_target[name] = float(_weighted_ap(te_y[:, t], scores))
            micro_scores.append(scores)
            micro_y.append(te_y[:, t])
        if not micro_scores:
            continue
        ms = np.concatenate(micro_scores)
        my = np.concatenate(micro_y)
        prev = float(my.mean())
        ap = float(_weighted_ap(my, ms))
        rows.append({
            "exp_id": "E8", "analysis": "linear_probe", "split_id": sid, "seed": seed,
            "branches": "+".join(combo), "n_branches": len(combo),
            "n_features": int(xtr.shape[1]),
            "micro_AP": ap, "micro_prevalence": prev,
            "micro_AP_lift": ap / prev if prev else float("nan"),
            **{f"{k}_AP": v for k, v in per_target.items()},
            **{f"{k}_C": chosen.get(k, float("nan")) for k in PROTEINS},
            "C_grid": ";".join(f"{c:g}" for c in C_GRID),
            "n_fit_probe": int(len(fit_i)), "n_val_probe": int(len(va_i)),
            "n_test_probe": int(xte.shape[0]),
            "note": "logistic probe fitted on TRAIN-split embeddings, scored on "
                    "TEST-split rows; prevalence beside AP. C is selected PER SUBSET on "
                    "a validation split held out of the train sample, because the "
                    "branches differ in width by an order of magnitude (smiles 1536, fp "
                    "256, bb 128) and one shared C measures the penalty budget rather "
                    "than what is linearly decodable -- at a fixed C=1.0 the wide "
                    "subsets scored BELOW fp alone. The encoder saw the train split, so "
                    "read these as relative gaps between subsets, not as absolute "
                    "performance.",
        })
    return rows


def probe_complementarity(rows: list[dict], sid: str, seed: int,
                          names: list[str]) -> list[dict]:
    """Best-single vs all-three: the complementarity the paper asserts."""
    if not rows:
        return []
    singles = [r for r in rows if r["n_branches"] == 1]
    full = [r for r in rows if r["n_branches"] == len(names)]
    if not singles or not full:
        return []
    best = max(singles, key=lambda r: r["micro_AP"])
    allb = full[0]
    gain = allb["micro_AP"] - best["micro_AP"]
    return [{
        "exp_id": "E8", "analysis": "probe_complementarity", "split_id": sid,
        "seed": seed, "best_single_branch": best["branches"],
        "best_single_AP": best["micro_AP"], "all_branches_AP": allb["micro_AP"],
        "complementarity_gain_AP": gain,
        "relative_gain_pct": 100.0 * gain / best["micro_AP"] if best["micro_AP"] else float("nan"),
        "micro_prevalence": allb["micro_prevalence"],
        "note": "measured complementarity = all-three minus best-single, under a LINEAR "
                "probe on frozen embeddings with C selected per subset. A small gain "
                "means the branches are task-redundant however orthogonal their "
                "geometry looks, which is the distinction the manuscript's 'orthogonal "
                "and complementary' conflates. A NEGATIVE gain is not evidence of "
                "anti-complementarity: it means the probe, not the representation, is "
                "the binding constraint, and it is why C is tuned per subset.",
    }]


# ---------------------------------------------------------------- analysis ---
def representation_analysis(df, feats: dict, cname: str, sid: str,
                            seeds: list[int]) -> tuple[list[dict], list[dict]]:
    """Parts 1-3 of the spec: geometry, dependence, and task complementarity."""
    rows: list[dict] = []
    probe_rows: list[dict] = []
    for i, seed in enumerate(seeds, 1):
        got = extract_embeddings(df, feats, cname, sid, seed)
        if got is None:
            print(f"[e8] no FULL checkpoint for seed {seed}; skipping", flush=True)
            continue
        tr_parts, tr_y, te_parts, te_y, names, meta = got
        rng = np.random.default_rng(seed)

        for a, b in itertools.combinations(names, 2):
            xa, xb = te_parts[a], te_parts[b]
            lin = cka_linear(xa, xb)
            ker = cka_kernel(xa, xb, rng)
            mean_cc, top_cc, spectrum = svcca(xa, xb)
            mi = binned_mi(xa, xb, rng)
            r2_ab = cross_prediction_r2(xa, xb)
            r2_ba = cross_prediction_r2(xb, xa)
            rows.append({
                "exp_id": "E8", "analysis": "representation_pair", "split_id": sid,
                "seed": seed, "branch_a": a, "branch_b": b,
                "dim_a": meta["dims"][a], "dim_b": meta["dims"][b],
                "cka_linear": lin, "cka_kernel_rbf": ker,
                "svcca_mean_corr": mean_cc, "svcca_top_corr": top_cc,
                "svcca_top10": ";".join(f"{v:.4f}" for v in spectrum),
                "binned_mi_nats": mi,
                "cross_pred_r2_a_to_b": r2_ab, "cross_pred_r2_b_to_a": r2_ba,
                "n_sample": meta["n_test_sample"], "n_kernel_sample": N_KERNEL,
                "note": "CKA/SVCCA measure GEOMETRIC overlap; cross_pred_r2 and MI measure "
                        "STATISTICAL dependence. They can disagree, and the manuscript's "
                        "'orthogonal' claim needs the second, not the first: a high "
                        "cross-prediction R^2 means redundancy no matter how low CKA is.",
            })

        pr = probe_subsets(tr_parts, tr_y, te_parts, te_y, names, sid, seed)
        probe_rows += pr
        rows += probe_complementarity(pr, sid, seed, names)
        print(progress_bar(i, len(seeds), f"E8 representation seed={seed}"), flush=True)
    return rows, probe_rows


def _summarise(rows: list[dict], sid: str) -> list[dict]:
    """Across-seed means, with the per-seed spread that decides what is real."""
    import pandas as pd

    pairs = [r for r in rows if r.get("analysis") == "representation_pair"]
    if not pairs:
        return []
    d = pd.DataFrame(pairs)
    out = []
    for (a, b), g in d.groupby(["branch_a", "branch_b"]):
        out.append({
            "exp_id": "E8", "analysis": "representation_summary", "split_id": sid,
            "branch_a": a, "branch_b": b, "n_seeds": int(len(g)),
            "cka_linear_mean": float(g.cka_linear.mean()),
            "cka_linear_sd": float(g.cka_linear.std()),
            "cka_kernel_mean": float(g.cka_kernel_rbf.mean()),
            "svcca_mean_corr_mean": float(g.svcca_mean_corr.mean()),
            "binned_mi_mean": float(g.binned_mi_nats.mean()),
            "cross_pred_r2_mean": float(
                np.mean(np.concatenate([g.cross_pred_r2_a_to_b.to_numpy(),
                                        g.cross_pred_r2_b_to_a.to_numpy()]))),
            "note": "means over seeds with sd, so a pair is only called orthogonal where "
                    "the seeds agree.",
        })
    return out


# ------------------------------------------------------------------ fusion ---
def fusion_comparison(df, feats: dict, cname: str, sid: str, seeds: list[int],
                      dcfg, confirm: bool) -> list[dict]:
    """Part 4: train late / gated / xattn and compare with the submitted concat.

    "early" is the submitted model and is already trained as E4's FULL arm, so
    it is read from there rather than retrained -- same split, same seeds, same
    budget, which is what makes the comparison fair.
    """
    from ..featurize import build_bb_vocab, encode_bb_ids
    from ..models import build_model
    from ..train import train_run
    from .e7 import _dapt_path

    todo = [(f, v) for f, v in FUSION_ARMS if f != "early"]
    res0 = split(df, seeds[0], SplitConfig(split_id=sid, seed=seeds[0]))
    project_cost([(f"E8 {v} x seeds", len(seeds), len(res0.train_idx),
                   len(res0.val_idx), len(res0.test_idx)) for _f, v in todo],
                 confirm=confirm)

    dapt = _dapt_path()
    n_done, total = 0, len(todo) * len(seeds)
    for seed in seeds:
        res = None
        for fusion, variant in todo:
            rid = f"{cname}_{sid}_{variant}_seed{seed}"
            if (REVISION2 / "runs" / "E8" / rid / "manifest.json").exists():
                n_done += 1
                print(progress_bar(n_done, total, f"E8 skip {variant} seed={seed} (done)"),
                      flush=True)
                continue
            if res is None:
                res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
                vocab = build_bb_vocab(df, res.train_idx)
                # train_run builds its BelkaDataset from arrays["bb"], so the
                # encoded ids must travel with the features: get_features
                # returns tokens/ECFP/labels only, because the BB vocabulary
                # depends on the split and cannot be cached alongside them.
                bb = encode_bb_ids(df, vocab)
            exp = ExpConfig(
                exp_id="E8", run_id=rid, variant=variant,
                note=f"E8 fusion comparison: {fusion} fusion; corpus={cname}; rung={sid}",
                data=dcfg, split=SplitConfig(split_id=sid, seed=seed),
                model=ModelConfig(fusion=fusion),
                train=TrainConfig(seed=seed), metrics=MetricConfig(n_bootstrap=2_000),
            )
            arrays = {**feats, "bb": bb, "train_idx": res.train_idx,
                      "val_idx": res.val_idx, "test_idx": res.test_idx}
            print(f"\n=== E8 fusion={fusion} seed={seed} on {sid} ===", flush=True)
            t0 = time.time()
            row = train_run(exp, arrays, res.meta, bb_vocab_size=len(vocab),
                            dapt_path=dapt)
            m, _mc, _s = build_model(variant, ModelConfig(fusion=fusion), len(vocab), None)
            row.update(corpus=cname, fusion=fusion,
                       n_parameters=int(sum(p.numel() for p in m.parameters())),
                       train_wall_s=time.time() - t0)
            del m
            merge_csv([row], RESULTS / "E8_fusion_comparison.csv")
            n_done += 1
            print(progress_bar(n_done, total, "E8 fusion"), flush=True)
    return []


def fusion_statistics(cname: str, sid: str, seeds: list[int]) -> list[dict]:
    """Paired comparison of each fusion against the submitted concat."""
    import pandas as pd

    from ..stats import (ap_bootstrap_draws, pooled_paired_bootstrap,
                         wilcoxon_across_seeds)
    from .e4 import _load_probs

    rows: list[dict] = []
    e4 = RESULTS / "E4_ablations.csv"
    if not e4.exists():
        return rows
    base = pd.read_csv(e4)
    # Three filters, and each one was load-bearing. The reference ARM, not
    # every arm that shares model variant FULL (w/o_FT, w/o_pos_weight and
    # w/o_promisc_reg do too). The right RUNG. And the right CORPUS: the 3M
    # runs carry split_id S3 and variant FULL as well, and they sort FIRST
    # alphabetically, so the `.iloc[0]` below was liable to compare a 500k
    # fusion arm against a 3M baseline -- a different model on a different
    # corpus -- without any error.
    col = "ablation" if "ablation" in base.columns else "variant"
    base = base[base.run_id.astype(str).str.startswith(f"{cname}_")]
    base = base[(base[col] == "FULL") & (base.split_id == sid)]
    if base.seed.duplicated().any():
        raise SystemExit(
            f"E8 fusion baseline is ambiguous at {sid}: "
            f"{len(base)} rows for {base.seed.nunique()} seeds. Refusing to "
            f"pick one arbitrarily with .iloc[0].")
    fus = RESULTS / "E8_fusion_comparison.csv"
    if not fus.exists():
        return rows
    got = pd.read_csv(fus)
    for fusion, variant in FUSION_ARMS:
        if fusion == "early":
            continue
        # Filter the fusion arms by RUNG as well as by variant. The baseline
        # above is already restricted to `sid`; selecting the fusion side on
        # `variant` alone silently pairs arms trained on one split against a
        # baseline measured on another. The fusion arms exist only at S3, so
        # running this at S0 compared S3-trained models with the S0 reference
        # and produced a -0.25 "effect" that looked like a result.
        if "split_id" in got.columns:
            sub = got[(got.variant == variant) & (got.split_id == sid)]
        else:
            sub = got[got.variant == variant]
        common = sorted(set(sub.seed) & set(base.seed))
        if len(common) < 2:
            continue
        a = [float(sub[sub.seed == s].micro_AP.iloc[0]) for s in common]
        b = [float(base[base.seed == s].micro_AP.iloc[0]) for s in common]
        w = wilcoxon_across_seeds(a, b)
        ece_a = [float(sub[sub.seed == s].micro_ECE.iloc[0]) for s in common]
        ece_b = [float(base[base.seed == s].micro_ECE.iloc[0]) for s in common]
        rows.append({
            "exp_id": "E8", "analysis": "fusion_vs_concat", "split_id": sid,
            "fusion": fusion, "comparison": f"{fusion} minus early-concat",
            "seeds": ",".join(str(s) for s in common),
            "AP_fusion": float(np.mean(a)), "AP_concat": float(np.mean(b)),
            "delta_AP": float(np.mean(a) - np.mean(b)),
            "per_seed_delta_AP": ";".join(f"{x - y:+.6f}" for x, y in zip(a, b)),
            "seeds_favouring_fusion": int(sum(1 for x, y in zip(a, b) if x > y)),
            "ECE_fusion": float(np.mean(ece_a)), "ECE_concat": float(np.mean(ece_b)),
            "delta_ECE": float(np.mean(ece_a) - np.mean(ece_b)),
            "seeds_favouring_fusion_ECE": int(sum(1 for x, y in zip(ece_a, ece_b) if x < y)),
            **{f"wilcoxon_{k}": v for k, v in w.items() if k != "note"},
            "note": "the manuscript says the fusion choice 'materially affects calibration, "
                    "interpretability, and robustness'. delta_ECE is the calibration half of "
                    "that sentence, measured. Dual standard applies: a difference counts only "
                    "where the per-seed direction is unanimous.",
        })
    return rows


# ----------------------------------------------------------------- figures ---
def _figures(rows: list[dict], probe_rows: list[dict], sid: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
    except Exception as exc:  # pragma: no cover
        print(f"[figure] skipped ({exc})")
        return

    figs = RESULTS / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    summ = [r for r in rows if r.get("analysis") == "representation_summary"]
    if summ:
        d = pd.DataFrame(summ)
        names = sorted(set(d.branch_a) | set(d.branch_b))
        m = np.eye(len(names))
        k = np.eye(len(names))
        for _, r in d.iterrows():
            i, j = names.index(r.branch_a), names.index(r.branch_b)
            m[i, j] = m[j, i] = r.cka_linear_mean
            k[i, j] = k[j, i] = r.cka_kernel_mean
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, mat, title in ((axes[0], m, "linear CKA"), (axes[1], k, "RBF-kernel CKA")):
            im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis")
            ax.set_xticks(range(len(names)), names)
            ax.set_yticks(range(len(names)), names)
            ax.set_title(f"{title} ({sid})")
            for i in range(len(names)):
                for j in range(len(names)):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                            color="w" if mat[i, j] < 0.6 else "k", fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        p = figs / "E8_cka_matrix.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print(f"[figure] {p}")

    if probe_rows:
        d = pd.DataFrame(probe_rows)
        g = d.groupby("branches").micro_AP.agg(["mean", "std", "count"]).sort_values("mean")
        prev = float(d.micro_prevalence.mean())
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(range(len(g)), g["mean"].to_numpy(),
                xerr=np.nan_to_num(g["std"].to_numpy()), color="#4477aa")
        ax.set_yticks(range(len(g)), list(g.index))
        ax.axvline(prev, color="crimson", ls="--",
                   label=f"prevalence {prev:.4f} (random ranker)")
        ax.set_xlabel("micro AP of a linear probe on frozen embeddings")
        ax.set_title(f"E8 linear probes by branch subset ({sid})")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        p = figs / "E8_probe_bars.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print(f"[figure] {p}")


def _report(rows: list[dict], sid: str) -> None:
    import pandas as pd

    print()
    print("=" * 92)
    print(f"  E8 on {sid}: are the branches orthogonal, and does fusion matter?")
    print("=" * 92)
    summ = [r for r in rows if r.get("analysis") == "representation_summary"]
    if summ:
        d = pd.DataFrame(summ)[["branch_a", "branch_b", "n_seeds", "cka_linear_mean",
                                "cka_kernel_mean", "svcca_mean_corr_mean",
                                "binned_mi_mean", "cross_pred_r2_mean"]]
        print("\n  representation overlap (mean over seeds)")
        print(d.round(4).to_string(index=False))
    comp = [r for r in rows if r.get("analysis") == "probe_complementarity"]
    if comp:
        d = pd.DataFrame(comp)
        print("\n  measured complementarity (linear probe)")
        print(f"    best single branch : {d.best_single_branch.mode().iloc[0]}")
        print(f"    best-single AP     : {d.best_single_AP.mean():.4f}")
        print(f"    all-three AP       : {d.all_branches_AP.mean():.4f}")
        print(f"    gain               : {d.complementarity_gain_AP.mean():+.4f} "
              f"({d.relative_gain_pct.mean():+.2f}%)")
    fus = [r for r in rows if r.get("analysis") == "fusion_vs_concat"]
    if fus:
        d = pd.DataFrame(fus)[["fusion", "AP_fusion", "AP_concat", "delta_AP",
                               "seeds_favouring_fusion", "ECE_fusion", "ECE_concat",
                               "delta_ECE"]]
        print("\n  fusion vs the submitted early concat")
        print(d.round(4).to_string(index=False))
    print("=" * 92)


# -------------------------------------------------------------------- main ---
def main(argv: list[str] | None = None) -> int:
    p = base_parser("E8: representation complementarity and fusion")
    p.add_argument("--split", default="S3", choices=("S0", "S1", "S2", "S3", "S4"))
    p.add_argument("--stats-only", action="store_true",
                   help="representation analysis and statistics only; train no fusion arms")
    p.add_argument("--skip-representation", action="store_true",
                   help="skip part 1-3 and only handle the fusion arms")
    args = p.parse_args(argv)

    seeds = seeds_of(args)
    sid = args.split
    dcfg, cname = corpus_of(args)
    df, _prov = get_corpus(dcfg, cname, rebuild=args.rebuild)
    feats = get_features(df, cname, ModelConfig(), rebuild=args.rebuild)

    rows: list[dict] = []
    probe_rows: list[dict] = []
    if not args.skip_representation:
        print("\n[e8 parts 1-3] representation geometry, dependence, probes", flush=True)
        rows, probe_rows = representation_analysis(df, feats, cname, sid, seeds)
        rows += _summarise(rows, sid)

    if not args.stats_only:
        print("\n[e8 part 4] fusion comparison (GPU)", flush=True)
        fusion_comparison(df, feats, cname, sid, seeds, dcfg, args.confirm)

    rows += fusion_statistics(cname, sid, seeds)

    if probe_rows:
        merge_csv_on(probe_rows, RESULTS / "E8_probes.csv", E8_PROBE_KEYS)
    if rows:
        merge_csv_on(rows, RESULTS / "E8_representation_analysis.csv",
                     E8_REPR_KEYS)
    (RESULTS / "E8_analysis.manifest.json").write_text(json.dumps({
        "exp_id": "E8", "split_id": sid, "corpus": cname,
        "seeds": seeds, "n_sample": N_SAMPLE, "n_kernel_sample": N_KERNEL,
        "n_pca_svcca": N_PCA, "mi_components": N_MI_COMPONENTS, "mi_bins": MI_BINS,
        "fusion_arms": [f for f, _v in FUSION_ARMS],
        "probe": "logistic regression, fitted on train-split embeddings, scored on test",
        "estimand": "micro AP over pooled (molecule, target) pairs, prevalence reported",
        "git": git_provenance(), "libraries": library_versions(),
        "hardware": hardware(),
    }, indent=2), encoding="utf-8")

    _figures(rows, probe_rows, sid)
    _report(rows, sid)
    print(f"[write] {RESULTS / 'E8_representation_analysis.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
