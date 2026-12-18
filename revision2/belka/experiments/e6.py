"""E6 -- classical ECFP4 baselines on the *same* splits as the fusion model.

Why this experiment decides the paper's fate
--------------------------------------------
On the enriched 94%-binder subset the submitted paper reports LogReg 0.9536,
LightGBM 0.9612 and BELKA-BERT Hybrid 0.9722, and calls that "improved over
LightGBM across all AP metrics". At that corpus's prevalence of 0.3292 those
are lifts of 2.897x, 2.920x and 2.954x: the fusion model's entire margin over
gradient-boosted fingerprints is **+0.034x lift, a 1.2% relative gain**, from
a single seed with no confidence interval.

There is no classical baseline anywhere in the repository at honest
prevalence: ``rev04_baselines.csv`` carries only an AttentiveFP GNN and
SMILES-only ChemBERTa. So the question the contribution rests on -- does
multimodal fusion beat gradient-boosted ECFP4 when the positive rate is
realistic? -- has never been measured.

This module measures it, on the identical corpus, splits, seeds, metric suite
and bootstrap as E1, and pairs the two models over the molecules their test
sets share. It costs no GPU time.

Faithfulness
------------
The hyperparameters are copied from the submitted
``belka-logistic-regression-and-lightgbm-04january.ipynb`` so that the
comparison is against *the paper's own baseline*, not a stronger one we tuned.
Where that configuration is visibly undercooked -- ``max_iter=100`` for saga
on 2048 sparse features, which the notebook itself annotates "Lower
iterations for speed" -- we record the fact in the ``note`` column rather than
silently fixing it, and ``--converged`` additionally runs a properly converged
logistic regression so the paper can state whether the baseline was
handicapped.

Acceptance
----------
Either the fusion model's advantage over LightGBM survives with a CI clear of
zero on honest splits -- and the paper has a defensible contribution -- or it
does not, and the honest claim becomes "fusion adds little over fingerprints
on DEL data", which is still publishable and considerably more interesting
than a 1.2% margin presented as a win.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import scipy.sparse as sp

from ..config import (
    MetricConfig,
    ModelConfig,
    REVISION2,
    SplitConfig,
    TrainConfig,
)
from ..manifest import RunManifest
from ..metrics import evaluate
from ..splits import split
from ..stats import holm_bonferroni, paired_bootstrap, wilcoxon_across_seeds
from ..train import eval_row_order
from .common import (RESULTS, base_parser, corpus_of, get_corpus, get_features,
                     merge_csv, save_csv, seeds_of)

# Leave headroom for the GPU job's dataloader: E6 is expected to run while E1
# or E2 is still training, and starving that loop would cost more wall-clock
# than E6 saves.
N_JOBS = 6

# Copied verbatim from the submitted baseline notebook, cell 4.
LOGREG_AS_PUBLISHED = dict(solver="saga", class_weight="balanced", max_iter=100)
LOGREG_CONVERGED = dict(solver="saga", class_weight="balanced", max_iter=3_000, tol=1e-4)
LGBM_AS_PUBLISHED = dict(n_estimators=100, learning_rate=0.05, class_weight="balanced",
                         verbosity=-1)


def unpack_sparse(fp_packed: np.ndarray, idx: np.ndarray, n_bits: int) -> sp.csr_matrix:
    """Unpack bit-packed ECFP rows into a CSR matrix.

    ECFP4 at 2048 bits sets on the order of tens of bits per molecule, so the
    dense form of a 357k-row training set is ~730 MB of mostly zeros while CSR
    is an order of magnitude smaller and is what both estimators consume
    natively. Unpacking is done in chunks because ``fp_packed`` is a memmap.

    The data buffer is float32, not the uint8 the bits arrive as: LightGBM's
    CSR ingest rejects integer dtypes outright
    (``Expected np.float32 or np.float64``), and sklearn would upcast anyway.
    """
    rows = []
    chunk = 50_000
    for lo in range(0, len(idx), chunk):
        block = np.asarray(fp_packed[idx[lo:lo + chunk]])
        bits = np.unpackbits(block, axis=1)[:, :n_bits]
        rows.append(sp.csr_matrix(bits, dtype=np.float32))
    out = sp.vstack(rows, format="csr")
    assert out.shape == (len(idx), n_bits), f"unpack shape {out.shape} != {(len(idx), n_bits)}"
    return out


def _logits(p: np.ndarray) -> np.ndarray:
    """Log-odds, clipped so a saturated probability stays finite."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def fit_models(
    which: str,
    x_tr: sp.csr_matrix,
    y_tr: np.ndarray,
    x_eval: list[sp.csr_matrix],
    seed: int,
    converged: bool = False,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Train one binary model per target; return probabilities for each eval set.

    Neither estimator supports multi-label natively through the sklearn API,
    and the submitted notebook loops over targets for LightGBM, so we loop for
    both. ``info`` carries the convergence evidence.
    """
    from .. import PROTEINS

    probs = [np.zeros((x.shape[0], len(PROTEINS)), dtype=np.float64) for x in x_eval]
    info: dict[str, Any] = {"per_target": {}}

    for t, name in enumerate(PROTEINS):
        t0 = time.time()
        if which == "logreg":
            from sklearn.linear_model import LogisticRegression

            from sklearn.exceptions import ConvergenceWarning

            # No n_jobs: it has been a no-op for LogisticRegression since
            # sklearn 1.8 and emits a deprecation warning that would otherwise
            # pollute the convergence evidence. saga's parallelism comes from
            # BLAS, so cap it with OMP_NUM_THREADS in the environment instead.
            params = dict(LOGREG_CONVERGED if converged else LOGREG_AS_PUBLISHED)
            clf = LogisticRegression(random_state=seed, **params)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                clf.fit(x_tr, y_tr[:, t])
            n_iter = int(np.max(clf.n_iter_))
            hit_cap = n_iter >= params["max_iter"]
            info["per_target"][name] = {
                "n_iter": n_iter, "max_iter": params["max_iter"],
                "hit_iteration_cap": hit_cap,
                "convergence_warnings": [str(w.message)[:200] for w in caught
                                         if issubclass(w.category, ConvergenceWarning)],
                "fit_sec": round(time.time() - t0, 1),
            }
        elif which == "lightgbm":
            from lightgbm import LGBMClassifier

            clf = LGBMClassifier(n_jobs=N_JOBS, random_state=seed, **LGBM_AS_PUBLISHED)
            clf.fit(x_tr, y_tr[:, t])
            info["per_target"][name] = {
                "n_estimators": int(clf.n_estimators_),
                "n_features": int(clf.n_features_),
                "fit_sec": round(time.time() - t0, 1),
            }
        else:
            raise ValueError(f"unknown model {which!r}")

        for k, x in enumerate(x_eval):
            probs[k][:, t] = clf.predict_proba(x)[:, 1]
        print(f"    {which}/{name}: {time.time() - t0:.0f}s", flush=True)

    return probs, info


def main(argv: list[str] | None = None) -> int:
    p = base_parser(__doc__.strip().splitlines()[0])
    p.add_argument("--models", default="logreg,lightgbm")
    p.add_argument("--splits", default="S0,S1")
    p.add_argument("--converged", action="store_true",
                   help="also fit a properly converged logistic regression")
    p.add_argument("--stats-only", action="store_true",
                   help="recompute E6_statistics.csv from saved predictions; refits nothing. "
                        "Needed when the sweep finished before E1 did, so some fusion "
                        "counterparts did not yet exist to pair against.")
    args = p.parse_args(argv)

    seeds = seeds_of(args)
    dcfg, cname = corpus_of(args)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    split_ids = [s.strip() for s in args.splits.split(",") if s.strip()]

    df, prov = get_corpus(dcfg, cname, rebuild=args.rebuild)
    mcfg = ModelConfig()
    feats = get_features(df, cname, mcfg, rebuild=args.rebuild)
    y_all = feats["y"]

    specs_labels = list(models) + (["logreg_converged"] if "logreg" in models else [])

    if args.stats_only:
        probs_store, per_seed = _load_from_disk(df, cname, split_ids, seeds,
                                                specs_labels, y_all)
        print(f"[stats-only] loaded {len(probs_store)} saved E6 run(s)")
        stat_rows = _compare_against_fusion(probs_store, y_all, cname, split_ids, seeds,
                                            per_seed, feats["am"], TrainConfig())
        save_csv(stat_rows, RESULTS / "E6_statistics.csv")
        return 0

    print("\n" + "-" * 68)
    print("E6 projected cost: 0.00 GPU-h (CPU only; no gate applies)")
    print(f"corpus={cname} n={len(df):,}  models={models}  splits={split_ids}  seeds={seeds}")
    print(f"n_jobs={N_JOBS} of 12 cores, leaving headroom for a concurrent GPU job")
    print("-" * 68 + "\n")

    rows: list[dict] = []
    per_seed: dict[str, list[float]] = {}
    probs_store: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}

    specs = [(m, False) for m in models]
    if args.converged and "logreg" in models:
        specs.append(("logreg", True))

    for seed in seeds:
        for sid in split_ids:
            # Constructed exactly as E1 constructs it -- positional seed, and
            # SplitConfig left at its default seed, because cfg.seed drives the
            # S3/S4 building-block holdout rather than the S0/S1 fold draw.
            # Any divergence here would silently misalign the paired test.
            res = split(df, seed, SplitConfig(split_id=sid))
            x_tr = unpack_sparse(feats["fp"], res.train_idx, mcfg.fp_bits)
            x_va = unpack_sparse(feats["fp"], res.val_idx, mcfg.fp_bits)
            x_te = unpack_sparse(feats["fp"], res.test_idx, mcfg.fp_bits)
            nnz = x_tr.nnz / x_tr.shape[0]
            print(f"\n=== E6 {sid} seed={seed} "
                  f"(train={len(res.train_idx):,} val={len(res.val_idx):,} "
                  f"test={len(res.test_idx):,}; {nnz:.1f} bits set/molecule) ===", flush=True)

            for which, converged in specs:
                label = f"{which}_converged" if converged else which
                run_id = f"{cname}_{sid}_seed{seed}_{label}"
                man = RunManifest(
                    exp_id="E6", run_id=run_id, variant=label, seed=seed, split_id=sid,
                    note="E6 classical ECFP4 baseline; hyperparameters from the submitted "
                         "baseline notebook" + (" (converged variant)" if converged else ""),
                    config={"model": label, "fp_bits": mcfg.fp_bits,
                            "fp_radius": mcfg.fp_radius, "n_jobs": N_JOBS,
                            "params": dict(LOGREG_CONVERGED if converged
                                           else LOGREG_AS_PUBLISHED if which == "logreg"
                                           else LGBM_AS_PUBLISHED),
                            "data": dcfg.__dict__, "corpus_provenance": prov.get("achieved", {})},
                )
                man.row_counts = {"n_train": len(res.train_idx), "n_val": len(res.val_idx),
                                  "n_test": len(res.test_idx)}

                (pv, pt), info = fit_models(
                    which, x_tr, y_all[res.train_idx], [x_va, x_te], seed, converged
                )
                man.extra["fit_info"] = info

                # Temperature-scale on validation only, exactly as the fusion
                # model does, so the ECE comparison is not rigged by giving one
                # model a calibration step the other did not get. Because AP,
                # ROC-AUC, EF and precision@k are invariant to monotone score
                # transforms (asserted in belka.selftest), this changes only
                # the calibration metrics -- the ranking comparison below is
                # unaffected by whether we scale or not.
                from ..train import fit_temperature

                temps = fit_temperature(_logits(pv), y_all[res.val_idx])
                man.extra["temperatures"] = temps.tolist()
                # The optimiser clamps at 1e-2; landing on the floor means it
                # wanted unbounded sharpening, so the fitted ECE is not
                # trustworthy and the run says so rather than reporting it bare.
                hit_floor = [PROTEIN for PROTEIN, tv in zip(("BRD4", "HSA", "sEH"), temps)
                             if float(tv) <= 1.01e-2]
                man.extra["temperature_hit_floor"] = hit_floor
                probs = 1.0 / (1.0 + np.exp(-_logits(pt) / temps))

                row = evaluate(y_all[res.test_idx], probs,
                               MetricConfig(n_bootstrap=2_000), with_ci=True, strict=False)
                man.prevalence = {"micro": row["micro_prevalence"]}
                man.extra["test_metrics"] = {k: v for k, v in row.items()
                                             if not isinstance(v, list)}

                run_dir = REVISION2 / "runs" / "E6" / run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                np.save(run_dir / "test_probs.npy", probs)
                man.write(run_dir / "manifest.json")

                note = man.note
                caps = [n for n, d in info["per_target"].items() if d.get("hit_iteration_cap")]
                if caps:
                    note += (f"; CONTRADICTS-BASELINE-FAIRNESS: saga hit max_iter on "
                             f"{','.join(caps)} -- the published baseline did not converge")
                if hit_floor:
                    note += (f"; temperature hit the 1e-2 floor on {','.join(hit_floor)}: "
                             "treat ECE/MCE/Brier for those targets as unreliable "
                             "(ranking metrics are unaffected)")
                row.update(exp_id="E6", run_id=run_id, variant=label, split_id=sid,
                           seed=seed, note=note, corpus=cname, **man.row_counts)
                rows.append(row)
                per_seed.setdefault(f"{label}|{sid}", []).append(row["micro_AP"])
                probs_store[(label, sid, seed)] = (probs, np.asarray(res.test_idx))
                print(f"  -> {label} {sid} seed{seed}: AP={row['micro_AP']:.5f} "
                      f"lift={row['micro_AP_lift']:.2f}x "
                      f"CI=[{row['micro_AP_ci_lo']:.5f},{row['micro_AP_ci_hi']:.5f}] "
                      f"ECE={row['micro_ECE']:.4f}", flush=True)
                merge_csv(rows, RESULTS / "E6_classical_baselines.csv")

            del x_tr, x_va, x_te

    stat_rows = _compare_against_fusion(probs_store, y_all, cname, split_ids, seeds,
                                        per_seed, feats["am"], TrainConfig())
    save_csv(stat_rows, RESULTS / "E6_statistics.csv")
    return 0


def _load_from_disk(
    df, cname: str, split_ids: list[str], seeds: list[int],
    labels: list[str], y_all: np.ndarray,
) -> tuple[dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]], dict[str, list[float]]]:
    """Rebuild E6's prediction store from saved runs, skipping anything absent.

    E6's own predictions need no un-permutation: sklearn and LightGBM return
    rows in the order they were handed, which is ``test_idx`` order.
    """
    from ..metrics import _weighted_ap

    probs_store: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
    per_seed: dict[str, list[float]] = {}
    for seed in seeds:
        for sid in split_ids:
            te = split(df, seed, SplitConfig(split_id=sid)).test_idx
            for label in labels:
                fp = REVISION2 / "runs" / "E6" / f"{cname}_{sid}_seed{seed}_{label}" / "test_probs.npy"
                if not fp.exists():
                    continue
                probs = np.load(fp)
                probs_store[(label, sid, seed)] = (probs, te)
                per_seed.setdefault(f"{label}|{sid}", []).append(
                    _weighted_ap(y_all[te].reshape(-1), probs.reshape(-1))
                )
    return probs_store, per_seed


def _compare_against_fusion(
    probs_store: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]],
    y_all: np.ndarray,
    cname: str,
    split_ids: list[str],
    seeds: list[int],
    per_seed: dict[str, list[float]],
    am_memmap: np.ndarray,
    tcfg: Any,
) -> list[dict]:
    """Pair each classical model against E1's fusion model where both exist.

    The fusion probabilities are read from E1's run directories rather than
    retrained, so this costs nothing and compares the exact model the headline
    will cite.
    """
    stat_rows: list[dict] = []
    raw_p: list[float] = []
    raw_lbl: list[str] = []

    for sid in split_ids:
        for seed in seeds:
            fusion_dir = REVISION2 / "runs" / "E1" / f"{cname}_{sid}_seed{seed}"
            fp = fusion_dir / "test_probs.npy"
            if not fp.exists():
                continue
            # E1 and E6 build the split from the same df, config and seed, so
            # test_idx should be identical -- but a paired bootstrap on
            # misaligned rows would return a confident, meaningless delta, so
            # prove the alignment against E1's own saved labels instead of
            # trusting that the splitters agree.
            fusion_bucketed = np.load(fp)
            e1_labels = fusion_dir / "test_labels.npy"

            for (label, s2, sd2), (clas, te_idx) in probs_store.items():
                if (s2, sd2) != (sid, seed):
                    continue
                if fusion_bucketed.shape != clas.shape:
                    stat_rows.append({"exp_id": "E6", "split_id": sid, "seed": seed,
                                      "comparison": f"fusion - {label}",
                                      "note": f"shape mismatch {fusion_bucketed.shape} vs "
                                              f"{clas.shape}; splits are not aligned, "
                                              "comparison skipped"})
                    continue

                # E1's predictions come out of a length-bucketed loader, so
                # they are permuted relative to test_idx. Undo that before
                # pairing; without it the bootstrap compares unrelated
                # molecules. See train.eval_row_order.
                lengths = np.asarray(am_memmap[te_idx].sum(axis=1)).astype(np.int32)
                perm = eval_row_order(lengths, tcfg.batch_size, tcfg.bucket_pool_batches)
                fusion = np.empty_like(fusion_bucketed)
                fusion[perm] = fusion_bucketed

                y = y_all[te_idx]
                if e1_labels.exists():
                    ref = np.load(e1_labels)
                    if ref.shape == y.shape:
                        un = np.empty_like(ref)
                        un[perm] = ref
                        ref = un
                    if ref.shape != y.shape or not np.array_equal(ref, y):
                        stat_rows.append({
                            "exp_id": "E6", "split_id": sid, "seed": seed,
                            "comparison": f"fusion - {label}",
                            "note": "ALIGNMENT FAILURE: E6's test labels differ from E1's "
                                    "saved test_labels.npy, so the two runs did not evaluate "
                                    "the same molecules. Paired test refused.",
                        })
                        print(f"  [ALIGNMENT FAILURE] {sid} seed{seed}: refusing paired test")
                        continue
                pb = paired_bootstrap(y, fusion, clas, n_boot=2_000, seed=seed)
                stat_rows.append({
                    "exp_id": "E6", "split_id": sid, "seed": seed,
                    "comparison": f"fusion - {label}", "n_test_molecules": int(len(te_idx)),
                    **pb,
                    "note": "paired bootstrap over test molecules; positive delta favours "
                            "the fusion model. Fusion probabilities read from E1.",
                })
                print(f"  {sid} seed{seed}: fusion - {label} = {pb['delta']:+.5f} "
                      f"CI=[{pb['ci_lo']:+.5f},{pb['ci_hi']:+.5f}] -> {pb['verdict']}")

    # Across-seed Wilcoxon, fusion vs each baseline, Holm-corrected as a family.
    for sid in split_ids:
        fusion_aps = []
        for seed in seeds:
            m = REVISION2 / "runs" / "E1" / f"{cname}_{sid}_seed{seed}" / "manifest.json"
            if m.exists():
                import json

                d = json.loads(m.read_text(encoding="utf-8"))
                ap = d.get("extra", {}).get("test_metrics", {}).get("micro_AP")
                if ap is not None:
                    fusion_aps.append(float(ap))
        for key, aps in per_seed.items():
            label, s2 = key.split("|")
            if s2 != sid or len(aps) != len(fusion_aps) or not fusion_aps:
                continue
            w = wilcoxon_across_seeds(fusion_aps, aps)
            stat_rows.append({"exp_id": "E6", "split_id": sid,
                              "comparison": f"fusion - {label} (across seeds)", **w,
                              "note": "Wilcoxon signed-rank on per-seed micro-AP"})
            if not np.isnan(w.get("p_value", np.nan)):
                raw_p.append(w["p_value"])
                raw_lbl.append(f"{sid}:fusion-{label}")

    if raw_p:
        for h in holm_bonferroni(raw_p, raw_lbl):
            stat_rows.append({"exp_id": "E6", "comparison": h["label"],
                              **{k: v for k, v in h.items() if k != "label"},
                              "note": "Holm-Bonferroni across the fusion-vs-baseline family"})
    return stat_rows


if __name__ == "__main__":
    raise SystemExit(main())
