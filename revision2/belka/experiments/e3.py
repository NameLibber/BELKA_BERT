"""E3 -- report performance at the real screening rate, not an enriched one.

**The claim this experiment settles.** The submitted paper leads on micro-AP
0.9722, measured on a corpus that is 93.8% binders. AP is not comparable
across prevalence regimes -- it is bounded below by the positive rate, which is
the AP a random ranker achieves -- so 0.9722 at prevalence 0.3292 is a **2.95x
lift over chance**, while 0.78 at prevalence 0.035 is a **22.3x lift**. The
number that looks four times worse is seven times stronger. A reviewer can do
that division in one line, and the rejection says one did.

**Why this needs no GPU.** Only the *test set's* prevalence varies; the model
is fixed. So E3 re-evaluates predictions already on disk against subsampled
test sets, exactly as the brief requires ("train-set rebalancing is allowed and
should be held constant; only the test set's prevalence varies"). Conflating
the two is what produced the original error, so the two are kept visibly
separate here: every row records ``train_prevalence_held_at`` alongside the
test regime it reports.

**How a regime is constructed.** The proxy corpus is built at ~10% molecule
level positives, so the existing test set *is* ``P-enriched``. Lower regimes
are reached by subsampling *positive molecules* and keeping every negative,
which lowers prevalence without inventing molecules the corpus does not
contain. Negatives are never discarded, so the ranking task gets harder in the
way a real screen is harder: the same haystack, fewer needles.

Subsampling is a random draw, so each regime is evaluated over several draws
and the spread is reported. A single draw at 1.5% prevalence would put a few
hundred positives in the test set and its AP would be mostly luck.

Outputs ``results/E3_prevalence.csv``, ``results/E3_corpus_provenance.json``
and ``figures/E3_prevalence_vs_metrics.png``.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from ..config import (
    ENRICHED_94_CORPUS,
    REVISION2,
    TRUE_RATES,
    MetricConfig,
    ModelConfig,
    SplitConfig,
)
from ..metrics import evaluate
from ..progress import progress_bar
from ..splits import split
from .common import RESULTS, base_parser, corpus_of, get_corpus, get_features, save_csv, seeds_of

# Target MOLECULE-level positive rates. The micro (molecule, target) pair
# prevalence lands near a third of these, since a positive molecule binds
# roughly one of three targets.
REGIMES: dict[str, float | None] = {
    "P-enriched": None,                              # as built, ~10%: the status quo
    "P-mid": 0.02,                                   # to show the trend
    "P-natural": TRUE_RATES["molecule_pos_rate"],    # measured, 1.534%
}

N_DRAWS = 5          # subsampling draws per regime
MIN_POSITIVES = 200  # below this a regime's AP is noise; reported but flagged


def _regime_indices(
    y: np.ndarray, test_idx: np.ndarray, target_rate: float | None, rng: np.random.Generator
) -> tuple[np.ndarray, dict]:
    """Molecule positions within ``test_idx`` that realise ``target_rate``.

    Returns positions into ``test_idx`` (not dataset rows), so the caller can
    index predictions and labels with the same array.
    """
    pos_mask = y[test_idx].any(axis=1)
    pos = np.flatnonzero(pos_mask)
    neg = np.flatnonzero(~pos_mask)
    if target_rate is None:
        keep = np.arange(len(test_idx))
        return keep, {"n_pos_kept": int(len(pos)), "n_pos_available": int(len(pos)),
                      "n_neg_kept": int(len(neg)), "subsampled": False}

    # rate = n_pos / (n_pos + n_neg)  ->  n_pos = rate * n_neg / (1 - rate)
    want_pos = int(round(target_rate * len(neg) / (1.0 - target_rate)))
    want_pos = min(want_pos, len(pos))
    keep_pos = rng.choice(pos, size=want_pos, replace=False) if want_pos < len(pos) else pos
    keep = np.sort(np.concatenate([keep_pos, neg]))
    return keep, {"n_pos_kept": int(want_pos), "n_pos_available": int(len(pos)),
                  "n_neg_kept": int(len(neg)), "subsampled": True}


def _load_full_probs(cname: str, sid: str, seed: int, test_idx: np.ndarray, feats: dict):
    """The FULL model's S3 predictions, from E4 if present else E2.

    Both experiments trained the same FULL configuration on the same rung, so
    either is a valid source; E4's are preferred because they carry the DAPT
    encoder E2's runs lacked.
    """
    from ..order import load_emission_order, to_dataset_order
    from ..config import TrainConfig

    tcfg = TrainConfig()
    lengths = np.asarray(feats["am"][test_idx].sum(axis=1)).astype(np.int32)
    for exp, rid in (("E4", f"{cname}_{sid}_FULL_seed{seed}"),
                     ("E2", f"{cname}_{sid}_seed{seed}")):
        d = REVISION2 / "runs" / exp / rid
        fp = d / "test_probs.npy"
        if not fp.exists():
            continue
        probs = np.load(fp)
        if tcfg.length_bucketing:
            perm, prov = load_emission_order(d, lengths, tcfg.batch_size,
                                             tcfg.bucket_pool_batches)
            probs = to_dataset_order(probs, perm)
        else:
            prov = "not bucketed"
        lab = d / "test_labels.npy"
        if lab.exists():
            ref = np.load(lab)
            if tcfg.length_bucketing:
                ref = to_dataset_order(ref, perm)
            want = feats["y"][test_idx]
            if ref.shape != want.shape or not np.array_equal(ref, want):
                raise RuntimeError(
                    f"{exp}/{rid}: saved labels disagree with the split; refusing "
                    "to report prevalence regimes from misaligned rows"
                )
        return probs, exp, prov
    return None, None, None


def main(argv: list[str] | None = None) -> int:
    p = base_parser("E3: performance at the real screening rate")
    p.add_argument("--split", default="S3", choices=("S0", "S1", "S2", "S3", "S4"),
                   help="split regime to hold fixed (default S3, the E2 winner)")
    p.add_argument("--draws", type=int, default=N_DRAWS,
                   help="subsampling draws per regime")
    args = p.parse_args(argv)

    seeds = seeds_of(args)
    sid = args.split
    dcfg, cname = corpus_of(args)
    mcfg = ModelConfig()
    df, prov = get_corpus(dcfg, cname, rebuild=args.rebuild)
    feats = get_features(df, cname, mcfg, rebuild=args.rebuild)
    mcfg_metrics = MetricConfig(n_bootstrap=2_000)

    rows: list[dict] = []
    n_done, total = 0, len(seeds) * len(REGIMES)
    missing: list[int] = []

    for seed in seeds:
        res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
        probs, src, order_prov = _load_full_probs(cname, sid, seed, res.test_idx, feats)
        if probs is None:
            missing.append(seed)
            n_done += len(REGIMES)
            continue
        y_test = feats["y"][res.test_idx]
        train_prev = float(feats["y"][res.train_idx].mean())

        for rname, rate in REGIMES.items():
            draws = []
            meta: dict = {}
            for d_i in range(args.draws if rate is not None else 1):
                rng = np.random.default_rng(10_000 * seed + d_i)
                keep, meta = _regime_indices(feats["y"], res.test_idx, rate, rng)
                yk, pk = y_test[keep], probs[keep]
                # strict=False: a regime can legitimately sit near its own
                # prevalence floor, and that is the finding, not a broken run.
                m = evaluate(yk, pk, mcfg_metrics, with_ci=False, strict=False)
                draws.append(m)
            agg = {k: float(np.mean([d[k] for d in draws]))
                   for k in draws[0] if isinstance(draws[0][k], (int, float))}
            spread = {f"{k}_sd_over_draws": float(np.std([d[k] for d in draws], ddof=1))
                      for k in ("micro_AP", "micro_AP_lift", "micro_ROC_AUC", "micro_EF@1%")
                      if k in draws[0] and len(draws) > 1}
            flag = ("FEWER THAN %d POSITIVES: this row is noise-dominated"
                    % MIN_POSITIVES) if agg.get("micro_n_pos", 0) < MIN_POSITIVES else ""
            rows.append({
                "exp_id": "E3", "split_id": sid, "seed": seed, "regime": rname,
                "target_molecule_pos_rate": rate if rate is not None else "as-built",
                "n_draws": len(draws), **meta, **agg, **spread,
                "train_prevalence_held_at": train_prev,
                "predictions_from": src, "order_provenance": order_prov,
                "warning": flag,
                "note": "test-set prevalence varies; TRAIN set is identical across "
                        "regimes (same run, same weights). AP_lift and EF@1% are the "
                        "cross-regime comparable quantities; raw AP is NOT.",
            })
            n_done += 1
            print(progress_bar(n_done, total, f"E3 {rname} seed={seed}"), flush=True)

    if missing:
        print(f"[warn] no FULL predictions on {sid} for seed(s) {missing}; "
              f"run e4 or e2 for those seeds first.", flush=True)
    if not rows:
        raise SystemExit(f"no FULL predictions found on {sid}; nothing to report")

    # What the submitted headline actually means, so it is on the record
    # before a reviewer computes it. This is item 5 of the E3 spec.
    enriched = {
        "submitted_AP_micro": ENRICHED_94_CORPUS["submitted_AP_micro"],
        "corpus_micro_pair_prevalence": ENRICHED_94_CORPUS["micro_pair_prevalence"],
        "implied_AP_lift": ENRICHED_94_CORPUS["implied_AP_lift"],
        "corpus_molecule_pos_rate": ENRICHED_94_CORPUS["molecule_pos_rate"],
        "n_molecules": ENRICHED_94_CORPUS["n_molecules"],
        "interpretation":
            f"The submitted headline {ENRICHED_94_CORPUS['submitted_AP_micro']} was measured "
            f"on a {ENRICHED_94_CORPUS['molecule_pos_rate']:.1%}-binder corpus whose micro "
            f"prevalence is {ENRICHED_94_CORPUS['micro_pair_prevalence']:.4f}. Its lift over "
            f"a random ranker is therefore {ENRICHED_94_CORPUS['implied_AP_lift']:.2f}x. "
            "A revision-2 run at honest prevalence reaches ~22x. Raw AP is not comparable "
            "across prevalence regimes and must never be reported without its baseline.",
    }
    rows.append({
        "exp_id": "E3", "regime": "SUBMITTED-ENRICHED-94 (reference, not re-run)",
        "micro_AP": enriched["submitted_AP_micro"],
        "micro_prevalence": enriched["corpus_micro_pair_prevalence"],
        "micro_AP_lift": enriched["implied_AP_lift"],
        "note": enriched["interpretation"],
        "warning": "CONTRADICTS-HEADLINE-FRAMING: 2.95x lift, not a strong result",
    })

    save_csv(rows, RESULTS / "E3_prevalence.csv")
    (RESULTS / "E3_corpus_provenance.json").write_text(
        json.dumps({"corpus": cname, "split_regime": sid, "data_config": dcfg.__dict__,
                    "corpus_provenance": prov, "regimes": {k: v for k, v in REGIMES.items()},
                    "true_rates": TRUE_RATES, "submitted_headline": enriched,
                    "construction":
                        "Only the TEST set's prevalence varies. Lower regimes keep every "
                        "negative molecule and subsample positives, averaged over "
                        f"{args.draws} draws. The train set is byte-identical across "
                        "regimes because all regimes re-score ONE trained model."},
                   indent=2, default=str), encoding="utf-8")

    _report(rows, sid)
    _figure(rows, RESULTS / "figures" / "E3_prevalence_vs_metrics.png")
    return 0


def _report(rows: list[dict], sid: str) -> None:
    print("\n" + "=" * 86)
    print(f"  E3 on {sid}: the same model scored at three test-set prevalences")
    print("=" * 86)
    print(f"  {'regime':<14}{'micro_prev':>11}{'micro_AP':>10}{'AP_lift':>9}"
          f"{'ROC_AUC':>9}{'EF@1%':>8}{'n_pos':>8}")
    for r in rows:
        if "micro_prevalence" not in r or r.get("seed") is None:
            continue
        print(f"  {r['regime']:<14}{r['micro_prevalence']:>11.5f}{r['micro_AP']:>10.5f}"
              f"{r['micro_AP_lift']:>9.2f}{r.get('micro_ROC_AUC', float('nan')):>9.4f}"
              f"{r.get('micro_EF@1%', float('nan')):>8.2f}{int(r.get('micro_n_pos', 0)):>8}")
        if r.get("warning"):
            print(f"      ! {r['warning']}")
    print("-" * 86)
    print("  AP falls with prevalence by construction. If AP_lift and ROC_AUC hold "
          "roughly\n  steady, performance is real; if they collapse too, the model "
          "needs the enriched\n  balance and we must say so.")
    print("=" * 86 + "\n")


def _figure(rows: list[dict], path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[figure] skipped ({exc})")
        return
    pts = [r for r in rows if r.get("seed") is not None and "micro_prevalence" in r]
    if not pts:
        return
    by_regime: dict[str, list[dict]] = {}
    for r in pts:
        by_regime.setdefault(r["regime"], []).append(r)
    names = sorted(by_regime, key=lambda k: np.mean([r["micro_prevalence"] for r in by_regime[k]]))
    x = [np.mean([r["micro_prevalence"] for r in by_regime[n]]) for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, key, label in zip(
        axes,
        ("micro_AP", "micro_AP_lift", "micro_ROC_AUC"),
        ("micro-AP (NOT comparable across regimes)",
         "AP lift over random (comparable)",
         "ROC-AUC (prevalence-invariant)"),
    ):
        ys = [np.mean([r.get(key, np.nan) for r in by_regime[n]]) for n in names]
        es = [np.std([r.get(key, np.nan) for r in by_regime[n]], ddof=1)
              if len(by_regime[n]) > 1 else 0.0 for n in names]
        ax.errorbar(x, ys, yerr=es, marker="o", capsize=3)
        if key == "micro_AP":
            ax.plot(x, x, ls="--", color="grey", label="random ranker")
            ax.legend(fontsize=7)
        ax.set_xscale("log")
        ax.set_xlabel("test micro prevalence")
        ax.set_title(label, fontsize=8)
        for xi, yi, n in zip(x, ys, names):
            ax.annotate(n, (xi, yi), fontsize=6, xytext=(0, 6), textcoords="offset points")
    fig.suptitle("E3: one fixed model, three test-set prevalences", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[figure] {path}")


if __name__ == "__main__":
    sys.exit(main())
