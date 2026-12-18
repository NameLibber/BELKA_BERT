"""E7 -- does the building-block branch learn anything of its own?

**Why this must run before E4's headline goes into print.** E4 finds the BB
branch worth -0.001 AP on S3: nothing. But "contributes nothing" and "is wired
wrong" produce the identical measurement, and only one of them is a finding.
E7 separates them, and it is the experiment that decides whether the BB branch
survives in the paper as an interpretability contribution or is withdrawn.

Four parts, in increasing cost:

1.  **Standalone content** (free, reads E4). ``BB_only``'s margin over
    prevalence is the branch's own information content.
2.  **Unseen-BB behaviour** (free, CPU). On S3/S4 a held-out building block has
    no trained embedding and resolves to ``[UNK]``. This is a
    deployment-critical limitation the paper never mentions: a branch that
    cannot represent a new building block is of limited use for *library
    design*, which is the paper's stated application. Measured, not asserted.
3.  **ID-permutation control** (5 GPU runs). Shuffle the id<->structure map and
    retrain. If AP is unchanged, the branch carries nothing -- the embeddings
    were never reading structure, only soaking up capacity. This is the
    decisive arm.
4.  **BB-replacement analysis** (inference only, asked for by R1-4 by name).
    Swap one building block's id for another's in held-out molecules and
    measure the predicted-probability shift. Correlate that shift against
    (a) Tanimoto similarity between the two blocks and (b) their empirical
    binding-rate difference. High correlation with (b) and low with (a) is the
    defensible claim: the branch learned assay signal beyond structure. The
    reverse, or neither, means it learned a lookup table.

The paper reports a BB-lift Spearman of 0.987-0.997 and concludes the model
"internalizes pharmacophore contributions". That correlation is computed
between two quantities both derived from the same training labels, so it can be
high even when the branch is inert -- which is why part 3 exists and why the
Spearman is recomputed here under full, BB_only and permuted conditions side by
side.

Outputs ``results/E7_bb_attribution.csv``,
``results/E7_replacement_analysis.csv``, ``figures/E7_lift_comparison.png``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .. import BB_COLS, PROTEINS
from ..config import (
    REVISION2,
    ExpConfig,
    MetricConfig,
    ModelConfig,
    SplitConfig,
    TrainConfig,
)
from ..metrics import _weighted_ap, evaluate
from ..progress import progress_bar
from ..splits import split
from ..stats import paired_bootstrap, wilcoxon_across_seeds
from .common import (
    RESULTS,
    base_parser,
    corpus_of,
    get_corpus,
    get_features,
    merge_csv,
    project_cost,
    save_csv,
    seeds_of,
)

N_REPLACEMENT_MOLECULES = 2_000   # sampled from the test set
N_REPLACEMENT_PAIRS = 40          # candidate substitute blocks per position


# ---------------------------------------------------------------- part 2 ----
def unseen_bb_cost(df, feats: dict, seeds: list[int], cname: str) -> list[dict]:
    """How much of each rung's test set has no trained BB embedding, and what
    that costs.

    Pure bookkeeping over the vocabulary: no model needed. The point is to put
    a number on a limitation the paper states nowhere.
    """
    from ..featurize import build_bb_vocab

    rows = []
    for sid in ("S0", "S1", "S2", "S3", "S4"):
        for seed in seeds:
            res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
            vocab = build_bb_vocab(df, res.train_idx)
            te = df.iloc[res.test_idx]
            per_pos, unk_counts = {}, np.zeros(len(te), dtype=np.int8)
            for k, col in enumerate(BB_COLS):
                vals = te[col].to_numpy()
                is_unk = np.fromiter((v not in vocab for v in vals), bool, len(te))
                per_pos[f"frac_unk_bb{k + 1}"] = float(is_unk.mean())
                unk_counts += is_unk
            rows.append({
                "exp_id": "E7", "analysis": "unseen_bb_coverage",
                "split_id": sid, "seed": seed,
                "vocab_size_train_only": len(vocab),
                **per_pos,
                "frac_test_ge1_unk": float((unk_counts >= 1).mean()),
                "frac_test_all3_unk": float((unk_counts == 3).mean()),
                "mean_unk_per_molecule": float(unk_counts.mean()),
                "oov_mechanism": "[UNK] id 1, a single learned embedding shared by "
                                 "every unseen building block",
                "note": "LIMITATION: on these rows the BB branch contributes one "
                        "constant vector per unseen position, so it cannot "
                        "distinguish new building blocks at all. The paper's stated "
                        "application is library design, which is exactly this case.",
            })
    return rows


# ---------------------------------------------------------------- part 1 ----
def standalone_content(feats: dict, df, seeds: list[int], cname: str,
                       sid: str) -> list[dict]:
    """BB_only and FULL on the same rung, read from E4's saved predictions."""
    from .e4 import _load_probs

    rows = []
    for seed in seeds:
        res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
        y = feats["y"][res.test_idx]
        prev = float(y.mean())
        got = {v: _load_probs(cname, sid, v, seed, res.test_idx, feats)
               for v in ("FULL", "BB_only", "ECFP_only")}
        for v, g in got.items():
            if g is None:
                continue
            ap = _weighted_ap(y.reshape(-1), g[0].reshape(-1))
            rows.append({
                "exp_id": "E7", "analysis": "standalone_content",
                "split_id": sid, "seed": seed, "variant": v,
                "micro_AP": ap, "micro_prevalence": prev,
                "micro_AP_lift": ap / prev if prev else float("nan"),
                "order_provenance": g[1],
                "note": "BB_only's margin over prevalence is the branch's own "
                        "information content, independent of the other branches.",
            })
    return rows


# ---------------------------------------------------------------- part 4 ----
def replacement_analysis(df, feats: dict, cname: str, sid: str, seed: int,
                         n_mol: int = N_REPLACEMENT_MOLECULES,
                         n_pairs: int = N_REPLACEMENT_PAIRS) -> list[dict]:
    """Swap one BB id for another and measure the probability shift.

    Inference only, on the trained FULL checkpoint. For each sampled test
    molecule we replace the building block at one position with a different
    block from the training vocabulary, re-score, and record |delta p| against
    two explanations: structural similarity (Tanimoto) and empirical binding
    behaviour (training binding-rate difference).

    A branch that memorised a lookup table shows shift correlated with neither.
    A branch that merely re-encodes structure shows shift correlated with
    Tanimoto. A branch carrying assay signal shows shift correlated with the
    binding-rate difference and not with Tanimoto -- that is the only version
    of the paper's claim that survives contact with this test.
    """
    import torch
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    from ..featurize import build_bb_vocab, encode_bb_ids
    from ..models import build_model

    RDLogger.DisableLog("rdApp.*")

    run_dir = REVISION2 / "runs" / "E4" / f"{cname}_{sid}_FULL_seed{seed}"
    ckpt = run_dir / "best.pt"
    if not ckpt.exists():
        ckpt = run_dir / "last.pt"
    if not ckpt.exists():
        print(f"[e7] no FULL checkpoint for {sid} seed{seed}; skipping replacement")
        return []

    res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
    vocab = build_bb_vocab(df, res.train_idx)
    bb_ids = encode_bb_ids(df, vocab)

    dapt = _dapt_path()
    model, mcfg, _src = build_model("FULL", ModelConfig(), len(vocab), dapt)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()

    # Empirical per-block binding rate, from TRAINING rows only: using test
    # rows would leak the thing we are trying to predict.
    train = df.iloc[res.train_idx]
    rate: dict[str, float] = {}
    for col in BB_COLS:
        grp = train.groupby(col)[list(PROTEINS)].mean().mean(axis=1)
        for bb, r in grp.items():
            rate.setdefault(bb, float(r))

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fp_of(smiles: str):
        m = Chem.MolFromSmiles(smiles)
        return gen.GetFingerprint(m) if m is not None else None

    rng = np.random.default_rng(seed)
    sample = rng.choice(res.test_idx, size=min(n_mol, len(res.test_idx)), replace=False)
    known = [bb for bb in vocab if bb not in ("[PAD]", "[UNK]")]
    rows: list[dict] = []

    def score(ids_block: np.ndarray, rows_idx: np.ndarray) -> np.ndarray:
        out = []
        with torch.no_grad():
            for s in range(0, len(rows_idx), 256):
                sl = rows_idx[s : s + 256]
                # Keyword names and the return shape both come straight from
                # BelkaHybrid.forward: the kwargs are ``fp_bits``/``bb_ids``
                # (not ``fp``/``bb``), and it returns ``(logits, fused)``, so
                # the tuple must be unpacked before any sigmoid. Getting
                # either wrong raises rather than silently mis-scoring, which
                # is the one mercy here -- it cost a 2-hour E7 run at the end
                # of the GPU arm, not a wrong number in a table.
                batch = {
                    "input_ids": torch.as_tensor(feats["ids"][sl]).long().to(dev),
                    "attention_mask": torch.as_tensor(feats["am"][sl]).long().to(dev),
                    # feats["fp"] holds ECFP4 bit-PACKED: 2048 bits as 256
                    # uint8 per row (featurize.py:75 does the packbits), while
                    # fp_proj expects 2048 floats. train.py:72 unpacks in its
                    # collate; this path owes the same. Skipping it fails the
                    # matmul with 256 vs 2048 rather than mis-scoring, which
                    # is again the only mercy -- it cost the second attempt at
                    # part 4, not a wrong number in a table.
                    "fp_bits": torch.as_tensor(
                        np.unpackbits(
                            np.asarray(feats["fp"][sl], dtype=np.uint8), axis=1
                        ).astype(np.float32)
                    ).to(dev),
                    "bb_ids": torch.as_tensor(ids_block[s : s + 256]).long().to(dev),
                }
                logits, _fused = model(**batch)
                out.append(torch.sigmoid(logits).float().cpu().numpy())
        return np.concatenate(out)

    base = score(bb_ids[sample], sample)

    for pos in range(3):
        subs = rng.choice(known, size=min(n_pairs, len(known)), replace=False)
        for sub in subs:
            orig = df.iloc[sample][BB_COLS[pos]].to_numpy()
            keep = orig != sub
            if keep.sum() < 50:
                continue
            idx = sample[keep]
            swapped = bb_ids[idx].copy()
            swapped[:, pos] = vocab[sub]
            new = score(swapped, idx)
            shift = float(np.abs(new - base[keep]).mean())

            # Explanatory variables, averaged over the molecules swapped.
            fp_sub = fp_of(sub)
            tani, rate_gap = [], []
            for o in np.unique(orig[keep]):
                fo = fp_of(o)
                if fp_sub is not None and fo is not None:
                    tani.append(DataStructs.TanimotoSimilarity(fp_sub, fo))
                if o in rate and sub in rate:
                    rate_gap.append(abs(rate[sub] - rate[o]))
            rows.append({
                "exp_id": "E7", "analysis": "bb_replacement",
                "split_id": sid, "seed": seed, "position": pos + 1,
                "substitute_bb": sub, "n_molecules": int(keep.sum()),
                "mean_abs_prob_shift": shift,
                "mean_tanimoto_to_originals": float(np.mean(tani)) if tani else float("nan"),
                "mean_binding_rate_gap": float(np.mean(rate_gap)) if rate_gap else float("nan"),
                "substitute_binding_rate": rate.get(sub, float("nan")),
                "note": "shift vs Tanimoto = re-encodes structure; shift vs "
                        "binding-rate gap = carries assay signal; neither = lookup table",
            })
        print(progress_bar(pos + 1, 3, f"E7 replacement pos{pos + 1}"), flush=True)
    return rows


def _dapt_path() -> str | None:
    from ..dapt import DaptConfig, is_built, path_for

    cfg = DaptConfig()
    return str(path_for(cfg)) if is_built(cfg) else None


def correlate_replacement(rows: list[dict]) -> list[dict]:
    """Spearman of probability shift against each explanation."""
    from scipy.stats import spearmanr

    out = []
    d = pd.DataFrame([r for r in rows if r.get("analysis") == "bb_replacement"])
    if d.empty:
        return out
    for key, meaning in (("mean_tanimoto_to_originals",
                          "structural similarity -- a branch that merely re-encodes structure"),
                         ("mean_binding_rate_gap",
                          "empirical binding behaviour -- a branch carrying assay signal")):
        sub = d[["mean_abs_prob_shift", key]].dropna()
        if len(sub) < 10:
            continue
        rho, p = spearmanr(sub["mean_abs_prob_shift"], sub[key])
        out.append({
            "exp_id": "E7", "analysis": "replacement_correlation",
            "explanation": key, "spearman_rho": float(rho), "p_value": float(p),
            "n": int(len(sub)), "meaning": meaning,
            "note": "Tanimoto is expected NEGATIVELY correlated with shift "
                    "(similar blocks -> small shift); the binding-rate gap is "
                    "expected POSITIVELY correlated if the branch learned assay signal.",
        })
    return out


# The two reference variants the permutation control is run against. FULL
# alone cannot answer the question: there the ECFP4 branch already carries the
# structure, so a null result is equally consistent with "BB ids carry no
# signal" and "BB ids are redundant given ECFP4". BB_only isolates the branch,
# and it trains in ~3 minutes, so the decisive control is nearly free.
PERMUTED_ARMS: tuple[tuple[str, str], ...] = (
    ("FULL", "BBpermuted"),
    ("BB_only", "BBonlyPermuted"),
)



# ---------------------------------------------------------------- part 5 ----
# Variants whose BB ids are permuted AT TEST TIME, against their own E4
# checkpoint. No training: the model is fixed and only its input changes.
INFERENCE_PERMUTED: tuple[str, ...] = ("FULL", "BB_only")


def inference_permutation(df, feats: dict, cname: str, sid: str,
                          seeds: list[int], n_boot: int = 2_000) -> list[dict]:
    """Permute the BB id<->structure map at TEST TIME only.

    Why this exists, and why part 3 does not answer the question.

    Part 3 retrains with a permuted vocabulary. That permutation is applied
    consistently to train, val and test, so it is a pure relabelling of the
    rows of a randomly-initialised, learned embedding table. The model class
    is exactly invariant under it: training on permuted ids learns the same
    function with the table's rows moved, position information is discarded
    anyway (``bb_emb(bb_ids).mean(1)``), the set of vocabulary keys is
    unchanged so unseen blocks still route to ``[UNK]``, and the data order is
    set by SMILES token length, which the ids do not touch. Part 3 therefore
    CANNOT fail for any model, and its null result is not evidence about
    signal -- it is a (useful) check that no accidental id-dependence crept
    into the implementation. Both of its arms, FULL and BB_only, are vacuous
    for the same reason. Reading its null as "the branch carries nothing
    identity-dependent" was wrong, and that reading is retracted here.

    This control holds the trained model fixed and permutes the ids it is
    SHOWN at inference. The embedding learned for block X is then applied to
    molecules that actually contain block Y. Nothing can relabel its way out
    of that:

      * AP collapses  -> the branch's per-id knowledge is load-bearing.
      * AP unchanged   -> the branch's output does not depend on WHICH block
                          it is told it has, which for BB_only (where there is
                          no other input) means the branch contributes
                          capacity and a prior, not block identity.

    Run on FULL and on BB_only, because FULL alone cannot separate "carries no
    signal" from "redundant given ECFP4".
    """
    import torch

    from ..featurize import build_bb_vocab, encode_bb_ids
    from ..models import build_model
    from ..stats import (ap_bootstrap_draws, pooled_paired_bootstrap,
                         wilcoxon_across_seeds)

    dapt = _dapt_path()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict] = []
    per_variant: dict[str, dict] = {}

    for variant in INFERENCE_PERMUTED:
        draws_real: list[np.ndarray] = []
        draws_perm: list[np.ndarray] = []
        obs_real: list[float] = []
        obs_perm: list[float] = []
        used: list[int] = []
        for seed in seeds:
            run_dir = REVISION2 / "runs" / "E4" / f"{cname}_{sid}_{variant}_seed{seed}"
            ckpt = run_dir / "best.pt"
            if not ckpt.exists():
                ckpt = run_dir / "last.pt"
            if not ckpt.exists():
                print(f"[e7 part 5] no {variant} checkpoint for seed {seed}; skipping",
                      flush=True)
                continue

            res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
            vocab = build_bb_vocab(df, res.train_idx)
            real = encode_bb_ids(df, vocab)
            perm = encode_bb_ids(df, vocab, permute=True, seed=seed)

            model, _mcfg, _src = build_model(variant, ModelConfig(), len(vocab), dapt)
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            model.to(dev).eval()

            test_idx = res.test_idx
            y = df.iloc[test_idx][list(PROTEINS)].to_numpy().astype(np.float32)

            def run(ids: np.ndarray) -> np.ndarray:
                out = []
                with torch.no_grad():
                    for s in range(0, len(test_idx), 256):
                        sl = test_idx[s:s + 256]
                        logits, _f = model(
                            input_ids=torch.as_tensor(feats["ids"][sl]).long().to(dev),
                            attention_mask=torch.as_tensor(feats["am"][sl]).long().to(dev),
                            # Packed 2048-bit ECFP4 -> 256 uint8/row on disk; the
                            # model wants 2048 floats, as train.py's collate does.
                            fp_bits=torch.as_tensor(np.unpackbits(
                                np.asarray(feats["fp"][sl], dtype=np.uint8), axis=1
                            ).astype(np.float32)).to(dev),
                            bb_ids=torch.as_tensor(ids[sl]).long().to(dev),
                        )
                        out.append(torch.sigmoid(logits).float().cpu().numpy())
                return np.concatenate(out)

            p_real, p_perm = run(real), run(perm)

            # How much of the test set the permutation can even touch. On S3
            # every test molecule has at least one [UNK] block, and an [UNK]
            # slot is unaffected by a permutation of the KNOWN ids, so this
            # fraction bounds the effect from above and has to be reported
            # beside it.
            r_t, p_t = real[test_idx], perm[test_idx]
            known = r_t > 1          # 0 is [PAD], 1 is [UNK]
            changed = (r_t != p_t) & known
            frac_slots_changed = float(changed.mean())
            frac_mol_any_change = float(changed.any(axis=1).mean())

            ap_r = float(evaluate(y, p_real, MetricConfig(n_bootstrap=0),
                                  with_ci=False, strict=False)["micro_AP"])
            ap_p = float(evaluate(y, p_perm, MetricConfig(n_bootstrap=0),
                                  with_ci=False, strict=False)["micro_AP"])
            # Same bootstrap seed for both arms: identical molecules AND an
            # identical model, so the pairing is as tight as it can be.
            draws_real.append(ap_bootstrap_draws(y, p_real, n_boot=n_boot, seed=seed))
            draws_perm.append(ap_bootstrap_draws(y, p_perm, n_boot=n_boot, seed=seed))
            obs_real.append(ap_r)
            obs_perm.append(ap_p)
            used.append(seed)

            prev = float(y.mean())
            rows.append({
                "exp_id": "E7", "analysis": "inference_permutation",
                "split_id": sid, "seed": seed, "variant": variant,
                "AP_real_ids": ap_r, "AP_permuted_ids": ap_p,
                "delta_AP": ap_r - ap_p,
                "micro_prevalence": prev,
                "AP_lift_real_ids": ap_r / prev if prev else float("nan"),
                "AP_lift_permuted_ids": ap_p / prev if prev else float("nan"),
                "mean_abs_prob_shift": float(np.abs(p_real - p_perm).mean()),
                "frac_bb_slots_permuted": frac_slots_changed,
                "frac_test_molecules_affected": frac_mol_any_change,
                "n_test": int(len(test_idx)),
                "checkpoint": str(ckpt.relative_to(REVISION2)),
                "note": "model FIXED, ids permuted at inference. delta_AP > 0 means the "
                        "branch's per-id knowledge is load-bearing. Unlike the retrained "
                        "control this cannot be undone by relabelling. Read beside "
                        "frac_bb_slots_permuted: [UNK] slots are untouched by a "
                        "permutation of the known ids.",
            })
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        if not used:
            continue
        deltas = [r - p for r, p in zip(obs_real, obs_perm)]
        pb = pooled_paired_bootstrap(draws_real, draws_perm, obs_real, obs_perm)
        w = wilcoxon_across_seeds(obs_real, obs_perm)
        n_fav = sum(1 for d in deltas if d > 0)
        per_variant[variant] = {"delta": pb["delta"], "n_fav": n_fav, "n": len(used)}
        rows.append({
            "exp_id": "E7", "analysis": "inference_permutation_verdict",
            "split_id": sid, "variant": variant,
            "seeds": ",".join(str(s) for s in used),
            "AP_real_ids": float(np.mean(obs_real)),
            "AP_permuted_ids": float(np.mean(obs_perm)),
            "per_seed_delta_AP": ";".join(f"{d:+.6f}" for d in deltas),
            "seeds_favouring_real_ids": n_fav,
            "direction_unanimous": bool(n_fav in (0, len(used))),
            # Both dicts carry a "p_value", and a bare **pb, **w lets the
            # Wilcoxon p silently overwrite the bootstrap p while the
            # CI-driven "verdict" column sits beside it -- a mislabelled
            # number is worse than a missing one. Pooled keys keep their
            # E4 spelling; the across-seed test is prefixed.
            **pb,
            **{f"wilcoxon_{k}": v for k, v in w.items() if k != "note"},
            "note": "dual standard: the branch's per-id knowledge counts as load-bearing "
                    "only where the pooled CI excludes zero AND every seed agrees. "
                    "mean_a=real ids, mean_b=permuted ids. This REPLACES the retrained "
                    "permutation control (analysis=permutation_verdict), which is "
                    "vacuous by construction -- see inference_permutation.__doc__.",
        })

    if len(per_variant) == 2:
        f, b = per_variant["FULL"], per_variant["BB_only"]
        rows.append({
            "exp_id": "E7", "analysis": "inference_permutation_reading",
            "split_id": sid,
            "FULL_delta_AP": f["delta"], "FULL_seeds_favouring_real": f["n_fav"],
            "BB_only_delta_AP": b["delta"], "BB_only_seeds_favouring_real": b["n_fav"],
            "note": "FULL isolates nothing (ECFP4 carries the structure), so only "
                    "BB_only decides whether the branch's per-id knowledge matters. "
                    "A large BB_only delta means the 12.25x standalone lift is "
                    "per-block binding frequency; a null means it is capacity plus a "
                    "prevalence prior, and the branch should not be claimed as a "
                    "source of chemical signal.",
        })
    return rows


# ---------------------------------------------------------------- part 3 ----
def main(argv: list[str] | None = None) -> int:
    p = base_parser("E7: is the BB branch carrying signal or capacity?")
    p.add_argument("--split", default="S3", choices=("S0", "S1", "S2", "S3", "S4"))
    p.add_argument("--stats-only", action="store_true",
                   help="CPU analyses plus statistics from saved predictions, no training")
    p.add_argument("--skip-replacement", action="store_true",
                   help="skip the inference-only BB-replacement analysis")
    p.add_argument("--skip-inference-permutation", action="store_true",
                   help="skip part 5, the test-time BB permutation control")
    args = p.parse_args(argv)

    seeds = seeds_of(args)
    sid = args.split
    dcfg, cname = corpus_of(args)
    mcfg = ModelConfig()
    df, _prov = get_corpus(dcfg, cname, rebuild=args.rebuild)
    feats = get_features(df, cname, mcfg, rebuild=args.rebuild)

    rows: list[dict] = []
    print("\n[e7 part 2] unseen-BB coverage across the ladder (CPU)", flush=True)
    rows += unseen_bb_cost(df, feats, seeds[:1], cname)  # vocab is seed-stable enough
    print("[e7 part 1] standalone content from E4 predictions", flush=True)
    rows += standalone_content(feats, df, seeds, cname, sid)

    # -- part 3: the permuted-id control, the only arm needing GPU ----------
    if not args.stats_only:
        res0 = split(df, seeds[0], SplitConfig(split_id=sid, seed=seeds[0]))
        project_cost([("E7 BB_permuted x seeds", len(seeds), len(res0.train_idx),
                       len(res0.val_idx), len(res0.test_idx))], confirm=args.confirm)

        from ..featurize import build_bb_vocab, encode_bb_ids
        from ..train import train_run

        dapt = _dapt_path()
        if dapt is None:
            print("[e7] WARNING: no DAPT checkpoint; the permuted arm will not be "
                  "comparable to E4's FULL arm. Build it with `python -m belka.dapt`.",
                  flush=True)
        n_done, total = 0, len(seeds) * len(PERMUTED_ARMS)
        for seed in seeds:
            res = None
            for variant, tag in PERMUTED_ARMS:
                rid = f"{cname}_{sid}_{tag}_seed{seed}"
                if (REVISION2 / "runs" / "E7" / rid / "manifest.json").exists():
                    n_done += 1
                    print(progress_bar(n_done, total,
                                       f"E7 skip {tag} seed={seed} (done)"), flush=True)
                    continue
                if res is None:
                    res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
                    vocab = build_bb_vocab(df, res.train_idx)
                    # The control: same vocabulary, same id distribution,
                    # structure<->id map shuffled. Everything else identical to
                    # the unpermuted arm it is compared against.
                    bb = encode_bb_ids(df, vocab, permute=True, seed=seed)
                exp = ExpConfig(
                    exp_id="E7", run_id=rid, variant=variant,
                    note=f"E7 BB id-permutation control on {variant}; corpus={cname}; "
                         f"rung={sid}; BB ids shuffled against structure, id "
                         "distribution preserved",
                    data=dcfg, split=SplitConfig(split_id=sid, seed=seed), model=mcfg,
                    train=TrainConfig(seed=seed), metrics=MetricConfig(n_bootstrap=2_000),
                )
                arrays = {**feats, "bb": bb, "train_idx": res.train_idx,
                          "val_idx": res.val_idx, "test_idx": res.test_idx}
                print(f"\n=== E7 {tag} ({variant}) seed={seed} on {sid} ===", flush=True)
                row = train_run(exp, arrays, res.meta, bb_vocab_size=len(vocab),
                                dapt_path=dapt)
                row.update(corpus=cname, control="bb_ids_permuted",
                           permuted_variant=variant)
                merge_csv([row], RESULTS / "E7_permuted_bb.csv")
                n_done += 1
                print(progress_bar(n_done, total, "E7"), flush=True)

    for variant, tag in PERMUTED_ARMS:
        rows += _permutation_verdict(df, feats, cname, sid, seeds, variant, tag)

    if not args.skip_inference_permutation:
        print("\n[e7 part 5] test-time BB permutation control (inference only)",
              flush=True)
        ip = inference_permutation(df, feats, cname, sid, seeds)
        if ip:
            save_csv(ip, RESULTS / "E7_inference_permutation.csv")
            rows += [r for r in ip if r["analysis"] != "inference_permutation"]

    if not args.skip_replacement:
        print("\n[e7 part 4] BB-replacement analysis (inference only)", flush=True)
        rep = replacement_analysis(df, feats, cname, sid, seeds[0])
        if rep:
            save_csv(rep + correlate_replacement(rep),
                     RESULTS / "E7_replacement_analysis.csv")
            rows += correlate_replacement(rep)

    save_csv(rows, RESULTS / "E7_bb_attribution.csv")
    _report(rows, sid)
    return 0


def _permutation_verdict(df, feats: dict, cname: str, sid: str, seeds: list[int],
                         variant: str = "FULL", tag: str = "BBpermuted") -> list[dict]:
    """``variant`` vs the same variant RETRAINED on permuted BB ids.

    RETRACTED AS EVIDENCE ABOUT SIGNAL. Read
    ``inference_permutation.__doc__`` first. The permutation is applied
    consistently to train, val and test, so it is a pure relabelling of the
    rows of a learned, randomly-initialised embedding table, and the model
    class is exactly invariant under it. This comparison therefore cannot fail
    for any model, on either reference variant: its null result measures seed
    noise, not the absence of signal. The original reasoning -- that BB_only
    isolates the branch and so a null there would be decisive -- holds only
    for a permutation the model cannot relabel its way out of, which means a
    test-time one. That is part 5.

    What it is still good for: an empirical check that no accidental
    id-dependence exists in the implementation (if these deltas were large,
    something would be wrong), and five extra seeds of each variant's
    performance. Kept, labelled, and not used for the claim.
    """
    from ..order import load_emission_order, to_dataset_order

    from .e4 import _load_probs

    rows, per = [], {"full": [], "perm": []}
    tcfg = TrainConfig()
    label = f"{variant} - {tag}"
    for seed in seeds:
        res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
        full = _load_probs(cname, sid, variant, seed, res.test_idx, feats)
        d = REVISION2 / "runs" / "E7" / f"{cname}_{sid}_{tag}_seed{seed}"
        fp = d / "test_probs.npy"
        if full is None or not fp.exists():
            continue
        lengths = np.asarray(feats["am"][res.test_idx].sum(axis=1)).astype(np.int32)
        perm_order, prov = load_emission_order(d, lengths, tcfg.batch_size,
                                               tcfg.bucket_pool_batches)
        pprobs = to_dataset_order(np.load(fp), perm_order)
        y = feats["y"][res.test_idx]
        per["full"].append(_weighted_ap(y.reshape(-1), full[0].reshape(-1)))
        per["perm"].append(_weighted_ap(y.reshape(-1), pprobs.reshape(-1)))
        pb = paired_bootstrap(y, full[0], pprobs, n_boot=2_000, seed=seed)
        rows.append({
            "exp_id": "E7", "analysis": "permutation_control",
            "reference_variant": variant,
            "split_id": sid, "seed": seed, "comparison": label, **pb,
            "order_provenance": "/".join(sorted({full[1], prov})),
            "note": "RETRACTED AS EVIDENCE ABOUT SIGNAL: the permutation is applied to train/val/test alike, so it is a pure relabelling of a learned embedding table and this comparison cannot fail for any model. Its null measures seed noise, not absent signal. Use analysis=inference_permutation_verdict (part 5), where the model is fixed and only the test-time ids are permuted. Retained as a check that no accidental id-dependence exists in the implementation.",
            "superseded_by": "inference_permutation_verdict",
        })
    if len(per["full"]) >= 2:
        w = wilcoxon_across_seeds(per["full"], per["perm"])
        rows.append({"exp_id": "E7", "analysis": "permutation_control",
                     "reference_variant": variant, "split_id": sid,
                     "comparison": f"{label} (across seeds)",
                     **w, "superseded_by": "inference_permutation_verdict",
                     "note": f"mean_a={variant}, mean_b=permuted ids. " + "RETRACTED AS EVIDENCE ABOUT SIGNAL: the permutation is applied to train/val/test alike, so it is a pure relabelling of a learned embedding table and this comparison cannot fail for any model. Its null measures seed noise, not absent signal. Use analysis=inference_permutation_verdict (part 5), where the model is fixed and only the test-time ids are permuted. Retained as a check that no accidental id-dependence exists in the implementation."})
    return rows


def _report(rows: list[dict], sid: str) -> None:
    print("\n" + "=" * 80)
    print(f"  E7 on {sid}: what the building-block branch actually does")
    print("=" * 80)
    st = [r for r in rows if r.get("analysis") == "standalone_content"]
    if st:
        d = pd.DataFrame(st).groupby("variant")[["micro_AP", "micro_AP_lift"]].mean()
        print("\n  standalone content (mean over seeds)")
        print(d.to_string(float_format=lambda x: f"{x:.5f}"))
    pc = [r for r in rows if r.get("analysis") == "permutation_control" and "verdict" in r]
    if pc:
        vs = [r["verdict"] for r in pc]
        print(f"\n  permutation control: {vs}")
        if all(v == "INDISTINGUISHABLE" for v in vs):
            print("  -> VERDICT: shuffling the id<->structure map changes nothing.")
            print("     The BB branch carries no structure-linked signal. Withdraw the")
            print("     performance claim; an interpretability claim needs part 4 to hold.")
        elif all(v == "SUPPORTED" for v in vs):
            print("  -> VERDICT: permuting ids HURTS, so the branch does read structure.")
    unk = [r for r in rows if r.get("analysis") == "unseen_bb_coverage"]
    if unk:
        print("\n  unseen-BB coverage (fraction of test molecules with >=1 [UNK] block)")
        for r in sorted(unk, key=lambda r: r["split_id"]):
            print(f"    {r['split_id']}  >=1 unk {r['frac_test_ge1_unk']:.4f}   "
                  f"all 3 unk {r['frac_test_all3_unk']:.4f}   "
                  f"vocab {r['vocab_size_train_only']}")
    cr = [r for r in rows if r.get("analysis") == "replacement_correlation"]
    for r in cr:
        print(f"\n  replacement shift vs {r['explanation']}: "
              f"rho={r['spearman_rho']:+.4f} p={r['p_value']:.2g} (n={r['n']})")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    sys.exit(main())
