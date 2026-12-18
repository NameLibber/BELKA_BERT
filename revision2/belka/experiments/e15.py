"""E15 -- audit every candidate grouping key on this corpus.

Section 3 of the manuscript claims that a grouped split can fail to bind, and
that the failure is invisible because the splitter behaves correctly and the
downstream "no overlap" claim comes out true by construction. This produces the
evidence for that claim as a table, over every key a practitioner on this
dataset might plausibly group on.

The key result is the ``bb_triplet`` row: it is the key the prior version of
this work grouped on, described in that manuscript as a leakage-safe
partitioning strategy, and it has one group per molecule.

Design notes:

* The molecule SMILES row is included deliberately, as a positive control for
  degeneracy: grouping on a per-row unique identifier is obviously vacuous, so
  a key whose numbers match it is obviously vacuous too. ``bb_triplet``
  matches it exactly.
* The individual building-block columns are included as the contrast. They are
  the keys that DO bind, and they are what the S3/S4 rungs group on, so the
  table shows the method working as well as failing.
* Murcko scaffold is included because it is this field's default answer to
  leakage and its behaviour on a DEL corpus is not obvious in advance.
"""
from __future__ import annotations

import json
import time

import pandas as pd

import numpy as np

from .. import BB_COLS, SMILES_COL
from ..config import ModelConfig, SplitConfig
from ..featurize import build_bb_vocab
from ..key_audit import audit_keys
from ..manifest import git_provenance, hardware, library_versions
from ..splits import murcko_scaffolds, split
from .common import (RESULTS, base_parser, corpus_of, get_corpus,
                     merge_csv_on, seeds_of)

E15_KEYS = ("analysis", "corpus", "key")
E15B_KEYS = ("analysis", "corpus", "split_id", "seed")


def structural_leak(df, mcfg, sids, seeds) -> list[dict]:
    """Does block-disjointness bind STRUCTURALLY, or only by identifier?

    S3 and S4 hold building blocks out by identity. Two distinct identifiers
    can carry the same chemistry, and when they do, a block "never seen in
    training" is structurally present in it anyway. The constraint then binds
    on the vocabulary and not on the molecule, which is the same class of
    failure as Section 3's degenerate key -- a guarantee that is satisfied as
    stated and does not mean what it is taken to mean.

    Reported per (split, seed): how many held-out blocks have an ECFP4-identical
    twin among the trained blocks, and what fraction of test molecules contain
    at least one such block.
    """
    from .e11 import block_fingerprints, nearest_trained_similarity

    blocks = sorted({s for c in BB_COLS for s in df[c].unique()})
    index = {s: i for i, s in enumerate(blocks)}
    fps, undefined = block_fingerprints(blocks, mcfg)
    cols = [df[c].to_numpy() for c in BB_COLS]
    ids = np.stack([np.fromiter((index[s] for s in c), np.int64, len(df))
                    for c in cols], axis=1)

    out: list[dict] = []
    for sid in sids:
        for seed in seeds:
            res = split(df, seed, SplitConfig(split_id=sid, seed=seed))
            vocab = build_bb_vocab(df, res.train_idx)
            trained = sorted({index[s] for s in vocab
                              if s in index and s not in ("[PAD]", "[UNK]")})
            held = sorted(set(range(len(blocks))) - set(trained) - undefined)
            if not held or not trained:
                continue
            sim = nearest_trained_similarity(fps[np.asarray(held)],
                                             fps[np.asarray(trained)])
            twin = np.asarray(held)[sim >= 1.0 - 1e-9]
            te = np.asarray(res.test_idx)
            has_twin = np.isin(ids[te], twin).any(axis=1)
            out.append({
                "exp_id": "E15", "analysis": "structural_block_leak",
                "corpus": "proxy500k", "split_id": sid, "seed": int(seed),
                "n_blocks_total": len(blocks), "n_blocks_trained": len(trained),
                "n_blocks_held_out": len(held),
                "n_held_with_identical_trained_twin": int(len(twin)),
                "frac_held_with_twin": float(len(twin) / len(held)),
                "n_test": int(len(te)),
                "n_test_molecules_with_twinned_block": int(has_twin.sum()),
                "frac_test_molecules_affected": float(has_twin.mean()),
                "max_sim_held_to_trained_median": float(np.median(sim)),
                "note": "Block-disjointness is imposed on building-block "
                        "IDENTITY. A held-out block whose ECFP4 is identical to "
                        "a trained block is structurally present in training "
                        "regardless, so the rung is slightly easier than its "
                        "description. Measured, not assumed; a residual leak "
                        "that is not measured is indistinguishable in a results "
                        "table from a model that generalises better.",
            })
    return out


def main(argv: list[str] | None = None) -> int:
    p = base_parser("E15 -- grouping-key degeneracy audit")
    p.add_argument("--skip-scaffold", action="store_true",
                   help="skip Murcko scaffolds (the slow key on a large corpus)")
    p.add_argument("--leak-splits", default="S3,S4",
                   help="rungs to measure the structural block leak on")
    args = p.parse_args(argv)

    dcfg, cname = corpus_of(args)
    df, prov = get_corpus(dcfg, cname, rebuild=args.rebuild)
    t0 = time.time()

    keys: dict[str, object] = {}
    # The key the prior manuscript grouped on, built exactly as it was there:
    # the three building-block SMILES concatenated.
    keys["bb_triplet"] = (df[BB_COLS[0]].astype(str) + "|"
                          + df[BB_COLS[1]].astype(str) + "|"
                          + df[BB_COLS[2]].astype(str)).to_numpy()
    for i, c in enumerate(BB_COLS, 1):
        keys[f"bb{i}"] = df[c].astype(str).to_numpy()
    # Positive control for degeneracy: a per-row unique id.
    keys["molecule_smiles"] = df[SMILES_COL].astype(str).to_numpy()
    if not args.skip_scaffold:
        print(f"[e15] Murcko scaffolds for {len(df):,} molecules ...", flush=True)
        keys["murcko_scaffold"] = murcko_scaffolds(df[SMILES_COL].to_numpy())

    out = audit_keys(df, keys)
    out.insert(0, "analysis", "grouping_key_audit")
    out.insert(0, "corpus", cname)
    out.insert(0, "exp_id", "E15")
    out["n_molecules_corpus"] = len(df)
    out["note"] = ("A grouped splitter guarantees no group straddles a fold. It "
                   "does not guarantee the constraint binds: with one row per "
                   "group, StratifiedGroupKFold reduces exactly to "
                   "StratifiedKFold. Read `verdict`. Where it is DEGENERATE, any "
                   "'zero overlap between train and test' claim resting on that "
                   "key is true by construction and is not evidence.")

    rows = out.to_dict("records")
    merge_csv_on(rows, RESULTS / "E15_grouping_key_audit.csv", E15_KEYS)
    (RESULTS / "E15_grouping_key_audit.manifest.json").write_text(json.dumps({
        "exp_id": "E15", "corpus": cname, "n_molecules": int(len(df)),
        "keys_audited": list(keys), "wall_s": round(time.time() - t0, 1),
        "thresholds": {"degenerate_singleton_frac": 0.99,
                       "weak_singleton_frac": 0.90},
        "git": git_provenance(), "libraries": library_versions(),
        "hardware": hardware(), "corpus_provenance": prov.get("achieved", {}),
    }, indent=2), encoding="utf-8")

    sids = [x.strip() for x in args.leak_splits.split(",") if x.strip()]
    if sids:
        print(f"[e15] structural block leak on {sids} ...", flush=True)
        leak = structural_leak(df, ModelConfig(), sids, seeds_of(args))
        if leak:
            merge_csv_on(leak, RESULTS / "E15_structural_leak.csv", E15B_KEYS)
            import pandas as _pd
            ld = _pd.DataFrame(leak)
            print()
            print("=" * 96)
            print("  E15b: does block-disjointness bind structurally, or only by identifier?")
            print("=" * 96)
            print(ld.groupby("split_id").agg(
                seeds=("seed", "nunique"),
                held=("n_blocks_held_out", "mean"),
                twinned=("n_held_with_identical_trained_twin", "mean"),
                frac_test=("frac_test_molecules_affected", "mean"),
            ).round(4).to_string())
            print("=" * 96)

    show = ["key", "n_rows", "n_groups", "max_group_size", "median_group_size",
            "n_groups_gt1", "frac_rows_in_singleton_group", "verdict"]
    print("\n" + "=" * 108)
    print(f"  E15: does each candidate grouping key bind?  (corpus={cname}, "
          f"{len(df):,} molecules)")
    print("=" * 108)
    print(out[show].to_string(index=False))
    print("=" * 108)
    for _, r in out[out.verdict != "BINDS"].iterrows():
        print(f"  {r.verdict}: {r.key}")
        print(f"      {r.explanation}")
    print("=" * 108)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
