"""The split ladder (S0-S4) and the overlap audit.

This module is the spine of the revised paper. The headline finding lives
here: ``S1`` -- ``StratifiedGroupKFold`` grouped on the building-block triplet,
submitted as the paper's methodological contribution -- is *vacuous*, because
in a combinatorial DEL the BB triplet is the molecule's primary key. Every
group has size exactly 1, so grouping by it is identical to not grouping, and
``S1`` reduces to ``S0``.

Measured on the 3M rebalanced corpus during E0:

    molecules                3,000,000
    unique bb_triplets       3,000,000
    group-size histogram     {1: 3000000}   (max 1, mean 1.0)
    train<->test BB Jaccard  1.0000 at every position (0 test-only BBs)

That last row is the decisive one: not a single building block in the test set
is unseen during training. ``S3``/``S4`` exist to build splits where that is
no longer true.

Implementation note that matters: positions 2 and 3 share 691 of their
building blocks (position 1 is disjoint from both). Under the pooled BB
embedding table the submitted model uses, holding out 15% of position-2 ids
*independently* from position 3 does NOT yield an untrained embedding -- at
``holdout_frac=0.30`` we measured 145 of 208 "held-out" position-2 BBs still
appearing in training rows at position 3. Hence ``global_bb_holdout``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from . import BB_COLS, PROTEINS, SMILES_COL
from .config import SplitConfig

SPLIT_NAMES = {
    "S0": "Random stratified",
    "S1": "BB-triplet grouped (as submitted)",
    "S2": "Murcko scaffold disjoint",
    "S3": "BB-disjoint, partial (>=1 held-out BB in test)",
    "S4": "BB-disjoint, strict (all 3 BBs held out in test)",
}


@dataclass
class SplitResult:
    """Indices plus the metadata a reviewer will ask for.

    Unpacks as ``train_idx, val_idx, test_idx`` to satisfy the section 2.3
    interface, while still carrying the discard pool size and holdout
    diagnostics that S3/S4 must report.
    """

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    split_id: str = "S0"
    seed: int = 42
    discarded_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    meta: dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[np.ndarray]:
        return iter((self.train_idx, self.val_idx, self.test_idx))

    @property
    def row_counts(self) -> dict[str, int]:
        return {
            "n_train": int(len(self.train_idx)),
            "n_val": int(len(self.val_idx)),
            "n_test": int(len(self.test_idx)),
            "n_discarded": int(len(self.discarded_idx)),
        }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _strat_key(df: pd.DataFrame) -> np.ndarray:
    """Stratify on label count, as the submission did."""
    if "label_count" in df.columns:
        return df["label_count"].to_numpy()
    return df[list(PROTEINS)].to_numpy().sum(axis=1).clip(0, 3).astype(int)


def murcko_scaffolds(smiles: Sequence[str], cache: dict | None = None) -> np.ndarray:
    """Bemis-Murcko scaffold SMILES, with a memo across calls.

    Molecules RDKit cannot parse get the sentinel ``""``, which is treated as
    its own scaffold group rather than silently merged.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    cache = {} if cache is None else cache
    out = np.empty(len(smiles), dtype=object)
    for i, smi in enumerate(smiles):
        hit = cache.get(smi)
        if hit is None:
            try:
                hit = MurckoScaffold.MurckoScaffoldSmiles(smiles=str(smi), includeChirality=False)
            except Exception:
                hit = ""
            cache[smi] = hit
        out[i] = hit
    return out


def triplet_group_sizes(df: pd.DataFrame) -> dict[str, Any]:
    """Group-size distribution for ``bb_triplet``.

    If ``max == 1`` the grouped splitter is provably equivalent to the
    ungrouped one, which is E1's acceptance criterion.
    """
    trip = df["bb_triplet"] if "bb_triplet" in df else (
        df[BB_COLS[0]] + "|" + df[BB_COLS[1]] + "|" + df[BB_COLS[2]]
    )
    vc = trip.value_counts()
    hist = vc.value_counts().sort_index()
    return {
        "n_molecules": int(len(df)),
        "n_unique_triplets": int(len(vc)),
        "max_group_size": int(vc.max()),
        "mean_group_size": float(vc.mean()),
        "group_size_histogram": {int(k): int(v) for k, v in hist.items()},
        "grouping_is_vacuous": bool(vc.max() == 1),
    }


def bb_holdout_masks(
    df: pd.DataFrame, cfg: SplitConfig
) -> tuple[list[set], np.ndarray, dict[str, Any]]:
    """Partition the BB vocabulary and count held-out BBs per molecule.

    With ``cfg.global_bb_holdout`` (the default and the only defensible choice
    under a pooled embedding table), the vocabulary is partitioned by *chemical
    class* rather than by column: position 1 forms one class, positions 2 and 3
    together form another, because they share 691 of their members. A BB chosen
    for holdout is then held out at every position it occurs at.
    """
    rng = np.random.default_rng(cfg.seed)
    f = cfg.holdout_frac
    cols = [df[c].to_numpy() for c in BB_COLS]

    if cfg.global_bb_holdout:
        v1 = np.array(sorted(set(cols[0])))
        v23 = np.array(sorted(set(cols[1]) | set(cols[2])))
        h1 = set(rng.choice(v1, int(round(f * len(v1))), replace=False)) if len(v1) else set()
        h23 = set(rng.choice(v23, int(round(f * len(v23))), replace=False)) if len(v23) else set()
        held = [h1, h23, h23]
        classes = {"class_A_pos1": len(v1), "class_B_pos2_pos3": len(v23)}
    else:
        held, classes = [], {}
        for k, col in enumerate(cols):
            v = np.array(sorted(set(col)))
            held.append(set(rng.choice(v, int(round(f * len(v))), replace=False)))
            classes[f"pos{k + 1}"] = len(v)

    n_held = np.zeros(len(df), dtype=np.int8)
    for k in range(3):
        n_held += np.fromiter((x in held[k] for x in cols[k]), bool, len(df))

    held_union = set().union(*held)
    meta = {
        "holdout_frac_requested": f,
        "global_bb_holdout": cfg.global_bb_holdout,
        "vocab_classes": classes,
        "n_bb_held_out": len(held_union),
        "n_held_hist": {int(k): int(v) for k, v in zip(*np.unique(n_held, return_counts=True))},
    }
    if not cfg.global_bb_holdout:
        # Quantify the leak this scheme creates, so it cannot pass unnoticed.
        train_rows = n_held == 0
        seen = set(cols[0][train_rows]) | set(cols[1][train_rows]) | set(cols[2][train_rows])
        meta["held_out_bbs_still_seen_in_train"] = len(held_union & seen)
        meta["warning"] = (
            "Per-position holdout leaks under a pooled BB embedding table: "
            f"{len(held_union & seen)} of {len(held_union)} held-out BBs still "
            "appear in training rows at another position."
        )
    return held, n_held, meta


# ---------------------------------------------------------------------------
# the five splitters
# ---------------------------------------------------------------------------


def _fold_three_ways(
    n: int, groups: np.ndarray | None, y: np.ndarray, cfg: SplitConfig, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce REV01's fold arithmetic: fold 0 -> test, fold 1 -> val."""
    if groups is None:
        kf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=seed)
        folds = [te for _, te in kf.split(np.zeros(n), y)]
    else:
        kf = StratifiedGroupKFold(n_splits=cfg.n_splits, shuffle=True, random_state=seed)
        folds = [te for _, te in kf.split(np.zeros(n), y, groups=groups)]
    test_idx, val_idx = folds[0], folds[1]
    train_idx = np.setdiff1d(np.arange(n), np.concatenate([test_idx, val_idx]))
    return train_idx, val_idx, test_idx


def split_S0(df: pd.DataFrame, cfg: SplitConfig, seed: int) -> SplitResult:
    tr, va, te = _fold_three_ways(len(df), None, _strat_key(df), cfg, seed)
    return SplitResult(tr, va, te, "S0", seed, meta={"name": SPLIT_NAMES["S0"]})


def split_S1(df: pd.DataFrame, cfg: SplitConfig, seed: int) -> SplitResult:
    """Exactly as submitted -- expected to be indistinguishable from S0."""
    trip = df["bb_triplet"].to_numpy()
    tr, va, te = _fold_three_ways(len(df), trip, _strat_key(df), cfg, seed)
    gs = triplet_group_sizes(df)
    return SplitResult(
        tr, va, te, "S1", seed,
        meta={"name": SPLIT_NAMES["S1"], **gs,
              "note": "Grouping is vacuous when max_group_size == 1."
              if gs["grouping_is_vacuous"] else ""},
    )


def split_S2(df: pd.DataFrame, cfg: SplitConfig, seed: int, scaffolds: np.ndarray | None = None) -> SplitResult:
    """Disjoint Bemis-Murcko scaffolds, assigned greedily by group size."""
    scaf = murcko_scaffolds(df[SMILES_COL].to_numpy()) if scaffolds is None else scaffolds
    order = pd.Series(scaf).groupby(scaf).size().sort_values(ascending=False)
    rng = np.random.default_rng(seed)
    targets = {"test": cfg.test_frac, "val": cfg.val_frac}
    targets["train"] = 1.0 - targets["test"] - targets["val"]
    quota = {k: v * len(df) for k, v in targets.items()}
    filled = {k: 0 for k in quota}
    assign: dict[Any, str] = {}
    # Largest-first bin packing: biggest scaffold families go where there is
    # most room, which keeps the achieved fractions close to target.
    for scaffold, size in order.items():
        bucket = max(quota, key=lambda k: (quota[k] - filled[k]) / max(quota[k], 1))
        assign[scaffold] = bucket
        filled[bucket] += size
    bucket_of = np.array([assign[s] for s in scaf])
    idx = {k: np.flatnonzero(bucket_of == k) for k in quota}
    for k in idx:
        rng.shuffle(idx[k])
    return SplitResult(
        np.sort(idx["train"]), np.sort(idx["val"]), np.sort(idx["test"]), "S2", seed,
        meta={"name": SPLIT_NAMES["S2"], "n_scaffolds": int(len(order)),
              "largest_scaffold_size": int(order.iloc[0]) if len(order) else 0,
              "achieved_fracs": {k: len(v) / len(df) for k, v in idx.items()}},
    )


def _bb_disjoint(df: pd.DataFrame, cfg: SplitConfig, seed: int, strict: bool) -> SplitResult:
    """Shared machinery for S3 (>=1 held-out BB) and S4 (all 3 held out).

    S3 and S4 share one vocabulary partition and therefore one *training set*,
    which is why they can be trained once and evaluated twice.

    Val follows the same regime as test (it is drawn from the same held-out
    pool), because selecting thresholds or a temperature on a seen-BB val set
    would leak the very thing the split is built to exclude.
    """
    local = SplitConfig(**{**cfg.__dict__, "seed": seed})
    _, n_held, meta = bb_holdout_masks(df, local)
    train_pool = np.flatnonzero(n_held == 0)
    test_pool = np.flatnonzero(n_held == 3) if strict else np.flatnonzero(n_held >= 1)
    discarded = np.setdiff1d(np.arange(len(df)), np.union1d(train_pool, test_pool))

    rng = np.random.default_rng(seed)
    pool = test_pool.copy()
    rng.shuffle(pool)
    if len(pool) < 2:
        raise ValueError(
            f"{'S4' if strict else 'S3'} held-out pool has {len(pool)} molecules at "
            f"holdout_frac={cfg.holdout_frac}. Raise holdout_frac or use a larger corpus."
        )
    # S4's pool is scarce (it scales as holdout_frac**3), so val takes a
    # quarter rather than half; S3 splits the pool in the val:test ratio.
    val_share = 0.25 if strict else cfg.val_frac / (cfg.val_frac + cfg.test_frac)
    n_val = min(len(pool) - 1, max(1, int(round(len(pool) * val_share))))
    val_idx, test_idx = np.sort(pool[:n_val]), np.sort(pool[n_val:])

    split_id = "S4" if strict else "S3"
    meta.update(
        name=SPLIT_NAMES[split_id],
        n_discarded=int(len(discarded)),
        discard_frac=float(len(discarded) / len(df)),
        val_regime="unseen-BB (same regime as test)",
        shares_train_set_with="S3" if strict else "S4",
    )
    if len(test_idx) < 50_000:
        meta["warning"] = (
            f"n_test={len(test_idx):,} < 50,000 target at "
            f"holdout_frac={cfg.holdout_frac}. Raise holdout_frac or accept "
            "wider CIs; report the achieved value either way."
        )
    return SplitResult(train_pool, val_idx, test_idx, split_id, seed, discarded, meta)


def split_S3(df: pd.DataFrame, cfg: SplitConfig, seed: int) -> SplitResult:
    return _bb_disjoint(df, cfg, seed, strict=False)


def split_S4(df: pd.DataFrame, cfg: SplitConfig, seed: int) -> SplitResult:
    return _bb_disjoint(df, cfg, seed, strict=True)


SPLITTERS = {
    "S0": split_S0,
    "S1": split_S1,
    "S2": split_S2,
    "S3": split_S3,
    "S4": split_S4,
}


def split(df: pd.DataFrame, seed: int, cfg: SplitConfig | None = None) -> SplitResult:
    """Single entry point: ``split(df, seed) -> (train_idx, val_idx, test_idx)``."""
    cfg = cfg or SplitConfig()
    if cfg.split_id not in SPLITTERS:
        raise ValueError(f"unknown split_id {cfg.split_id!r}; expected one of {list(SPLITTERS)}")
    return SPLITTERS[cfg.split_id](df, cfg, seed)


# ---------------------------------------------------------------------------
# the overlap audit -- Reviewer 1 point 1, answered as a table
# ---------------------------------------------------------------------------

ENTITIES = (
    SMILES_COL,
    "bb_triplet",
    "bb1",
    "bb2",
    "bb3",
    "bb_any_position",
    "murcko_scaffold",
)


def _entity_values(df: pd.DataFrame, entity: str, scaffolds: np.ndarray | None) -> set:
    if entity == "bb_triplet":
        return set(df["bb_triplet"])
    if entity in ("bb1", "bb2", "bb3"):
        return set(df[BB_COLS[int(entity[-1]) - 1]])
    if entity == "bb_any_position":
        return set(df[BB_COLS[0]]) | set(df[BB_COLS[1]]) | set(df[BB_COLS[2]])
    if entity == "murcko_scaffold":
        return set(scaffolds) if scaffolds is not None else set()
    return set(df[entity])


def audit_overlap(
    df: pd.DataFrame,
    res: SplitResult,
    scaffolds: np.ndarray | None = None,
    entities: Sequence[str] = ENTITIES,
) -> pd.DataFrame:
    """One row per (split-pair, entity) with overlap count *and* Jaccard.

    Jaccard is the column that matters. An overlap count of zero can be an
    artefact of row-uniqueness (as with ``bb_triplet``), whereas a Jaccard of
    1.0 on ``bb1``/``bb2``/``bb3`` says plainly that every building block in
    test was trained on.
    """
    parts = {"train": df.iloc[res.train_idx], "val": df.iloc[res.val_idx], "test": df.iloc[res.test_idx]}
    scaf = {k: (scaffolds[getattr(res, f"{k}_idx")] if scaffolds is not None else None) for k in parts}
    rows: list[dict[str, Any]] = []

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        for ent in entities:
            A = _entity_values(parts[a], ent, scaf[a])
            B = _entity_values(parts[b], ent, scaf[b])
            if not A and not B:
                continue
            inter, union = len(A & B), len(A | B)
            rows.append(
                {
                    "split_id": res.split_id,
                    "seed": res.seed,
                    "pair": f"{a}/{b}",
                    "entity": ent,
                    f"n_{a}": len(A),
                    f"n_{b}": len(B),
                    "n_overlap": inter,
                    "jaccard": inter / union if union else float("nan"),
                    "n_b_only": len(B - A),
                    "frac_b_unseen": len(B - A) / len(B) if B else float("nan"),
                }
            )

    # Test-only diagnostics: how much of the test set is genuinely novel.
    tr, te = parts["train"], parts["test"]
    seen = [set(tr[c]) for c in BB_COLS]
    te_cols = [te[c].to_numpy() for c in BB_COLS]
    n_unseen = np.zeros(len(te), dtype=np.int8)
    for k in range(3):
        n_unseen += np.fromiter((x not in seen[k] for x in te_cols[k]), bool, len(te))
    extra = {
        "split_id": res.split_id,
        "seed": res.seed,
        "pair": "test_only",
        "entity": "unseen_bb_counts",
        "frac_test_ge1_unseen_bb": float((n_unseen >= 1).mean()),
        "frac_test_ge2_unseen_bb": float((n_unseen >= 2).mean()),
        "frac_test_all3_unseen_bb": float((n_unseen == 3).mean()),
    }
    if scaffolds is not None:
        tr_s, te_s = set(scaf["train"]), scaf["test"]
        extra["frac_test_unseen_scaffold"] = float(
            np.mean([s not in tr_s for s in te_s])
        )
    rows.append(extra)
    return pd.DataFrame(rows)


def assignment_agreement(a: SplitResult, b: SplitResult, n: int) -> dict[str, float]:
    """How similarly two splits assign the same molecules.

    E1 uses this to show S0 and S1 are not merely equal in aggregate
    performance but are nearly the same partition.
    """
    lab_a = np.empty(n, dtype="<U5")
    lab_b = np.empty(n, dtype="<U5")
    for res, lab in ((a, lab_a), (b, lab_b)):
        lab[res.train_idx] = "train"
        lab[res.val_idx] = "val"
        lab[res.test_idx] = "test"
        if len(res.discarded_idx):
            lab[res.discarded_idx] = "disc"
    ta, tb = set(a.test_idx.tolist()), set(b.test_idx.tolist())
    return {
        "assignment_agreement": float((lab_a == lab_b).mean()),
        "test_set_jaccard": len(ta & tb) / len(ta | tb) if (ta or tb) else float("nan"),
        "n_test_a": len(ta),
        "n_test_b": len(tb),
        "n_test_shared": len(ta & tb),
    }
