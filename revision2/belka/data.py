"""Corpus construction: parquet streaming, long->wide pivot, prevalence control.

``train.parquet`` stores one row per (molecule, target), ordered strictly
BRD4, HSA, sEH. The pivot therefore reduces to a stride-3 gather -- but only if
that ordering actually holds everywhere, so we *verify* it instead of trusting
it (see ``_verify_triplet_order``). A full-file scan during E0 confirmed the
ordering is exact across all 295,246,830 rows with zero leftover, and that
pyarrow's ``iter_batches`` yields uniform batches that span row-group
boundaries (row groups are 1,048,576 rows, which is *not* divisible by 3, so a
naive per-row-group pivot would silently rotate labels).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import BB_COLS, PROTEINS, SMILES_COL
from .config import DataConfig

_WIDE_COLS = [SMILES_COL, *BB_COLS, *PROTEINS]


def _verify_triplet_order(batch_names: list[str], offset: int) -> None:
    """Fail loudly if the (molecule, target) row order is not BRD4/HSA/sEH."""
    expected = [PROTEINS[(offset + i) % 3] for i in range(len(batch_names))]
    if batch_names != expected:
        bad = next(
            i for i, (a, b) in enumerate(zip(batch_names, expected)) if a != b
        )
        raise ValueError(
            f"protein_name ordering broken at source row {offset + bad}: "
            f"got {batch_names[bad]!r}, expected {expected[bad]!r}. "
            "The stride-3 pivot is invalid for this file."
        )


def _pivot(raw: pd.DataFrame, n: int) -> pd.DataFrame:
    brd4 = raw.iloc[0:n:3].reset_index(drop=True)
    hsa = raw.iloc[1:n:3].reset_index(drop=True)
    seh = raw.iloc[2:n:3].reset_index(drop=True)
    return pd.DataFrame(
        {
            SMILES_COL: brd4[SMILES_COL].to_numpy(),
            BB_COLS[0]: brd4[BB_COLS[0]].to_numpy(),
            BB_COLS[1]: brd4[BB_COLS[1]].to_numpy(),
            BB_COLS[2]: brd4[BB_COLS[2]].to_numpy(),
            PROTEINS[0]: brd4["binds"].to_numpy().astype(np.int8),
            PROTEINS[1]: hsa["binds"].to_numpy().astype(np.int8),
            PROTEINS[2]: seh["binds"].to_numpy().astype(np.int8),
        }
    )


def _resolve_path(cfg: DataConfig) -> Path:
    path = Path(cfg.source_parquet)
    if not path.is_absolute():
        from .config import REPO_ROOT

        path = REPO_ROOT / path
    return path


def iter_wide_row_groups(
    cfg: DataConfig, columns: list[str] | None = None, verify: bool = True
) -> Iterator[pd.DataFrame]:
    """Read selected row groups, realigning each to a molecule boundary.

    Row groups are 1,048,576 rows, which is *not* divisible by 3, so row group
    ``i`` starts at global row ``i * 1048576`` and therefore begins
    ``(i * 1048576) % 3`` rows into a molecule's triplet. Reading a row group
    in isolation and pivoting on stride 3 without correcting for that offset
    would rotate the labels -- BRD4's column would receive HSA's values. We
    drop the leading partial molecule instead.
    """
    path = _resolve_path(cfg)
    pf = pq.ParquetFile(path)
    md = pf.metadata
    sizes = [md.row_group(i).num_rows for i in range(md.num_row_groups)]
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)

    if cfg.row_groups is not None:
        groups = list(cfg.row_groups)
    else:
        stride = max(1, int(cfg.row_group_stride or 1))
        groups = list(range(0, md.num_row_groups, stride))

    need = ["protein_name", "binds", SMILES_COL, *BB_COLS]
    seen = 0
    for g in groups:
        if cfg.max_rows is not None and seen >= cfg.max_rows:
            break
        raw = pf.read_row_group(g, columns=need).to_pandas()
        lead = int((-starts[g]) % 3)  # rows to drop to reach a molecule boundary
        if lead:
            raw = raw.iloc[lead:].reset_index(drop=True)
        if cfg.max_rows is not None:
            raw = raw.iloc[: cfg.max_rows - seen]
        n = len(raw) - (len(raw) % 3)
        if n == 0:
            continue
        if verify:
            _verify_triplet_order(raw["protein_name"].tolist()[:n], 0)
        seen += n
        wide = _pivot(raw, n)
        yield wide[columns] if columns else wide


def iter_wide(
    cfg: DataConfig, columns: list[str] | None = None, verify: bool = True
) -> Iterator[pd.DataFrame]:
    """Stream ``train.parquet`` as molecule-level (wide) chunks.

    Yields DataFrames with one row per molecule and one column per target.
    Memory stays bounded by ``cfg.chunk_rows`` regardless of file size.
    """
    if cfg.row_groups is not None or cfg.row_group_stride:
        yield from iter_wide_row_groups(cfg, columns, verify)
        return

    path = _resolve_path(cfg)
    pf = pq.ParquetFile(path)
    need = ["protein_name", "binds", SMILES_COL, *BB_COLS] if verify else None
    offset = 0
    carry: pd.DataFrame | None = None
    seen = 0

    for batch in pf.iter_batches(batch_size=cfg.chunk_rows, columns=need):
        raw = batch.to_pandas()
        if cfg.max_rows is not None:
            room = cfg.max_rows - seen
            if room <= 0:
                break
            raw = raw.iloc[:room]
        seen += len(raw)

        if verify:
            _verify_triplet_order(raw["protein_name"].tolist(), offset)
        if carry is not None and len(carry):
            raw = pd.concat([carry, raw], ignore_index=True)
            offset -= len(carry)

        n = len(raw) - (len(raw) % 3)
        carry = raw.iloc[n:].copy() if n < len(raw) else None
        if n == 0:
            offset += len(raw)
            continue

        wide = _pivot(raw, n)
        offset += n
        yield wide[columns] if columns else wide

    if carry is not None and len(carry):
        raise ValueError(
            f"{len(carry)} trailing rows did not form a complete triplet; "
            "the source file is truncated mid-molecule."
        )


def measure_true_rates(cfg: DataConfig) -> dict[str, float]:
    """Measure, never assume, the corpus positive rates.

    Returns both the molecule-level rate (fraction of molecules binding at
    least one target) and the micro pair rate (fraction of (molecule, target)
    pairs that are positive). These differ by ~3x and conflating them is how
    "the true rate is ~0.5%" becomes wrong -- 0.5% is the pair rate; the
    molecule-level rate is ~1.5%.
    """
    n_mol = 0
    pos = np.zeros(3, dtype=np.int64)
    card = np.zeros(4, dtype=np.int64)
    for wide in iter_wide(cfg, verify=True):
        n_mol += len(wide)
        lab = wide[list(PROTEINS)].to_numpy()
        pos += lab.sum(axis=0)
        np.add.at(card, lab.sum(axis=1), 1)
    out = {f"{p}_rate": float(pos[i] / n_mol) for i, p in enumerate(PROTEINS)}
    out.update(
        n_molecules=n_mol,
        micro_pair_prevalence=float(pos.sum() / (3 * n_mol)),
        molecule_pos_rate=float(1 - card[0] / n_mol),
        cardinality_hist=card.tolist(),
    )
    return out


def build_corpus(cfg: DataConfig) -> tuple[pd.DataFrame, dict]:
    """Build a molecule-level corpus with optional prevalence control.

    Provenance for every knob is returned alongside the frame, because the
    exact construction of each corpus is what Reviewer 1 point 2 asked for and
    what the original Methods section failed to state.
    """
    rng = np.random.default_rng(cfg.seed)
    binders: list[pd.DataFrame] = []
    negatives: list[pd.DataFrame] = []
    n_binder_seen = n_neg_seen = 0

    for wide in iter_wide(cfg):
        is_binder = wide[list(PROTEINS)].to_numpy().sum(axis=1) > 0
        binders.append(wide[is_binder])
        n_binder_seen += int(is_binder.sum())
        neg = wide[~is_binder]
        n_neg_seen += len(neg)
        if len(neg) and cfg.neg_sample_frac < 1.0:
            neg = neg[rng.random(len(neg)) < cfg.neg_sample_frac]
        if len(neg):
            negatives.append(neg)

    bdf = pd.concat(binders, ignore_index=True) if binders else pd.DataFrame(columns=_WIDE_COLS)
    ndf = pd.concat(negatives, ignore_index=True) if negatives else pd.DataFrame(columns=_WIDE_COLS)
    del binders, negatives

    prov = {
        "source_parquet": cfg.source_parquet,
        "max_rows": cfg.max_rows,
        "n_binders_available": n_binder_seen,
        "n_negatives_available": n_neg_seen,
        "neg_sample_frac": cfg.neg_sample_frac,
        "n_negatives_sampled": len(ndf),
        "binder_cap": cfg.binder_cap,
        "negative_ratio": cfg.negative_ratio,
        "seed": cfg.seed,
    }

    if cfg.binder_cap is not None and len(bdf) > cfg.binder_cap:
        bdf = bdf.sample(cfg.binder_cap, random_state=cfg.seed).reset_index(drop=True)
    prov["n_binders_kept"] = len(bdf)

    if cfg.negative_ratio is not None:
        need = int(len(bdf) * cfg.negative_ratio)
        if len(ndf) < need:
            raise RuntimeError(
                f"negative pool too small ({len(ndf):,}) for the requested "
                f"ratio (need {need:,}). Raise neg_sample_frac."
            )
        ndf = ndf.sample(need, random_state=cfg.seed).reset_index(drop=True)
    prov["n_negatives_kept"] = len(ndf)

    df = pd.concat([bdf, ndf], ignore_index=True)
    df = df.sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)
    for p in PROTEINS:
        df[p] = df[p].astype(np.int8)
    df["bb_triplet"] = df[BB_COLS[0]] + "|" + df[BB_COLS[1]] + "|" + df[BB_COLS[2]]
    df["label_count"] = df[list(PROTEINS)].sum(axis=1).astype(np.int8)

    lab = df[list(PROTEINS)].to_numpy()
    prov["achieved"] = {
        "n_molecules": len(df),
        "molecule_pos_rate": float((lab.sum(axis=1) > 0).mean()),
        "micro_pair_prevalence": float(lab.mean()),
        **{f"{p}_rate": float(df[p].mean()) for p in PROTEINS},
    }
    return df, prov


def resample_to_prevalence(
    df: pd.DataFrame,
    target_molecule_pos_rate: float,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Downsample positives or negatives to hit a target molecule-level rate.

    E3 varies *only the test set's* prevalence; the training corpus is held
    constant. Conflating the two is precisely what produced the original
    "class-realistic" error, so the returned provenance records which side was
    downsampled and by how much.
    """
    rng = np.random.default_rng(seed)
    lab = df[list(PROTEINS)].to_numpy()
    is_pos = lab.sum(axis=1) > 0
    pos_idx = np.flatnonzero(is_pos)
    neg_idx = np.flatnonzero(~is_pos)
    r = target_molecule_pos_rate

    # Keep all of the scarcer side and trim the other, to preserve sample size.
    need_neg = int(round(len(pos_idx) * (1 - r) / r)) if r > 0 else len(neg_idx)
    if need_neg <= len(neg_idx):
        keep_pos, keep_neg, trimmed = pos_idx, rng.choice(neg_idx, need_neg, replace=False), "negatives"
    else:
        need_pos = int(round(len(neg_idx) * r / (1 - r))) if r < 1 else len(pos_idx)
        keep_pos, keep_neg, trimmed = rng.choice(pos_idx, need_pos, replace=False), neg_idx, "positives"

    keep = np.concatenate([keep_pos, keep_neg])
    rng.shuffle(keep)
    out = df.iloc[np.sort(keep)].reset_index(drop=True)
    lab2 = out[list(PROTEINS)].to_numpy()
    prov = {
        "target_molecule_pos_rate": r,
        "achieved_molecule_pos_rate": float((lab2.sum(axis=1) > 0).mean()),
        "achieved_micro_pair_prevalence": float(lab2.mean()),
        "trimmed_side": trimmed,
        "n_before": len(df),
        "n_after": len(out),
        "n_pos_after": int((lab2.sum(axis=1) > 0).sum()),
        "seed": seed,
        "note": "TEST-set prevalence only; training corpus held constant.",
    }
    return out, prov
