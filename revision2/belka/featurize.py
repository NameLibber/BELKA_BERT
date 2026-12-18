"""Tokenisation, ECFP packing, and memmap writers.

Tokenisation must never happen inside the training loop. Precomputing once per
split into memmaps and reusing across seeds and variants is what makes the
campaign affordable -- and it is also why the submitted throughput figure was
misleading: ``rev06_compute_profile.csv``'s 99.5 samples/s was measured with
``num_workers=0`` and Python-level collation, so it recorded the dataloader,
not the GPU. The same architecture does 261.6 samples/s on the same card with
precomputed features at identical batch size and precision.

ECFP4 bits are stored bit-packed (2048 bits -> 256 uint8), which is an 8x
saving on disk and in page cache; unpacking is a cheap numpy op per batch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import BB_COLS, SMILES_COL
from .config import ModelConfig


def ecfp_packed(smiles: str, cfg: ModelConfig) -> np.ndarray:
    """One molecule's ECFP4 as packed uint8. Unparseable SMILES give zeros."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = _fp_generator(cfg)
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return np.zeros(cfg.fp_bits // 8, dtype=np.uint8)
    bits = np.frombuffer(
        gen.GetFingerprintAsNumPy(mol).astype(np.uint8).tobytes(), dtype=np.uint8
    )
    return np.packbits(bits)


_GEN_CACHE: dict[tuple[int, int], Any] = {}


def _fp_generator(cfg: ModelConfig):
    """Morgan generator, cached. Uses the modern RDKit API, not the
    deprecated ``GetMorganFingerprintAsBitVect``."""
    from rdkit.Chem import rdFingerprintGenerator

    key = (cfg.fp_radius, cfg.fp_bits)
    if key not in _GEN_CACHE:
        _GEN_CACHE[key] = rdFingerprintGenerator.GetMorganGenerator(
            radius=cfg.fp_radius, fpSize=cfg.fp_bits
        )
    return _GEN_CACHE[key]


def build_fp_memmap(
    smiles: Sequence[str], out_path: str | Path, cfg: ModelConfig, log_every: int = 200_000
) -> Path:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    gen = _fp_generator(cfg)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pack_len = cfg.fp_bits // 8
    mm = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.uint8, shape=(len(smiles), pack_len)
    )
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            mm[i] = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8))
        if log_every and (i + 1) % log_every == 0:
            print(f"  ECFP {i + 1:,}/{len(smiles):,}", flush=True)
    mm.flush()
    return out_path


def build_token_memmaps(
    smiles: Sequence[str], out_prefix: str | Path, cfg: ModelConfig, batch: int = 20_000
) -> tuple[Path, Path]:
    """Tokenise once into ``*_input_ids.npy`` / ``*_attention_mask.npy``.

    Stored at fixed ``max_len`` for memmap simplicity; the training loop then
    truncates each batch to its own longest sequence (length bucketing), which
    is where the real speedup comes from. Measured token lengths on this corpus
    are mean 54.7 / max 92 against ``max_len=128``, so fixed padding wastes
    about 40% of every batch.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    ids_p = out_prefix.with_name(out_prefix.name + "_input_ids.npy")
    am_p = out_prefix.with_name(out_prefix.name + "_attention_mask.npy")
    n = len(smiles)
    ids = np.lib.format.open_memmap(ids_p, mode="w+", dtype=np.int32, shape=(n, cfg.max_len))
    am = np.lib.format.open_memmap(am_p, mode="w+", dtype=np.int8, shape=(n, cfg.max_len))
    for s in range(0, n, batch):
        chunk = [str(x) for x in smiles[s : s + batch]]
        enc = tok(
            chunk,
            truncation=True,
            max_length=cfg.max_len,
            padding="max_length",
            return_tensors="np",
        )
        ids[s : s + len(chunk)] = enc["input_ids"].astype(np.int32)
        am[s : s + len(chunk)] = enc["attention_mask"].astype(np.int8)
    ids.flush()
    am.flush()
    return ids_p, am_p


def build_bb_vocab(
    df, train_idx: np.ndarray, out_path: str | Path | None = None
) -> dict[str, int]:
    """Build the BB vocabulary from TRAINING ROWS ONLY.

    The submitted ``revision_results/precomputed/bb_vocab.json`` holds 1,147
    entries = all 1,145 building blocks present in train + val + test, plus
    ``[PAD]`` and ``[UNK]``. That is harmless for S0/S1, where the BB sets are
    identical anyway, but it is fatal for S3/S4: a held-out building block that
    already owns a vocabulary slot is not held out in any meaningful sense.
    Unseen BBs must resolve to ``[UNK]``.
    """
    train = df.iloc[train_idx]
    seen = sorted(set(train[BB_COLS[0]]) | set(train[BB_COLS[1]]) | set(train[BB_COLS[2]]))
    vocab = {"[PAD]": 0, "[UNK]": 1}
    for bb in seen:
        vocab[bb] = len(vocab)
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(vocab, fh)
    return vocab


def encode_bb_ids(df, vocab: dict[str, int], permute: bool = False, seed: int = 42) -> np.ndarray:
    """Map BB SMILES to ids, routing unknowns to ``[UNK]``.

    ``permute=True`` is the E7 control: it shuffles the id<->structure map
    while preserving the id distribution, so if AP is unchanged the branch was
    carrying nothing.
    """
    table = dict(vocab)
    if permute:
        rng = np.random.default_rng(seed)
        keys = [k for k in table if k not in ("[PAD]", "[UNK]")]
        vals = [table[k] for k in keys]
        rng.shuffle(vals)
        table.update(dict(zip(keys, vals)))
    cols = [df[c].to_numpy() for c in BB_COLS]
    return np.stack(
        [np.fromiter((table.get(x, 1) for x in col), np.int64, len(df)) for col in cols], axis=1
    )


def unseen_bb_stats(df, train_idx: np.ndarray, test_idx: np.ndarray) -> dict[str, float]:
    """How many test molecules contain a BB with no trained embedding.

    This is the deployment-critical limitation the paper never states: a
    building-block branch cannot represent a building block it has never seen,
    which is exactly the case for new library designs.
    """
    tr, te = df.iloc[train_idx], df.iloc[test_idx]
    seen = [set(tr[c]) for c in BB_COLS]
    cols = [te[c].to_numpy() for c in BB_COLS]
    n_unseen = np.zeros(len(te), dtype=np.int8)
    for k in range(3):
        n_unseen += np.fromiter((x not in seen[k] for x in cols[k]), bool, len(te))
    return {
        "frac_test_ge1_unseen_bb": float((n_unseen >= 1).mean()),
        "frac_test_ge2_unseen_bb": float((n_unseen >= 2).mean()),
        "frac_test_all3_unseen_bb": float((n_unseen == 3).mean()),
        "mean_unseen_bb_per_molecule": float(n_unseen.mean()),
        "oov_policy": "[UNK] embedding (trained, shared across all unseen BBs)",
    }
