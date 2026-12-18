"""Frozen configuration objects.

Rule: no magic numbers anywhere else in the package. If a number affects a
result, it is a field here and therefore lands in the run manifest verbatim.

Measured constants (from the E0 audit, 2026-11-05) are recorded as module
level facts so that downstream code never re-derives them inconsistently.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Measured facts about the BELKA corpus. Source: belka.audit full-file scan of
# train.parquet (295,246,830 rows / 98,415,610 molecules). See
# results/E0_corpus_facts.json for the manifest-backed record.
# ---------------------------------------------------------------------------

TRUE_RATES = {
    "n_rows": 295_246_830,
    "n_molecules": 98_415_610,
    "BRD4": 0.004643206499456743,
    "HSA": 0.004149849805330679,
    "sEH": 0.007361962192786287,
    # micro = positive fraction of (molecule, target) pairs == AP of a random ranker
    "micro_pair_prevalence": 0.005385006165857902,
    # molecule-level: fraction of molecules binding >= 1 target
    "molecule_pos_rate": 0.01534084887549847,
    "cardinality_hist": [96_905_831, 1_429_714, 80_003, 62],
}

# The ~94% binder corpus behind the submitted 0.9722 headline.
ENRICHED_94_CORPUS = {
    "path": "belka_agg_downsampled.parquet",
    "n_molecules": 1_609_779,
    "n_binders": 1_509_779,
    "n_nonbinders": 100_000,
    "molecule_pos_rate": 0.937880,
    "micro_pair_prevalence": 0.329218,
    "submitted_AP_micro": 0.9722,
    "implied_AP_lift": 0.9722 / 0.329218,  # ~2.95x
}

# The 3M rebalanced corpus from REV01.
REV01_CORPUS = {
    "molecule_pos_rate": 0.10,
    "micro_pair_prevalence": 0.0351,
    "submitted_AP_micro": 0.7917,
    "implied_AP_lift": 0.7917 / 0.0351,  # ~22.6x
    "enrichment_vs_truth": 0.10 / TRUE_RATES["molecule_pos_rate"],  # ~6.5x
}

# Building-block vocabulary structure, measured on the 3M corpus.
# Positions are chemically distinct, BUT positions 2 and 3 share 691 of their
# building blocks, while position 1 is disjoint from both. A pooled embedding
# table therefore cannot be made BB-disjoint by partitioning each position
# independently -- see splits.py::bb_holdout_masks.
BB_VOCAB = {
    "bb1": 271,
    "bb2": 693,
    "bb3": 872,
    "union": 1145,
    "shared_bb2_bb3": 691,
    "shared_bb1_bb2": 0,
    "shared_bb1_bb3": 0,
}

REPO_ROOT = Path(__file__).resolve().parents[2]
REVISION2 = REPO_ROOT / "revision2"


@dataclass(frozen=True)
class DataConfig:
    """Corpus construction. Only these fields determine which rows exist."""

    source_parquet: str = "train.parquet"
    chunk_rows: int = 300_000  # pyarrow iter_batches size; verified to span row groups
    # Sample row groups across the file instead of reading it head-first.
    # train.parquet is ordered by building block, so its head is NOT a random
    # sample -- the first 100,000 molecules share nearly all their BBs and have
    # a ~0.6% positive rate against the global 1.53%. Any subcorpus taken from
    # the head is therefore unrepresentative in both chemistry and prevalence.
    row_group_stride: int | None = None
    row_groups: tuple[int, ...] | None = None
    # Prevalence control. ``None`` means "do not cap / do not rebalance".
    binder_cap: int | None = 300_000
    negative_ratio: float | None = 9.0
    neg_sample_frac: float = 0.05
    # Target TEST-set molecule-level positive rate. Train rebalancing is held
    # constant and is NOT governed by this field (see E3).
    test_molecule_pos_rate: float | None = None
    max_rows: int | None = None  # smoke-test cap on SOURCE rows (not molecules)
    seed: int = 42


@dataclass(frozen=True)
class SplitConfig:
    """Which splitter, and its parameters."""

    split_id: str = "S0"  # S0 | S1 | S2 | S3 | S4
    n_splits: int = 7  # reproduces REV01's StratifiedGroupKFold(n_splits=7)
    test_frac: float = 0.1428571  # 1/7
    val_frac: float = 0.1428571
    # S3/S4 only. Fraction of each BB vocabulary held out of training.
    # 0.27 chosen so that n_test(S4) >= 50,000 on the 3M corpus; see
    # results/E0_holdout_sizing.csv for the measured curve.
    holdout_frac: float = 0.27
    # If True, a held-out BB is held out at EVERY position it occurs at.
    # Required for a genuine holdout under a pooled BB embedding table.
    global_bb_holdout: bool = True
    seed: int = 42


@dataclass(frozen=True)
class ModelConfig:
    """Architecture. Defaults reproduce the submitted model exactly."""

    base_model: str = "seyonec/ChemBERTa-zinc-base-v1"
    max_len: int = 128
    fp_bits: int = 2048
    fp_radius: int = 2
    bb_emb_dim: int = 64
    bb_proj_dim: int = 128
    fp_proj_dim: int = 256
    head_hidden: int = 512
    n_targets: int = 3
    dropout: float = 0.1
    head_dropout: float = 0.2
    # Branch switches, for the E4 ablation family.
    use_smiles: bool = True
    use_fp: bool = True
    use_bb: bool = True
    use_dapt: bool = True  # domain-adaptive MLM before supervised training
    # E7 control: randomly permute BB ids, breaking the id<->structure map.
    permute_bb_ids: bool = False
    # E8: early | late | gated | xattn
    fusion: str = "early"


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation. Defaults reproduce the paper's A:1 + B:3 schedule."""

    batch_size: int = 32
    epochs_head: int = 1  # phase A: encoder frozen
    epochs_finetune: int = 3  # phase B: last-k layers unfrozen
    unfreeze_last_k: int = 2
    lr_head: float = 2e-3
    lr_encoder: float = 3e-5
    weight_decay: float = 0.01
    warmup_frac: float = 0.06
    lambda_promiscuity: float = 0.05
    use_pos_weight: bool = True
    pos_weight_mode: str = "ratio"  # ratio | sqrt | none
    pos_weight_clip: float = 100.0
    do_finetune: bool = True
    # Precision / throughput. Measured on an RTX 3050 (8 GB, cc 8.6):
    #   bs32 fp16 pad128            261.6 samples/s   <- paper's effective config
    #   bs32 bf16 + length bucketing 513.3 samples/s  <- same hyperparameters
    #   bs128 bf16 + bucketing       700.1 samples/s  <- needs LR rescaling
    # rev06_compute_profile.csv's 99.5 samples/s was dataloader-bound.
    amp_dtype: str = "bf16"  # bf16 | fp16 | fp32
    length_bucketing: bool = True
    bucket_pool_batches: int = 50  # sort within shuffled pools, not globally
    num_workers: int = 0  # Windows stability
    grad_accum: int = 1
    early_stop_metric: str = "AP_lift_micro"
    early_stop_patience: int = 2
    max_grad_norm: float = 1.0
    seed: int = 42
    resume: bool = True


@dataclass(frozen=True)
class MetricConfig:
    ece_bins: int = 15  # equal-MASS bins
    ef_fracs: tuple[float, ...] = (0.001, 0.01, 0.05)
    n_bootstrap: int = 10_000
    bootstrap_ci: float = 0.95
    # Bootstrap resamples MOLECULES (not pairs), per section 2.6.
    bootstrap_unit: str = "molecule"
    fail_below_prevalence: bool = True
    seed: int = 42


@dataclass(frozen=True)
class ExpConfig:
    """One fully-specified run. This object is what lands in the manifest."""

    exp_id: str
    run_id: str
    variant: str = "FULL"
    note: str = ""
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    metrics: MetricConfig = field(default_factory=MetricConfig)

    @property
    def run_dir(self) -> Path:
        return REVISION2 / "runs" / self.exp_id / self.run_id

    @property
    def results_dir(self) -> Path:
        return REVISION2 / "results"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Five seeds is enough for a paired bootstrap over molecules (that test draws
# its power from test-set size, not from seed count) but it is NOT enough for
# an across-seed Wilcoxon: the exact two-sided test's smallest attainable p is
# 2**(1-n), so n=5 floors at 0.0625 and can never clear alpha=0.05 however
# unanimous the seeds are. Measured, not assumed -- see belka.stats.
#
# Any claim that rests on an across-seed p-value therefore needs SEEDS_WILCOXON
# (n=6, floor 0.03125) at minimum, and SEEDS_HEADLINE (n=10, floor 0.00195)
# for the headline. SEEDS_STANDARD stays at five for within-split work, where
# it is the cheaper and perfectly adequate choice.
SEEDS_STANDARD = (42, 123, 456, 789, 1011)
SEEDS_WILCOXON = (42, 123, 456, 789, 1011, 2022, 3033, 4044)
SEEDS_HEADLINE = (42, 123, 456, 789, 1011, 2022, 3033, 4044, 5055, 6066)
