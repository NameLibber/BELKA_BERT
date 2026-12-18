"""Domain-adaptive pre-training (masked-LM) of ChemBERTa on BELKA SMILES.

This stage was missing from the campaign entirely. ``ModelConfig.use_dapt``
existed, ``load_encoder`` accepted a ``dapt_path``, and nothing ever produced
one -- so every run so far loaded stock ``seyonec/ChemBERTa-zinc-base-v1``
while its manifest recorded ``use_dapt: True``. That does not invalidate E1,
E2 or E6, whose arms all shared the same encoder, but it does mean:

*   their absolute AP figures describe a **non-domain-adapted** model, and
*   a ``FULL`` vs ``w/o_DAPT`` contrast would have compared a model to itself.

The paper's DAPT is 1,000,000 BELKA SMILES for 1 epoch of MLM at 15% masking.
That is what ``DaptConfig`` defaults to, so E4's DAPT arm tests the paper's
actual claim rather than a cheaper stand-in. The ablation notebook instead
capped MLM at ``mlm_max_steps=5000`` over 250,000 SMILES -- one of the budget
differences that makes the submitted ablation table incomparable with the
submitted headline table.

The checkpoint is built once and shared by every variant that wants it, which
is why this is a module and not a step inside ``train_run``: 50 ablation runs
must not each re-pretrain, and they must all start from *identical* weights or
the ablation measures pre-training noise instead of the ablated component.

    python -m belka.dapt                  # build the default checkpoint
    python -m belka.dapt --smiles 250000  # the ablation notebook's budget

Writes ``revision2/checkpoints/dapt_<hash>/`` plus a ``manifest.json`` on the
same terms as every other run: a DAPT checkpoint without a manifest does not
exist either.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import REVISION2, DataConfig, ModelConfig

CHECKPOINTS = REVISION2 / "checkpoints"


@dataclass(frozen=True)
class DaptConfig:
    """The paper's DAPT budget, not the ablation notebook's capped one."""

    n_smiles: int = 1_000_000
    epochs: int = 1
    mlm_probability: float = 0.15
    batch_size: int = 64
    lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_frac: float = 0.06
    max_len: int = 128
    max_steps: int | None = None  # the notebook's 5000 cap, for comparison
    amp_dtype: str = "bf16"
    seed: int = 42

    def tag(self) -> str:
        """Short stable id, so a checkpoint's directory names its budget."""
        h = hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:8]
        n = f"{self.n_smiles // 1000}k"
        cap = f"_cap{self.max_steps}" if self.max_steps else ""
        return f"dapt_{n}_e{self.epochs}{cap}_{h}"


def path_for(cfg: DaptConfig) -> Path:
    return CHECKPOINTS / cfg.tag()


def is_built(cfg: DaptConfig) -> bool:
    """A checkpoint counts as built only if its manifest landed."""
    p = path_for(cfg)
    return (p / "manifest.json").exists() and (p / "config.json").exists()


def load_smiles(cfg: DaptConfig, dcfg: DataConfig | None = None) -> list[str]:
    """SMILES for MLM, drawn from the full parquet rather than the proxy corpus.

    Deliberately not the experiment corpus: DAPT is unsupervised, so it should
    see the library broadly, and reusing the proxy's 500k molecules would both
    shrink the budget and couple the encoder to the supervised split. Drawn
    with a fixed seed so the checkpoint is reproducible.
    """
    import pyarrow.parquet as pq

    from . import SMILES_COL
    from .data import _resolve_path

    pf = pq.ParquetFile(_resolve_path(dcfg or DataConfig()))
    rng = np.random.default_rng(cfg.seed)
    # The parquet is ordered by building block, so a head slice shares nearly
    # every BB; stride across row groups instead (same reasoning as selftest).
    groups = list(range(pf.num_row_groups))
    rng.shuffle(groups)
    seen: set[str] = set()
    out: list[str] = []
    for g in groups:
        tbl = pf.read_row_group(g, columns=[SMILES_COL])
        for s in tbl.column(SMILES_COL).to_pylist():
            if s not in seen:
                seen.add(s)
                out.append(s)
        if len(out) >= cfg.n_smiles:
            break
    rng.shuffle(out)
    return out[: cfg.n_smiles]


def build(cfg: DaptConfig | None = None, mcfg: ModelConfig | None = None,
          force: bool = False) -> Path:
    """Run MLM and write the checkpoint. Returns its directory."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    from transformers import DataCollatorForLanguageModeling, get_linear_schedule_with_warmup

    from .manifest import RunManifest

    cfg = cfg or DaptConfig()
    mcfg = mcfg or ModelConfig()
    out = path_for(cfg)
    if is_built(cfg) and not force:
        print(f"[dapt] already built: {out}")
        return out

    t0 = time.time()
    print(f"[dapt] loading {cfg.n_smiles:,} SMILES ...", flush=True)
    smiles = load_smiles(cfg)
    print(f"[dapt] got {len(smiles):,} unique SMILES", flush=True)

    tok = AutoTokenizer.from_pretrained(mcfg.base_model)
    model = AutoModelForMaskedLM.from_pretrained(mcfg.base_model)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).train()

    class _DS(Dataset):
        def __len__(self) -> int:
            return len(smiles)

        def __getitem__(self, i: int) -> dict:
            enc = tok(smiles[i], truncation=True, max_length=cfg.max_len)
            return {k: enc[k] for k in ("input_ids", "attention_mask")}

    collate = DataCollatorForLanguageModeling(
        tokenizer=tok, mlm=True, mlm_probability=cfg.mlm_probability
    )
    torch.manual_seed(cfg.seed)
    dl = DataLoader(_DS(), batch_size=cfg.batch_size, shuffle=True,
                    collate_fn=collate, num_workers=0)

    total = len(dl) * cfg.epochs if cfg.max_steps is None else min(
        cfg.max_steps, len(dl) * cfg.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(total * cfg.warmup_frac), total)
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[cfg.amp_dtype]
    use_amp = dev.type == "cuda" and amp is not torch.float32

    man = RunManifest(
        exp_id="DAPT", run_id=cfg.tag(), variant="MLM",
        note=f"domain-adaptive MLM, {cfg.n_smiles:,} SMILES x {cfg.epochs} epoch(s)",
        config={"dapt": asdict(cfg), "model": mcfg.__dict__},
        seed=cfg.seed, split_id="n/a (unsupervised)",
    )
    man.row_counts = {"n_smiles": len(smiles), "n_steps_planned": total}

    step, losses, log_every = 0, [], max(1, total // 40)
    from .progress import fmt_hms, progress_bar

    for ep in range(cfg.epochs):
        for batch in dl:
            batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=dev.type, dtype=amp, enabled=use_amp):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            step += 1
            if step % log_every == 0 or step == total:
                mean = float(np.mean(losses[-log_every:]))
                el = time.time() - t0
                print(f"  {progress_bar(step, total, f'MLM loss={mean:.4f}')} "
                      f"elapsed {fmt_hms(el)}", flush=True)
            if cfg.max_steps is not None and step >= cfg.max_steps:
                break
        if cfg.max_steps is not None and step >= cfg.max_steps:
            break

    out.mkdir(parents=True, exist_ok=True)
    # Save the *base* encoder, not the MLM head: load_encoder calls
    # AutoModel.from_pretrained, which wants a plain encoder directory.
    model.base_model.save_pretrained(out)
    tok.save_pretrained(out)
    man.extra = {
        "n_steps_run": step,
        "final_mlm_loss_mean_last_200": float(np.mean(losses[-200:])) if losses else None,
        "first_mlm_loss_mean_first_200": float(np.mean(losses[:200])) if losses else None,
        "encoder_saved": "base_model only (AutoModel-loadable)",
    }
    man.write(out / "manifest.json")
    print(f"[dapt] wrote {out}  ({fmt_hms(time.time() - t0)}, {step:,} steps)")
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Build a DAPT checkpoint")
    p.add_argument("--smiles", type=int, default=DaptConfig.n_smiles,
                   help="number of unique SMILES (paper: 1,000,000)")
    p.add_argument("--epochs", type=int, default=DaptConfig.epochs)
    p.add_argument("--max-steps", type=int, default=None,
                   help="cap steps; the ablation notebook used 5000")
    p.add_argument("--batch-size", type=int, default=DaptConfig.batch_size)
    p.add_argument("--force", action="store_true", help="rebuild if present")
    p.add_argument("--where", action="store_true",
                   help="print the checkpoint path for this config and exit")
    a = p.parse_args(argv)

    cfg = DaptConfig(n_smiles=a.smiles, epochs=a.epochs, max_steps=a.max_steps,
                     batch_size=a.batch_size)
    if a.where:
        print(path_for(cfg), "(built)" if is_built(cfg) else "(not built)")
        return 0
    build(cfg, force=a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
