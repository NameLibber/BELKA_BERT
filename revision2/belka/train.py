"""One config-driven training loop for every experiment.

Properties the campaign requires of this file:

*   **Resumable.** Checkpoints land every epoch and ``resume=True`` picks up
    where it stopped, because the operator will interrupt.
*   **Length-bucketed.** Batches are truncated to their own longest sequence
    rather than to ``max_len``. On this corpus (mean 54.7 tokens, max 92,
    ``max_len=128``) that is a measured 513.3 vs 261.6 samples/s at the
    paper's batch size 32 -- a 2x speedup at *identical* hyperparameters.
    Bucketing is applied within shuffled pools, not globally, so batch
    composition stays close to i.i.d.; and it is applied identically to every
    arm so it cannot become a confound.
*   **Per-epoch val metrics in the manifest**, so learning curves are
    reconstructible without re-running.
*   **Early stopping on val ``AP_lift``**, not raw AP, because AP is not
    comparable across the prevalence regimes E3 varies.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from . import PROTEINS
from .config import ExpConfig, MetricConfig, TrainConfig
from .manifest import RunManifest
from .metrics import evaluate
from .order import ORDER_FILENAME
from .order import eval_row_order as _eval_row_order
from .models import build_model, count_params

_AMP = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class BelkaDataset(Dataset):
    """Memmap-backed; returns raw arrays and lets ``collate`` do the padding."""

    def __init__(self, ids, am, fp_packed, bb_ids, labels, indices):
        self.ids, self.am, self.fp, self.bb = ids, am, fp_packed, bb_ids
        self.y = labels
        self.idx = np.asarray(indices)
        self.lengths = np.asarray(am[self.idx].sum(axis=1)).astype(np.int32)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int) -> dict[str, Any]:
        j = self.idx[i]
        return {
            "input_ids": self.ids[j],
            "attention_mask": self.am[j],
            "fp_packed": self.fp[j],
            "bb_ids": self.bb[j],
            "labels": self.y[j],
            "length": int(self.lengths[i]),
        }


def collate(items: list[dict]) -> dict[str, torch.Tensor]:
    """Truncate the batch to its own longest sequence, rounded up to 8."""
    m = max(1, max(it["length"] for it in items))
    m = min(len(items[0]["attention_mask"]), ((m + 7) // 8) * 8)
    fp = np.unpackbits(np.stack([it["fp_packed"] for it in items]), axis=1)
    return {
        "input_ids": torch.as_tensor(np.stack([it["input_ids"][:m] for it in items]), dtype=torch.long),
        "attention_mask": torch.as_tensor(np.stack([it["attention_mask"][:m] for it in items]), dtype=torch.long),
        "fp_bits": torch.as_tensor(fp, dtype=torch.float32),
        "bb_ids": torch.as_tensor(np.stack([it["bb_ids"] for it in items]), dtype=torch.long),
        "labels": torch.as_tensor(np.stack([it["labels"] for it in items]), dtype=torch.float32),
    }


class LengthBucketSampler(torch.utils.data.Sampler):
    """Shuffled-pool length bucketing.

    Global length sorting would correlate batch composition with molecule size
    for the whole epoch. Sorting only *within* a shuffled pool of
    ``pool_batches`` batches keeps nearly all of the padding saving while
    leaving batch order and membership close to random.
    """

    def __init__(self, lengths: np.ndarray, batch_size: int, pool_batches: int = 50, seed: int = 42, shuffle: bool = True):
        self.lengths, self.bs, self.pool = lengths, batch_size, max(1, pool_batches)
        self.seed, self.shuffle, self.epoch = seed, shuffle, 0
        # The dataset rows this sampler emitted, in emission order, set on every
        # __iter__. Predictions come back in this order, so recording it here
        # makes the order ground truth rather than something an analysis has to
        # recompute from lengths and hope it got right. See belka.order.
        self.last_order: np.ndarray | None = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        n = len(self.lengths)
        order = np.arange(n)
        if self.shuffle:
            np.random.default_rng(self.seed + self.epoch).shuffle(order)
        pool_size = self.bs * self.pool
        batches: list[np.ndarray] = []
        for s in range(0, n, pool_size):
            chunk = order[s : s + pool_size]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            batches.extend(chunk[i : i + self.bs] for i in range(0, len(chunk), self.bs))
        if self.shuffle:
            np.random.default_rng(self.seed + self.epoch + 1).shuffle(batches)
        self.last_order = (
            np.concatenate(batches) if batches else np.arange(0, dtype=int)
        )
        return iter([b.tolist() for b in batches])

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.bs)


# Re-exported so existing callers keep working; the implementation lives in
# belka.order, which imports no torch, so a CPU-only box can repair an
# analysis. Length bucketing is applied to the val and test loaders as well as
# train (only ``shuffle`` differs), so predictions come back **permuted**:
# metrics computed from the saved probs/labels pair are still correct, because
# permuting both alike leaves AP untouched, but any join to a third array
# indexed by dataset position must map back first. train_run writes the
# emitted order to test_row_order.npy so that mapping needs no guesswork.
eval_row_order = _eval_row_order


def make_pos_weight(y: np.ndarray, cfg: TrainConfig, device) -> torch.Tensor | None:
    if not cfg.use_pos_weight or cfg.pos_weight_mode == "none":
        return None
    pos = y.sum(axis=0).astype(np.float64)
    neg = len(y) - pos
    ratio = neg / np.clip(pos, 1.0, None)
    w = np.sqrt(ratio) if cfg.pos_weight_mode == "sqrt" else ratio
    return torch.tensor(np.clip(w, 1.0, cfg.pos_weight_clip), dtype=torch.float32, device=device)


def make_loss(pos_weight, lam: float):
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def loss_fn(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        base = bce(logits, y)
        if lam == 0.0:
            return base
        # Promiscuity term: penalise predicted label-count drifting from true.
        reg = ((torch.sigmoid(logits).sum(1) - y.sum(1)) ** 2).mean()
        return base + lam * reg

    return loss_fn


def _loader(ds: BelkaDataset, cfg: TrainConfig, shuffle: bool) -> DataLoader:
    if cfg.length_bucketing:
        sampler = LengthBucketSampler(ds.lengths, cfg.batch_size, cfg.bucket_pool_batches, cfg.seed, shuffle)
        return DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=cfg.num_workers)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle, collate_fn=collate, num_workers=cfg.num_workers)


@torch.no_grad()
def predict(model, loader, device, amp_dtype) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_all, y_all = [], []
    for batch in loader:
        with torch.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda" and amp_dtype != torch.float32)):
            logits, _ = model(
                batch["input_ids"].to(device, non_blocking=True),
                batch["attention_mask"].to(device, non_blocking=True),
                batch["fp_bits"].to(device, non_blocking=True),
                batch["bb_ids"].to(device, non_blocking=True),
            )
        logits_all.append(logits.float().cpu().numpy())
        y_all.append(batch["labels"].numpy())
    return np.concatenate(logits_all), np.concatenate(y_all)


def fit_temperature(logits: np.ndarray, y: np.ndarray, max_iter: int = 200) -> np.ndarray:
    """Per-target temperature scaling, fitted on VALIDATION logits only."""
    t = torch.ones(logits.shape[1], requires_grad=True)
    lg = torch.tensor(logits, dtype=torch.float32)
    yy = torch.tensor(y, dtype=torch.float32)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=max_iter)
    bce = nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = bce(lg / t.clamp(min=1e-2), yy)
        loss.backward()
        return loss

    opt.step(closure)
    return t.detach().clamp(min=1e-2).numpy()


def _unfreeze_last_k(model, k: int) -> None:
    enc = getattr(model, "encoder", None)
    if enc is None:
        return
    for p in enc.parameters():
        p.requires_grad = False
    layers = None
    for attr in ("encoder", "roberta", "bert"):
        node = getattr(enc, attr, None)
        if node is not None:
            layers = getattr(getattr(node, "encoder", node), "layer", None)
            if layers is not None:
                break
    if layers is None:
        for p in enc.parameters():
            p.requires_grad = True
        return
    for layer in list(layers)[-k:]:
        for p in layer.parameters():
            p.requires_grad = True


def train_run(
    exp: ExpConfig,
    arrays: dict[str, Any],
    split_meta: dict[str, Any],
    bb_vocab_size: int,
    dapt_path: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Train one run end to end and return its metric row.

    ``arrays`` holds ``ids, am, fp, bb, y`` plus ``train_idx/val_idx/test_idx``.
    """
    tcfg, mcfg = exp.train, exp.metrics
    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_dtype = _AMP[tcfg.amp_dtype] if dev.type == "cuda" else torch.float32

    model, resolved, encoder_source = build_model(
        exp.variant, exp.model, bb_vocab_size, dapt_path
    )
    model.to(dev)

    ds = {
        k: BelkaDataset(arrays["ids"], arrays["am"], arrays["fp"], arrays["bb"], arrays["y"], arrays[f"{k}_idx"])
        for k in ("train", "val", "test")
    }
    loaders = {k: _loader(v, tcfg, shuffle=(k == "train")) for k, v in ds.items()}

    y_tr = arrays["y"][arrays["train_idx"]]
    pos_weight = make_pos_weight(y_tr, tcfg, dev)
    loss_fn = make_loss(pos_weight, tcfg.lambda_promiscuity)

    man = RunManifest(
        exp_id=exp.exp_id, run_id=exp.run_id, config=exp.to_dict(), seed=tcfg.seed,
        split_id=exp.split.split_id, variant=exp.variant, note=exp.note,
        row_counts={f"n_{k}": len(v) for k, v in ds.items()},
    )
    man.extra["split_meta"] = split_meta
    man.extra["params"] = count_params(model)
    man.extra["pos_weight"] = None if pos_weight is None else pos_weight.tolist()
    man.extra["resolved_model_config"] = resolved.__dict__
    # What the encoder actually loaded from, not what the config asked for.
    # ``use_dapt: True`` with no checkpoint is a silent fallback to stock
    # weights, and before this was recorded every run in the campaign claimed
    # DAPT it had not done.
    man.extra["encoder_source"] = encoder_source
    man.prevalence = {
        "train_micro": float(y_tr.mean()),
        "val_micro": float(arrays["y"][arrays["val_idx"]].mean()),
        "test_micro": float(arrays["y"][arrays["test_idx"]].mean()),
    }

    ckpt_dir = exp.run_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "last.pt"
    best_path = ckpt_dir / "best.pt"

    phases = [("A", tcfg.epochs_head, False)]
    if tcfg.do_finetune:
        phases.append(("B", tcfg.epochs_finetune, True))

    start_phase, start_epoch, best, bad = 0, 0, -np.inf, 0
    if tcfg.resume and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(state["model"])
        start_phase, start_epoch = state["phase_i"], state["epoch"]
        best, bad = state["best"], state["bad"]
        man.epoch_metrics = state.get("epoch_metrics", [])
        print(f"[resume] phase {start_phase} epoch {start_epoch} best={best:.5f}", flush=True)

    stop = False
    for pi, (name, n_epochs, finetune) in enumerate(phases):
        if pi < start_phase or stop:
            continue
        if finetune:
            _unfreeze_last_k(model, tcfg.unfreeze_last_k)
        else:
            # ``encoder`` is set but None for the encoder-free arms
            # (ECFP_only, BB_only), so a getattr default never fires: the
            # attribute exists. Those arms were unreachable until E4 -- every
            # earlier experiment ran FULL -- which is why this surfaced only
            # on E4's sixth run.
            enc = getattr(model, "encoder", None)
            if enc is not None:
                for p in enc.parameters():
                    p.requires_grad = False

        head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
        enc_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
        groups = [{"params": head_params, "lr": tcfg.lr_head}]
        if enc_params:
            groups.append({"params": enc_params, "lr": tcfg.lr_encoder})
        opt = torch.optim.AdamW(groups, weight_decay=tcfg.weight_decay)
        total = len(loaders["train"]) * n_epochs // max(1, tcfg.grad_accum)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[g["lr"] for g in groups], total_steps=max(1, total),
            pct_start=tcfg.warmup_frac, anneal_strategy="cos",
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

        for ep in range(start_epoch if pi == start_phase else 0, n_epochs):
            if hasattr(loaders["train"], "batch_sampler") and hasattr(loaders["train"].batch_sampler, "set_epoch"):
                loaders["train"].batch_sampler.set_epoch(ep + pi * 100)
            model.train()
            t0, seen, run_loss = time.time(), 0, 0.0
            for step, batch in enumerate(loaders["train"]):
                with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda" and amp_dtype != torch.float32)):
                    logits, _ = model(
                        batch["input_ids"].to(dev, non_blocking=True),
                        batch["attention_mask"].to(dev, non_blocking=True),
                        batch["fp_bits"].to(dev, non_blocking=True),
                        batch["bb_ids"].to(dev, non_blocking=True),
                    )
                loss = loss_fn(logits.float(), batch["labels"].to(dev, non_blocking=True)) / tcfg.grad_accum
                if amp_dtype == torch.float16:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                if (step + 1) % tcfg.grad_accum == 0:
                    if amp_dtype == torch.float16:
                        scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], tcfg.max_grad_norm)
                    if amp_dtype == torch.float16:
                        scaler.step(opt); scaler.update()
                    else:
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                    if sched.last_epoch < total - 1:
                        sched.step()
                run_loss += float(loss.detach()) * tcfg.grad_accum
                seen += len(batch["labels"])

            elapsed = time.time() - t0
            vl, vy = predict(model, loaders["val"], dev, amp_dtype)
            vm = evaluate(vy, 1 / (1 + np.exp(-vl)), MetricConfig(**{**mcfg.__dict__, "n_bootstrap": 0}),
                          with_ci=False, strict=False)
            score = vm["micro_AP_lift"]
            man.log_epoch(phase=name, epoch=ep + 1, train_loss=run_loss / max(1, step + 1),
                          samples_per_sec=round(seen / elapsed, 1), epoch_sec=round(elapsed, 1),
                          val_AP_micro=vm["micro_AP"], val_AP_lift_micro=score,
                          val_prevalence=vm["micro_prevalence"])
            print(f"[{name}{ep + 1}] loss={run_loss / max(1, step + 1):.4f} "
                  f"val_AP={vm['micro_AP']:.4f} lift={score:.2f} "
                  f"{seen / elapsed:.0f} samp/s", flush=True)

            improved = score > best
            if improved:
                best, bad = score, 0
                torch.save({"model": model.state_dict()}, best_path)
            else:
                bad += 1
            torch.save({"model": model.state_dict(), "phase_i": pi, "epoch": ep + 1,
                        "best": best, "bad": bad, "epoch_metrics": man.epoch_metrics}, ckpt_path)
            if bad >= tcfg.early_stop_patience:
                print(f"[early-stop] no val AP_lift gain for {bad} epochs", flush=True)
                stop = True
                break
        start_epoch = 0

    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=dev, weights_only=False)["model"])

    vl, vy = predict(model, loaders["val"], dev, amp_dtype)
    temps = fit_temperature(vl, vy)
    man.extra["temperatures"] = temps.tolist()
    man.extra["val_ECE_pre"] = evaluate(vy, 1 / (1 + np.exp(-vl)), mcfg, with_ci=False, strict=False)["micro_ECE"]
    man.extra["val_ECE_post"] = evaluate(vy, 1 / (1 + np.exp(-vl / temps)), mcfg, with_ci=False, strict=False)["micro_ECE"]
    man.extra["temperature_note"] = "fitted on validation logits only"

    # Validation predictions, temperature-scaled exactly as the test ones are.
    # E5 needs these to fit a precision-targeted operating threshold without
    # touching the test set; fitting a threshold on test and then reporting
    # test metrics at it is the quiet version of the leakage this whole
    # campaign is about. Saved in the loader's emission order, which is
    # harmless here because the (probability, label) pairing is what a
    # threshold fit uses and that pairing is intact within the pass -- the
    # order file is written anyway so a row-wise join stays possible.
    val_probs = 1 / (1 + np.exp(-vl / temps))
    np.save(ckpt_dir / "val_probs.npy", val_probs)
    np.save(ckpt_dir / "val_labels.npy", vy)
    v_emitted = getattr(loaders["val"].batch_sampler, "last_order", None)
    if v_emitted is None:
        man.extra["val_row_order"] = "unavailable: val loader is not length-bucketed"
    else:
        v_emitted = np.asarray(v_emitted)
        if v_emitted.shape[0] != val_probs.shape[0]:
            raise RuntimeError(
                f"val sampler emitted {v_emitted.shape[0]} rows but "
                f"{val_probs.shape[0]} predictions were saved"
            )
        np.save(ckpt_dir / "val_row_order.npy", v_emitted)
        man.extra["val_row_order"] = "recorded in val_row_order.npy"

    tl, ty = predict(model, loaders["test"], dev, amp_dtype)
    probs = 1 / (1 + np.exp(-tl / temps))
    row = evaluate(ty, probs, mcfg, with_ci=True, strict=False)

    np.save(ckpt_dir / "test_probs.npy", probs)
    np.save(ckpt_dir / "test_labels.npy", ty)
    # The order the test sampler emitted, straight from the sampler. Saved so
    # downstream joins read the permutation instead of recomputing it; a
    # recomputation that silently drifted from the sampler is what made E1's
    # first paired bootstrap compare unrelated molecules.
    emitted = getattr(loaders["test"].batch_sampler, "last_order", None)
    if emitted is None:
        man.extra["test_row_order"] = "unavailable: test loader is not length-bucketed"
    else:
        emitted = np.asarray(emitted)
        if emitted.shape[0] != probs.shape[0]:
            raise RuntimeError(
                f"test sampler emitted {emitted.shape[0]} rows but {probs.shape[0]} "
                "predictions were saved; the loader and the prediction array "
                "disagree and nothing downstream can be aligned"
            )
        np.save(ckpt_dir / ORDER_FILENAME, emitted)
        man.extra["test_row_order"] = f"recorded in {ORDER_FILENAME}"
    man.extra["test_metrics"] = {k: v for k, v in row.items() if not isinstance(v, list)}
    man.write(ckpt_dir / "manifest.json")

    row.update(exp_id=exp.exp_id, run_id=exp.run_id, variant=exp.variant,
               split_id=exp.split.split_id, seed=tcfg.seed, note=exp.note,
               **man.row_counts if hasattr(man, "row_counts") else {})
    return row
