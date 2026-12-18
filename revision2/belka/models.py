"""Model factory: the submitted hybrid and every ablation / baseline variant.

One factory function, ``build_model``, so that an ablation is a *config
change* rather than a second copy of the architecture. The submitted model is
the default:

    ChemBERTa + MeanAttnPool (2x768) || ECFP4-MLP (256) || BB-embed-MLP (128)
      -> concat 1920 -> LayerNorm -> 512 -> 3

Variants are expressed by flipping ``ModelConfig.use_smiles/use_fp/use_bb``
and ``fusion``. ``SMILES_only``, ``ECFP_only`` and ``BB_only`` are therefore
the same code path with two switches off, which removes the class of bug that
invalidated the submitted SMILES-only baseline: it used CLS pooling while the
full model used MeanAttnPool, so the comparison measured the pooling change,
not the branch.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .config import ModelConfig

# Variant name -> ModelConfig overrides. This table *is* the E4 ablation family.
VARIANTS: dict[str, dict[str, Any]] = {
    "FULL": {},
    "w/o_FP": {"use_fp": False},
    "w/o_BB": {"use_bb": False},
    "w/o_DAPT": {"use_dapt": False},
    "SMILES_only": {"use_fp": False, "use_bb": False},
    "ECFP_only": {"use_smiles": False, "use_bb": False},
    "BB_only": {"use_smiles": False, "use_fp": False},
    "ECFP+ChemBERTa": {"use_bb": False},
    "ECFP+BB": {"use_smiles": False},
    "BB_permuted": {"permute_bb_ids": True},
    "fusion_late": {"fusion": "late"},
    "fusion_gated": {"fusion": "gated"},
    "fusion_xattn": {"fusion": "xattn"},
}


class MeanAttnPool(nn.Module):
    """Concatenated mean-pool and attention-pool over token states -> (B, 2H)."""

    def __init__(self, hidden: int):
        super().__init__()
        self.attn = nn.Linear(hidden, 1)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        maskf = mask.unsqueeze(-1).to(h.dtype)
        mean = (h * maskf).sum(1) / torch.clamp(maskf.sum(1), min=1.0)
        # -1e4, not finfo.min: the latter overflows when autocast makes the
        # scores bf16, and -1e4 is what the submitted model used.
        scores = self.attn(h).squeeze(-1).masked_fill(mask == 0, -1e4)
        w = torch.softmax(scores, dim=1).unsqueeze(-1)
        return torch.cat([mean, (h * w).sum(1)], dim=1)


class GatedFusion(nn.Module):
    """FiLM-style gating: each branch scales the others' contribution."""

    def __init__(self, dims: list[int], out_dim: int):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(d, out_dim) for d in dims])
        self.gate = nn.Linear(sum(dims), len(dims) * out_dim)
        self.out_dim, self.n = out_dim, len(dims)

    def forward(self, parts: list[torch.Tensor]) -> torch.Tensor:
        g = torch.sigmoid(self.gate(torch.cat(parts, dim=1)))
        g = g.view(-1, self.n, self.out_dim)
        stacked = torch.stack([p(x) for p, x in zip(self.proj, parts)], dim=1)
        return (stacked * g).sum(1)


class XAttnFusion(nn.Module):
    """Treat branches as a length-N sequence and let them attend to each other."""

    def __init__(self, dims: list[int], out_dim: int, n_heads: int = 4):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(d, out_dim) for d in dims])
        self.attn = nn.MultiheadAttention(out_dim, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, parts: list[torch.Tensor]) -> torch.Tensor:
        seq = torch.stack([p(x) for p, x in zip(self.proj, parts)], dim=1)
        out, _ = self.attn(seq, seq, seq)
        return self.norm(seq + out).mean(1)


class BelkaHybrid(nn.Module):
    """The submitted architecture, with every branch independently switchable."""

    def __init__(self, cfg: ModelConfig, encoder: nn.Module | None, bb_vocab_size: int):
        super().__init__()
        self.cfg = cfg
        dims: list[int] = []

        self.encoder = encoder if cfg.use_smiles else None
        if cfg.use_smiles:
            if encoder is None:
                raise ValueError("use_smiles=True requires an encoder")
            h = encoder.config.hidden_size
            self.pool = MeanAttnPool(h)
            dims.append(2 * h)

        if cfg.use_bb:
            self.bb_emb = nn.Embedding(bb_vocab_size, cfg.bb_emb_dim, padding_idx=0)
            self.bb_proj = nn.Sequential(
                nn.Linear(cfg.bb_emb_dim, cfg.bb_proj_dim), nn.ReLU(), nn.Dropout(cfg.dropout)
            )
            dims.append(cfg.bb_proj_dim)

        if cfg.use_fp:
            self.fp_proj = nn.Sequential(
                nn.Linear(cfg.fp_bits, 512), nn.ReLU(), nn.Dropout(cfg.dropout),
                nn.Linear(512, cfg.fp_proj_dim), nn.ReLU(), nn.Dropout(cfg.dropout),
            )
            dims.append(cfg.fp_proj_dim)

        if not dims:
            raise ValueError("at least one branch must be enabled")
        self.branch_dims = dims

        if cfg.fusion == "early":
            fused_dim = sum(dims)
            self.fuse = None
        elif cfg.fusion == "late":
            # Per-branch heads with learned scalar weights.
            self.branch_heads = nn.ModuleList(
                [nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.n_targets)) for d in dims]
            )
            self.branch_w = nn.Parameter(torch.zeros(len(dims)))
            fused_dim = None
        elif cfg.fusion == "gated":
            self.fuse = GatedFusion(dims, cfg.head_hidden)
            fused_dim = cfg.head_hidden
        elif cfg.fusion == "xattn":
            self.fuse = XAttnFusion(dims, cfg.head_hidden)
            fused_dim = cfg.head_hidden
        else:
            raise ValueError(f"unknown fusion {cfg.fusion!r}")

        if fused_dim is not None:
            self.head = nn.Sequential(
                nn.LayerNorm(fused_dim),
                nn.Dropout(cfg.head_dropout),
                nn.Linear(fused_dim, cfg.head_hidden),
                nn.ReLU(),
                nn.Dropout(cfg.head_dropout),
                nn.Linear(cfg.head_hidden, cfg.n_targets),
            )

    def branches(self, input_ids=None, attention_mask=None, fp_bits=None, bb_ids=None):
        """Return the per-branch embeddings, for E8's representation analysis."""
        parts: list[torch.Tensor] = []
        names: list[str] = []
        if self.cfg.use_smiles:
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            parts.append(self.pool(h, attention_mask))
            names.append("smiles")
        if self.cfg.use_bb:
            parts.append(self.bb_proj(self.bb_emb(bb_ids).mean(1)))
            names.append("bb")
        if self.cfg.use_fp:
            parts.append(self.fp_proj(fp_bits))
            names.append("fp")
        return parts, names

    def forward(self, input_ids=None, attention_mask=None, fp_bits=None, bb_ids=None):
        parts, _ = self.branches(input_ids, attention_mask, fp_bits, bb_ids)
        if self.cfg.fusion == "late":
            logits = torch.stack([h(p) for h, p in zip(self.branch_heads, parts)], dim=0)
            w = torch.softmax(self.branch_w, dim=0).view(-1, 1, 1)
            return (logits * w).sum(0), torch.cat(parts, dim=1)
        fused = torch.cat(parts, dim=1) if self.fuse is None else self.fuse(parts)
        return self.head(fused), fused


class ECFPMLP(nn.Module):
    """ECFP-only MLP baseline, matched in capacity to the hybrid's FP branch."""

    def __init__(self, fp_bits: int = 2048, hidden: int = 512, n_targets: int = 3, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(fp_bits, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_targets),
        )

    def forward(self, input_ids=None, attention_mask=None, fp_bits=None, bb_ids=None):
        return self.net(fp_bits), None


def load_encoder(cfg: ModelConfig, dapt_path: str | None = None) -> tuple[Any, str]:
    """Load ChemBERTa, optionally from a DAPT (domain-adapted MLM) checkpoint.

    Returns the encoder *and the source it came from*, because the previous
    signature let a run claim DAPT it never did: ``use_dapt=True`` with no
    ``dapt_path`` silently fell back to the stock checkpoint, and the manifest
    recorded ``use_dapt: True`` regardless. Every E1/E2/E6 run in this
    campaign went out that way. The arms were internally consistent, so their
    comparisons hold, but the manifests were wrong about what was built, and a
    manifest that can be wrong is worth nothing.

    The caller writes the returned string into the manifest, so the record is
    of what loaded rather than of what was requested.
    """
    from transformers import AutoModel

    if cfg.use_dapt and not dapt_path:
        print("[WARN] use_dapt=True but no DAPT checkpoint was supplied; loading "
              f"the stock {cfg.base_model}. This run is NOT domain-adapted. "
              "Build a checkpoint with `python -m belka.dapt` first.", flush=True)
        src, how = cfg.base_model, "stock (DAPT requested but unavailable)"
    elif cfg.use_dapt:
        src, how = dapt_path, f"DAPT checkpoint {dapt_path}"
    else:
        src, how = cfg.base_model, "stock (DAPT disabled for this variant)"
    return AutoModel.from_pretrained(src), how


def build_model(
    variant: str = "FULL",
    cfg: ModelConfig | None = None,
    bb_vocab_size: int = 1147,
    dapt_path: str | None = None,
) -> tuple[nn.Module, ModelConfig, str]:
    """Single factory for every architecture in the campaign.

    Returns the model, the resolved config, and the encoder source, so the
    manifest records what was actually built rather than what was requested.
    """
    base = cfg or ModelConfig()
    if variant not in VARIANTS and variant not in ("ECFP_MLP",):
        raise ValueError(f"unknown variant {variant!r}; known: {sorted(VARIANTS)}")
    if variant == "ECFP_MLP":
        return ECFPMLP(base.fp_bits, base.head_hidden, base.n_targets), base, "n/a (no encoder)"

    resolved = ModelConfig(**{**base.__dict__, **VARIANTS[variant]})
    if resolved.use_smiles:
        encoder, enc_src = load_encoder(resolved, dapt_path)
    else:
        encoder, enc_src = None, "n/a (SMILES branch disabled)"
    return BelkaHybrid(resolved, encoder, bb_vocab_size), resolved, enc_src


def count_params(model: nn.Module) -> dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"n_params_M": round(total / 1e6, 3), "n_trainable_M": round(trainable / 1e6, 3)}
