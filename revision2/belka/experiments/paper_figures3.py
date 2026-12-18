"""Mechanism figures: why the ladder does what it does.

`paper_figures2` shows what moves across the ladder. These four show the
machinery underneath it --- how performance depends on block novelty within a
single rung, where an external score actually lands, whether a better fusion
mechanism recovers anything, and what each component of the architecture is
worth once the split constrains it.

All four come from CSVs already on disk. None required a new training run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import base_parser
from .paper_figures import GRID, INK, INK_MUTED, RUNG_TICK, RUNGS, _read, _style
from .paper_figures2 import (ARM_C, ARM_L, CAT, RUNG_C, _fig, _footnote,
                             _panel_tag, _save)

PROT_C = {"BRD4": CAT[0], "HSA": CAT[1], "sEH": CAT[2]}


# ---------------------------------------------------------------- figure 9
def fig_transfer_curve(cname: str):
    """Within one rung, how does performance depend on block familiarity?

    The ladder varies familiarity BETWEEN rungs. This varies it WITHIN one,
    which separates two readings: either the harder rungs are harder for some
    global reason, or every model is simply worse on molecules whose blocks
    it has not seen.

    Two things to get right here, both of which caught an earlier draft.

    The axis is a SIMILARITY, not a novelty, despite E11's column being named
    `mean_novelty`: it is the minimum over a molecule's three blocks of that
    block's maximum Tanimoto to any trained block, so 1.0 means every block
    was familiar and small values mean the molecule contains something the
    model has not seen. Labelling it "novelty" inverts the plot's meaning.

    And the relationship is not monotone. It trends the right way -- at S3 the
    deep arm's rank correlation between familiarity and lift is about +0.66
    over the ten quantile bins -- but the bins are noisy and a reader should
    see that rather than be told the curve is clean. The correlation is
    computed from the data and printed on the panel rather than asserted.
    """
    d = _read("E11_transfer_curve.csv")
    if d is None:
        return None
    d = d[d.corpus == cname] if "corpus" in d.columns else d
    if d.empty:
        return None

    rungs = [r for r in ("S3", "S4") if r in set(d.split_id)]
    plt, fig, axes = _fig(1, max(len(rungs), 1), w=7.6, h=3.4, squeeze=False)
    axes = axes[0]
    for ax, sid, tag in zip(axes, rungs, "AB"):
        _style(ax)
        _panel_tag(ax, tag)
        g = d[d.split_id == sid]
        rhos: list[str] = []
        for arm in ("deep", "lightgbm", "logreg"):
            ga = g[g.arm == arm]
            if ga.empty:
                continue
            m = ga.groupby("bin_index").agg(
                x=("mean_novelty", "mean"), y=("micro_AP_lift", "mean"),
                n=("n_molecules", "sum")).sort_index()
            # Bin 0 is the all-blocks-seen population, which sits at
            # similarity 1.0 by definition and is not part of the quantile
            # sweep. Joining it to the quantile bins in index order draws a
            # line back across the whole axis.
            q = m[m.index > 0].sort_values("x")
            ax.plot(q.x, q.y, "-o", lw=2.0, ms=6, color=ARM_C[arm],
                    label=ARM_L[arm], zorder=3)
            if 0 in m.index:
                ax.scatter([m.loc[0, "x"]], [m.loc[0, "y"]], s=80, marker="*",
                           color=ARM_C[arm], zorder=4)
            if len(q) > 2:
                rho = q.x.corr(q.y, method="spearman")
                rhos.append(f"{ARM_L[arm].split()[0]} $\\rho$={rho:+.2f}")
        ax.axhline(1.0, color=INK_MUTED, lw=1.2, ls="--", zorder=2)
        # The correlations go in the x-label, under the axis, where nothing
        # can be drawn over them. They must be appended AFTER the label is
        # set: an earlier version wrote them first and the next line silently
        # replaced the whole label, so the figure shipped without them.
        xlab = ("block familiarity: min over the molecule's blocks\n"
                "of max Tanimoto to a trained block")
        if rhos:
            # One per line. Three on one line is wider than a panel and
            # ran into the neighbouring one.
            xlab += "\nrank correlation across bins\n" + "\n".join(rhos)
        ax.set_xlabel(xlab, fontsize=8, color=INK_MUTED)
        ax.set_ylabel("micro-AP lift over prevalence", fontsize=8,
                      color=INK_MUTED)
        ax.set_title({"S3": "S3  $\\geq$1 block held out",
                      "S4": "S4  all 3 blocks held out"}.get(sid, sid),
                     fontsize=9, color=INK, loc="left", pad=28)
    axes[0].legend(frameon=False, fontsize=7.5, labelcolor=INK_MUTED,
                   loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3,
                   columnspacing=1.0, handlelength=1.2)
    fig.text(0.5, -0.06, "dashed line: prevalence, which average precision "
             "cannot fall below.   star: the all-blocks-seen population, "
             "which sits at familiarity 1.0 by definition.",
             ha="center", fontsize=7, color=INK_MUTED)
    return _save(plt, fig, "transfer_curve.pdf")


# --------------------------------------------------------------- figure 10
def fig_anchor(cname: str):
    """Which rung does an external, held-by-someone-else score land on?

    The internal ladder is ours; the competition's private test set is not,
    and it was scored after our predictions were written. If the ladder means
    anything, the external score should sit at the rung whose construction
    matches the external set's -- blocks withheld -- and nowhere near the
    random rung.
    """
    d = _read("E10_ladder_verdict.csv")
    if d is None or d.empty:
        return None
    arm = "full3M" if "full3M" in set(d.arm) else sorted(set(d.arm))[0]
    g = d[d.arm == arm].copy()
    order = [r for r in RUNGS if r in set(g.rung)]
    g = g.set_index("rung").loc[order]
    xs = np.arange(len(order))

    plt, fig, ax = _fig(w=5.8, h=3.6)
    _style(ax)
    lo = (g.rung_macro_AP - g.rung_macro_min).clip(lower=0)
    hi = (g.rung_macro_max - g.rung_macro_AP).clip(lower=0)
    ax.errorbar(xs, g.rung_macro_AP, yerr=[lo, hi], fmt="o", ms=9,
                color=CAT[0], ecolor=CAT[0], elinewidth=2, capsize=4,
                zorder=3, label="our rung (macro-AP, range over seeds)")
    official = float(g.official_private_AP.iloc[0])
    ax.axhline(official, color=CAT[1], lw=2.0, ls="--", zorder=2,
               label=f"official private score ({official:.4f})")
    ax.set_xticks(xs)
    ax.set_xticklabels([RUNG_TICK[RUNGS.index(r)] for r in order], fontsize=7.5)
    ax.set_ylabel("macro-AP", fontsize=8, color=INK_MUTED)
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK_MUTED,
              loc="upper right")
    # Name the rung the external score actually matches, from the table's own
    # verdict column rather than by eye.
    if "closest_rung_for_arm" in g.columns:
        hit = g[g.closest_rung_for_arm.astype(str).str.lower() == "true"]
        if len(hit):
            i = order.index(hit.index[0])
            ax.annotate("the external score lands here",
                        (xs[i], official), xytext=(0, 20),
                        textcoords="offset points", fontsize=7.5,
                        color=INK_MUTED, ha="center")
    ax.set_title("An external test set withholds building blocks. So does S4.",
                 fontsize=9, color=INK, loc="left")
    return _save(plt, fig, "anchor.pdf")


# --------------------------------------------------------------- figure 11
def fig_fusion(cname: str):
    """If complementary information were present, would a better mechanism find it?

    Three fusion mechanisms against plain concatenation at matched budget,
    in average precision and in calibration error. Nothing improves on
    concatenation, which is what one expects when there is little to combine.
    """
    d = _read("E8_representation_analysis.csv")
    if d is None:
        return None
    g = d[d.analysis == "fusion_vs_concat"].copy()
    if g.empty:
        return None
    lab = {"late": "late fusion", "gated": "gated fusion",
           "xattn": "cross-modal attention"}
    g["name"] = g.fusion.map(lambda v: lab.get(str(v), str(v)))
    g = g.sort_values("name")
    xs = np.arange(len(g))

    plt, fig, axes = _fig(1, 2, w=7.4, h=3.3)
    for ax, (col, per, lb, tag) in zip(axes, (
            ("delta_AP", "per_seed_delta_AP", "change in micro-AP vs concat", "A"),
            ("delta_ECE", None, "change in expected calibration error", "B"))):
        _style(ax)
        _panel_tag(ax, tag)
        vals = g[col].astype(float).to_numpy()
        # Direction of goodness differs between the panels: more AP is better,
        # less calibration error is better. Colour encodes "better than
        # concatenation", not the sign.
        better = vals > 0 if col == "delta_AP" else vals < 0
        ax.bar(xs, vals, width=0.55,
               color=[CAT[2] if b else CAT[1] for b in better], zorder=2)
        if per and per in g.columns:
            for i, s in enumerate(g[per].fillna("")):
                pts = [float(v) for v in str(s).split(";") if v.strip()]
                if pts:
                    ax.scatter(np.full(len(pts), xs[i]), pts, s=14,
                               color="white", edgecolor=INK_MUTED,
                               linewidth=0.6, zorder=4)
        ax.axhline(0, color=INK_MUTED, lw=1.2, zorder=3)
        # One seed sits far below the rest and, left unbounded, squashed four
        # bars into the top eighth of the panel. The axis is set from the bars
        # and the bulk of the points; anything outside is drawn on the
        # boundary as a triangle so it is visible without setting the scale.
        inside = [v for v in vals]
        for s_ in (g[per].fillna("") if per and per in g.columns else []):
            inside += [float(v) for v in str(s_).split(";") if v.strip()]
        if inside:
            import numpy as _np
            lo_q, hi_q = _np.quantile(inside, [0.08, 0.92])
            span = max(hi_q - lo_q, 1e-6)
            lo = min(min(vals), lo_q) - 0.35 * span
            hi = max(max(vals), hi_q) + 0.35 * span
            ax.set_ylim(lo, hi)
            for i, s_ in enumerate(g[per].fillna("")
                                   if per and per in g.columns else []):
                for v in [float(x) for x in str(s_).split(";") if x.strip()]:
                    if v < lo or v > hi:
                        ax.plot([xs[i]], [lo if v < lo else hi],
                                marker="v" if v < lo else "^", ms=6,
                                color=INK_MUTED, clip_on=False, zorder=5)
        ax.set_xticks(xs)
        ax.set_xticklabels(g.name, fontsize=7.5, rotation=18, ha="right")
        ax.set_ylabel(lb, fontsize=8, color=INK_MUTED)
    axes[0].set_title("performance", fontsize=9, color=INK, loc="left")
    axes[1].set_title("calibration", fontsize=9, color=INK, loc="left")
    _footnote(fig, "Green marks a result better than concatenation in that "
              "panel's own direction: higher average precision, lower "
              "calibration error. Open circles are per-seed values; a "
              "triangle on the axis is a seed beyond it.")
    return _save(plt, fig, "fusion.pdf")


# --------------------------------------------------------------- figure 12
def fig_ablations(cname: str):
    """What is each component worth once the split constrains the model?

    Every variant at S3, against the full model, with per-seed values. The
    single-branch arms are the informative ones: the fingerprint branch alone
    recovers most of the full model, and removing the SMILES encoder costs
    little.
    """
    d = _read("E4_ablations.csv")
    if d is None:
        return None
    d = d[d.run_id.astype(str).str.startswith(cname)]
    d = d[d.split_id == "S3"]
    if d.empty:
        return None
    # The arm, not the model variant: FULL, w/o_FT, w/o_pos_weight and
    # w/o_promisc_reg are all model variant FULL, and pivoting on variant
    # averaged all four into the bar every other arm is drawn against.
    arm = "ablation" if "ablation" in d.columns else "variant"
    piv = d.pivot_table(index="seed", columns=arm, values="micro_AP")
    if "FULL" not in piv.columns:
        return None
    order = [v for v in ("w/o_DAPT", "w/o_BB", "w/o_FP", "ECFP_only",
                         "SMILES_only", "BB_only") if v in piv.columns]
    lab = {"w/o_DAPT": "without domain pretraining", "w/o_BB": "without bb branch",
           "w/o_FP": "without fingerprint branch", "ECFP_only": "fingerprint only",
           "SMILES_only": "SMILES only", "BB_only": "building blocks only"}
    ys = np.arange(len(order))

    plt, fig, ax = _fig(w=6.4, h=0.46 * len(order) + 1.6)
    _style(ax)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.yaxis.grid(False)
    for i, v in enumerate(order):
        dd = (piv[v] - piv["FULL"]).dropna()
        m = float(dd.mean())
        unanimous = bool((dd > 0).all() or (dd < 0).all())
        ax.barh(ys[i], m, height=0.55,
                color=CAT[0] if unanimous else "#9aa4ad", zorder=2)
        ax.scatter(dd.values, np.full(len(dd), ys[i]), s=16, color="white",
                   edgecolor=INK_MUTED, linewidth=0.6, zorder=4)
    ax.axvline(0, color=INK_MUTED, lw=1.2, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab.get(v, v) for v in order], fontsize=8,
                       color=INK_MUTED)
    ax.set_xlabel("micro-AP relative to the full model, at S3", fontsize=8,
                  color=INK_MUTED)
    ax.set_title("Ablations at the block-disjoint rung", fontsize=9,
                 color=INK, loc="left")
    _footnote(fig, "Solid: every seed agrees on the sign. Grey: the seeds disagree. Open circles are per-seed values.")
    return _save(plt, fig, "ablations.pdf")



# --------------------------------------------------------------- figure 13
def fig_embedding(cname: str):
    """What the representation looks like, with the numbers that outlast it.

    Panels A and B are the figure this literature usually prints on its own:
    a projection of the learned space, coloured by label. Panels C and D are
    why it is printable here. A projection has hyperparameters and no units;
    the participation ratio and the neighbourhood purity have neither
    problem, and they say the projection's apparent structure is thin.

    Positives are 3.5% of the data, so they are drawn ON TOP of the negatives
    and in colour. Drawn in draw order they are invisible, which is a good
    way to produce a picture that shows nothing and reads as clean.
    """
    import numpy as _np

    d = _read("E19_embedding_geometry.csv")
    if d is None:
        return None
    d = d[d.corpus == cname] if "corpus" in d.columns else d
    from .common import RESULTS as _R
    npz_path = _R / "E19_projection.npz"
    proj = _np.load(npz_path) if npz_path.exists() else None
    if d.empty or proj is None:
        return None

    plt, fig, axes = _fig(2, 2, w=7.4, h=6.4)
    rungs = [r for r in ("S0", "S4") if f"{r}__concat__xy" in proj.files]

    for ax, sid, tag in zip(axes[0], rungs, "AB"):
        _style(ax)
        _panel_tag(ax, tag)
        xy = proj[f"{sid}__concat__xy"]
        y = proj[f"{sid}__concat__y"]
        ax.scatter(xy[y == 0, 0], xy[y == 0, 1], s=5, color="#d7dce1",
                   linewidths=0, zorder=2, label="non-binder")
        ax.scatter(xy[y == 1, 0], xy[y == 1, 1], s=13, color=CAT[1],
                   linewidths=0, zorder=3, label="BRD4 binder")
        ax.set_xticks([]); ax.set_yticks([])
        ax.yaxis.grid(False)
        ax.set_title({"S0": "S0  random split",
                      "S4": "S4  all 3 blocks held out"}[sid],
                     fontsize=9, color=INK, loc="left")
    axes[0][0].legend(frameon=False, fontsize=7.5, loc="lower left",
                      labelcolor=INK_MUTED, markerscale=1.6)
    axes[0][0].set_ylabel("t-SNE of the fused representation", fontsize=8,
                          color=INK_MUTED)

    branches = ["smiles", "fp", "bb", "concat"]
    blab = {"smiles": "SMILES", "fp": "fingerprint", "bb": "bb table",
            "concat": "all three"}
    xs = _np.arange(len(branches))
    # The projections stay at the two extremes -- that is the contrast the
    # caption makes -- but the measured panels show every rung whose weights
    # exist. With the middle rung restored that is three, and it matters:
    # the participation ratio is NOT monotone across them, which a two-bar
    # panel would have hidden by having nothing in between.
    brungs = [r for r in ("S0", "S1", "S2", "S3", "S4")
              if r in set(d.split_id.astype(str))]
    nb = max(len(brungs), 1)
    w = 0.8 / nb
    off = [(j - (nb - 1) / 2) * w for j in range(nb)]

    ax = axes[1][0]
    _style(ax)
    _panel_tag(ax, "C")
    for j, sid in enumerate(brungs):
        vals = [d[(d.split_id == sid) & (d.branch == b)].participation_ratio.mean()
                for b in branches]
        ax.bar(xs + off[j], vals, width=w * 0.9, color=RUNG_C[sid],
               label=sid, zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([blab[b] for b in branches], fontsize=7.5)
    ax.set_ylabel("effective dimensions used\n(participation ratio)",
                  fontsize=8, color=INK_MUTED)
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK_MUTED)
    ax.text(0.98, 0.95, "widths are 1536, 256, 128, 1920",
            transform=ax.transAxes, fontsize=7, color=INK_MUTED,
            ha="right", va="top")

    ax = axes[1][1]
    _style(ax)
    _panel_tag(ax, "D")
    undef = None
    for j, sid in enumerate(brungs):
        raw = [d[(d.split_id == sid) & (d.branch == b)].knn_purity_over_chance.mean()
               for b in branches]
        vals = [0.0 if not _np.isfinite(v) else v for v in raw]
        ax.bar(xs + off[j], vals, width=w * 0.9, color=RUNG_C[sid],
               label=sid, zorder=2)
        # A branch that emits one vector for every molecule has undefined
        # purity, not zero purity. A zero-height bar would read as
        # "measured, and nil"; the arrow has to point at the bar that is
        # missing, which moves when a rung is added.
        for b, v in zip(branches, raw):
            if not _np.isfinite(v):
                undef = xs[branches.index(b)] + off[j]
    if undef is not None:
        ax.annotate("undefined:\nbranch constant", (undef, 0), fontsize=6.5,
                    color=INK_MUTED, ha="center", va="bottom",
                    xytext=(0, 3), textcoords="offset points")
    ax.axhline(0, color=INK_MUTED, lw=1.2, zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([blab[b] for b in branches], fontsize=7.5)
    ax.set_ylabel("neighbourhood label purity\nABOVE chance", fontsize=8,
                  color=INK_MUTED)
    return _save(plt, fig, "embedding.pdf")


def main(argv=None) -> int:
    p = base_parser("emit the mechanism figures")
    args = p.parse_args(argv)
    cname = "proxy500k" if args.corpus == "500k" else "full3M"
    made, failed = [], []
    for fn in (fig_transfer_curve, fig_anchor, fig_fusion, fig_ablations,
               fig_embedding):
        try:
            out = fn(cname)
        except Exception as exc:                        # noqa: BLE001
            failed.append(f"{fn.__name__}: {type(exc).__name__}: {exc}")
            continue
        if out:
            made.append(out.name)
            print(f"[figures3] wrote {out}")
        else:
            failed.append(f"{fn.__name__}: no data")
    print(f"[figures3] {len(made)} figure(s)")
    for f in failed:
        print(f"[figures3] SKIPPED {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
