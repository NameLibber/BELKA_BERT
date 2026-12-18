"""Figures for the interpretability half of the paper.

`paper_figures.py` draws the two performance figures the argument opens with.
Everything else the campaign measured was reaching the reader as a table, or
as a sentence, or not at all: the correlation that explains the hardest rung's
variance had no figure, the representation results that carry the paper's
central claim had no figure, and the k sweep that qualifies a headline claim
had no figure.

Each function here answers one question, and the question is in its docstring.
Nothing is drawn that a table already says better -- a figure earns its place
by showing a shape (a trend, a crossing, a spread, a cluster) that a column of
numbers does not.

Encoding rules, applied throughout:

* Rungs are ORDERED, so where a rung is the series they get a single-hue
  sequential ramp, light to dark. They are not categories and a categorical
  palette would imply they can be permuted.
* Arms and branches are categories, so they get the validated three-colour
  categorical palette, assigned in fixed order and never cycled.
* No dual axes anywhere. Two quantities on different scales get two stacked
  panels sharing an x-axis.
* Per-seed values are drawn wherever they exist. This campaign's whole
  argument is about spread, and a mean with no spread beside it is the kind
  of figure this paper criticises.
* A line breaks where a quantity is undefined rather than interpolating
  across it. At S4 the building-block branch is constant, so CKA against it
  does not exist; the gap in the line is the finding.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import RESULTS, base_parser
from .paper_figures import (FIGS, GRID, INK, INK_MUTED, RUNG_TICK, RUNGS,
                            _read, _style)

# Categorical: fixed order, never cycled. Validated for CVD separation.
CAT = ["#0072B2", "#D55E00", "#009E73"]
BRANCH_C = {"smiles": CAT[0], "fp": CAT[1], "bb": CAT[2]}
BRANCH_L = {"smiles": "SMILES encoder", "fp": "fingerprint projection",
            "bb": "building-block table"}
ARM_C = {"deep": CAT[0], "lightgbm": CAT[1], "logreg": CAT[2]}
ARM_L = {"deep": "BELKA-BERT", "lightgbm": "LightGBM + ECFP4",
         "logreg": "LogReg + ECFP4"}

# Sequential, single hue: the rungs are an ordered ladder.
RUNG_SEQ = ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08306b"]
RUNG_C = dict(zip(RUNGS, RUNG_SEQ))


def _footnote(fig, text, y=-0.02):
    """A note under the axes.

    Notes used to sit inside the axes, placed against data whose extent moves
    when the numbers do. Three of them ended up printed over the points they
    described. Below the figure nothing can collide with them.
    """
    fig.text(0.5, y, text, ha="center", va="top", fontsize=7,
             color=INK_MUTED)


def _fig(nrows=1, ncols=1, w=6.4, h=3.6, **kw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(nrows, ncols, figsize=(w, h), **kw)
    return plt, fig, ax


def _save(plt, fig, name):
    """Write the vector figure, and a raster preview beside it.

    The preview exists to be looked at. A palette validator checks colour; it
    cannot see a label collision, a legend over a data point, or an axis that
    silently clipped a series, and every one of those has to be caught by
    opening the image.
    """
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / name
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    prev = FIGS / "_preview"
    prev.mkdir(parents=True, exist_ok=True)
    fig.savefig(prev / (Path(name).stem + ".png"), dpi=170,
                bbox_inches="tight")
    plt.close(fig)
    return out


def _panel_tag(ax, letter):
    # Above the legend row, not level with it: several panels put a legend
    # across the top of the axes and the tag landed on its first swatch.
    ax.text(-0.10, 1.16, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", color=INK, va="bottom", ha="right")


# ---------------------------------------------------------------- figure 1
def fig_leak_vs_perf(cname: str):
    """Does the residual structural leak explain the hardest rung's variance?

    The paper claims it does, with rho = +0.95. That claim reached the reader
    as two numbers in a sentence. Eight points and a rank ordering are what it
    actually rests on, and a reader should see how few points there are.
    """
    leak = _read("E15_structural_leak.csv")
    ladder = _read("E2_split_ladder.csv")
    corr = _read("E17_leak_vs_performance.csv")
    if leak is None or ladder is None:
        return None
    leak = leak[leak.corpus == cname] if "corpus" in leak.columns else leak
    perf = ladder[ladder.run_id.astype(str).str.startswith(cname)]
    if "variant" in perf.columns:
        perf = perf[perf.variant.fillna("FULL") == "FULL"]

    j = leak.merge(perf[["split_id", "seed", "micro_AP", "micro_prevalence"]],
                   on=["split_id", "seed"], how="inner")
    j = j.dropna(subset=["frac_test_molecules_affected", "micro_AP"])
    if j.empty:
        return None
    # Lift, not AP: prevalence differs between seeds at these rungs, and AP is
    # bounded below by it. The paper reports the correlation against lift for
    # the same reason.
    j["lift"] = j.micro_AP / j.micro_prevalence

    plt, fig, axes = _fig(1, 2, w=7.2, h=3.2)
    for ax, sid, tag in zip(axes, ("S3", "S4"), ("A", "B")):
        g = j[j.split_id == sid]
        _style(ax)
        _panel_tag(ax, tag)
        if g.empty:
            ax.set_visible(False)
            continue
        x = 100.0 * g.frac_test_molecules_affected
        ax.scatter(x, g.lift, s=56, color=RUNG_C[sid], edgecolor="white",
                   linewidth=1.2, zorder=3)
        ax.set_xlabel("test molecules with a structurally twinned\n"
                      "held-out block (%)", fontsize=8, color=INK_MUTED)
        ax.set_ylabel("micro-AP lift over prevalence", fontsize=8,
                      color=INK_MUTED)
        ttl = {"S3": "S3  $\\geq$1 block held out",
               "S4": "S4  all 3 blocks held out"}[sid]
        ax.set_title(ttl, fontsize=9, color=INK, loc="left")
        if corr is not None:
            c = corr[(corr.split_id == sid) &
                     (corr.target == "micro_AP_lift") &
                     (corr.predictor == "frac_test_molecules_affected")]
            if len(c):
                r = c.iloc[0]
                ax.text(0.04, 0.95,
                        f"$\\rho$ = {r.spearman_rho:+.3f}\n"
                        f"$p$ = {r.p_value:.4f}\n"
                        f"$n$ = {int(r.n_seeds)} seeds",
                        transform=ax.transAxes, fontsize=8, va="top",
                        color=INK)
    return _save(plt, fig, "leak_vs_performance.pdf")


# ---------------------------------------------------------------- figure 2
def fig_repr_ladder(cname: str):
    """Do the branches become more or less redundant as the split hardens?

    This is the paper's central interpretability claim and it had no figure.
    Two panels because alignment and cross-prediction are different questions
    on different scales; putting them on one axis would be the exact conflation
    the section warns against.
    """
    d = _read("E8_representation_analysis.csv")
    if d is None:
        return None
    p = d[d.analysis == "representation_pair"].copy()
    if p.empty:
        return None
    p["pair"] = p.branch_a + "–" + p.branch_b
    rungs = [r for r in RUNGS if r in set(p.split_id)]
    xs = np.arange(len(rungs))

    plt, fig, axes = _fig(1, 2, w=7.6, h=3.4)
    pairs = [("smiles", "fp"), ("bb", "fp"), ("smiles", "bb")]
    colours = dict(zip([f"{a}–{b}" for a, b in pairs], CAT))

    for ax, (col, lab, tag) in zip(
            axes, (("cka_linear", "linear CKA", "A"),
                   ("cross_pred_r2_a_to_b",
                    "ridge $R^2$, first branch $\\to$ second", "B"))):
        _style(ax)
        _panel_tag(ax, tag)
        # Collected once per panel, not once per series: at S4 two pairs are
        # missing and annotating inside the loop stacked two identical labels
        # on the same point. The two panels also need different words -- in A
        # the quantity does not exist, in B it exists and is exactly zero --
        # and a shared annotation said the wrong thing in one of them.
        missing: set[int] = set()
        for a, b in pairs:
            key = f"{a}–{b}"
            ys, pts = [], []
            for sid in rungs:
                g = p[(p.split_id == sid) & (p.branch_a == a) &
                      (p.branch_b == b)][col].dropna()
                ys.append(g.mean() if len(g) else np.nan)
                pts.append(g.values if len(g) else np.array([]))
            ys = np.asarray(ys, dtype=float)
            ax.plot(xs, ys, "-o", lw=2.0, ms=7, color=colours[key],
                    label=key, zorder=3, clip_on=False)
            for i, vals in enumerate(pts):
                if len(vals):
                    ax.scatter(np.full(len(vals), xs[i]), vals, s=14,
                               color=colours[key], alpha=0.35, zorder=2)
            missing.update(int(xs[i]) for i, v in enumerate(ys)
                           if np.isnan(v))
        ax.set_xticks(xs)
        ax.set_xticklabels([RUNG_TICK[RUNGS.index(r)] for r in rungs],
                           fontsize=7.5)
        ax.set_ylabel(lab, fontsize=8, color=INK_MUTED)
        ax.set_ylim(bottom=0)
        if missing:
            x0 = max(missing)
            # The two failures at S4 are different and both are findings.
            # Predicting *from* a constant gives R^2 = 0 exactly; predicting
            # *a* constant leaves R^2 undefined, because the target has no
            # variance to explain. Collapsing them into "missing" would hide
            # the stronger of the two.
            msg = ("CKA against a constant\nis undefined"
                   if col == "cka_linear" else
                   "bb$\\to$fp is $R^2 = 0$ exactly;\n"
                   "smiles$\\to$bb is undefined\n(constant target)")
            ax.annotate(msg, (x0, ax.get_ylim()[1] * 0.30), fontsize=7,
                        color=INK_MUTED, ha="right", va="center")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left",
                   labelcolor=INK_MUTED)
    axes[0].set_title("geometric similarity", fontsize=9, color=INK,
                      loc="left")
    axes[1].set_title("information overlap", fontsize=9, color=INK,
                      loc="left")
    return _save(plt, fig, "repr_ladder.pdf")


# ---------------------------------------------------------------- figure 3
def fig_floor_k(cname: str):
    """Is the floor's verdict a property of the data or of k?

    Panel A uses the sequential ramp because rungs are ordered; panel B uses
    the categorical palette because arms are not.
    """
    d = _read("E18_floor_k_sensitivity.csv")
    if d is None:
        return None
    d = d[(d.corpus == cname) & (d.metric == "micro_AP")]
    if d.empty:
        return None
    ks = sorted(int(v) for v in d.k.unique())

    plt, fig, axes = _fig(1, 2, w=7.6, h=3.3)
    ax = axes[0]
    _style(ax)
    _panel_tag(ax, "A")
    for sid in [r for r in RUNGS if r in set(d.split_id)]:
        g = d[d.split_id == sid].groupby("k").floor_score.mean()
        ax.plot(g.index, g.values, "-o", lw=2.0, ms=7, color=RUNG_C[sid],
                label=sid, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks], fontsize=8)
    ax.set_xlabel("neighbourhood size $k$", fontsize=8, color=INK_MUTED)
    ax.set_ylabel("retrieval floor, micro-AP", fontsize=8, color=INK_MUTED)
    ax.axvline(25, color=INK_MUTED, lw=1.0, ls=":", zorder=1)
    ax.text(25, ax.get_ylim()[0], " $k=25$ used throughout", fontsize=7.5,
            color=INK_MUTED, va="bottom")
    # Outside the axes: the lower-right corner this legend used to occupy is
    # where the S4 series lives, and the box sat on top of it.
    ax.legend(frameon=False, fontsize=7.5, ncol=5, labelcolor=INK_MUTED,
              loc="lower center", bbox_to_anchor=(0.5, 1.00),
              columnspacing=1.1, handlelength=1.4)
    ax.set_title("the floor itself", fontsize=9, color=INK, loc="left",
                 pad=30)

    ax = axes[1]
    _style(ax)
    _panel_tag(ax, "B")
    s0 = d[d.split_id == "S0"]
    for arm in ("deep", "lightgbm", "logreg"):
        g = s0[s0.arm == arm].groupby("k").delta.mean()
        if g.empty:
            continue
        ax.plot(g.index, g.values, "-o", lw=2.0, ms=7, color=ARM_C[arm],
                label=ARM_L[arm], zorder=3)
    ax.axhline(0, color=INK_MUTED, lw=1.2, zorder=2)
    ax.axvline(25, color=INK_MUTED, lw=1.0, ls=":", zorder=1)
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks], fontsize=8)
    ax.set_xlabel("neighbourhood size $k$", fontsize=8, color=INK_MUTED)
    ax.set_ylabel("arm $-$ floor, micro-AP (S0)", fontsize=8, color=INK_MUTED)
    # Parked in the empty mid-right of the panel. At the bottom it crossed
    # the LogReg series, and a note that overlaps the data it describes is
    # worse than no note.
    ax.text(0.52, 0.56, "LightGBM crosses below the\nfloor only at $k=25$",
            transform=ax.transAxes, fontsize=7, color=INK_MUTED,
            ha="left", va="center")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right",
              labelcolor=INK_MUTED)
    ax.set_title("where a verdict moves", fontsize=9, color=INK, loc="left",
                 pad=30)
    return _save(plt, fig, "floor_k.pdf")


# ---------------------------------------------------------------- figure 4
def fig_agree_vs_gap(cname: str):
    """Do two architectures converge in behaviour as their scores converge?

    They do not, and that refutes the natural reading of the gap result. Two
    stacked panels, never one axis with two scales.
    """
    a = _read("E12_prediction_agreement.csv")
    g = _read("E6b_architecture_value.csv")
    if a is None or g is None:
        return None
    a = a[(a.corpus == cname) & (a.axis == "micro") &
          (a.pair == "deep|lightgbm")]
    # E6b carries the advantage as `delta`, one row per (rung, baseline,
    # metric), with no corpus column. An earlier version of this function
    # looked for a `gap_macro_AP` column, found nothing, and silently drew no
    # figure at all -- which is why `main` now reports every skip by name.
    gg = g[(g.baseline == "lightgbm") & (g.metric == "macro_AP")]
    if a.empty or gg.empty:
        return None

    rungs = [r for r in RUNGS if r in set(a.split_id)]
    xs = np.arange(len(rungs))
    plt, fig, axes = _fig(2, 1, w=5.6, h=5.0, sharex=True)

    ax = axes[0]
    _style(ax)
    _panel_tag(ax, "A")
    means, sds = [], []
    for i, sid in enumerate(rungs):
        v = a[a.split_id == sid].spearman_rho.dropna()
        means.append(v.mean() if len(v) else np.nan)
        sds.append(v.std(ddof=1) if len(v) > 1 else 0.0)
        if len(v):
            ax.scatter(np.full(len(v), xs[i]), v, s=16, color=CAT[0],
                       alpha=0.35, zorder=2)
    ax.plot(xs, means, "-o", lw=2.0, ms=8, color=CAT[0], zorder=3)
    ax.set_ylabel("Spearman agreement,\nBELKA-BERT vs LightGBM", fontsize=8,
                  color=INK_MUTED)
    ax.set_ylim(0, 1)

    ax = axes[1]
    _style(ax)
    _panel_tag(ax, "B")
    ys = []
    for i, sid in enumerate(rungs):
        r = gg[gg.split_id == sid]
        if r.empty:
            ys.append(np.nan)
            continue
        ys.append(float(r.iloc[0].delta))
        per = str(r.iloc[0].per_seed_delta or "")
        pts = [float(v) for v in per.split(";") if v.strip()]
        if pts:
            ax.scatter(np.full(len(pts), xs[i]), pts, s=16, color=CAT[1],
                       alpha=0.35, zorder=2)
    ax.plot(xs, ys, "-o", lw=2.0, ms=8, color=CAT[1], zorder=3)
    ax.axhline(0, color=INK_MUTED, lw=1.2, zorder=2)
    ax.set_ylabel("macro-AP advantage\nover LightGBM", fontsize=8,
                  color=INK_MUTED)
    ax.set_xticks(xs)
    ax.set_xticklabels([RUNG_TICK[RUNGS.index(r)] for r in rungs],
                       fontsize=7.5)
    if "S2" not in rungs:
        # The gap in the ladder is real and has a reason. Without this a
        # reader sees S1 next to S3 and assumes a rung was dropped for
        # convenience.
        fig.text(0.5, -0.02, "S2 is absent: no classical arm was trained at "
                 "the scaffold rung, so no pair exists there.",
                 ha="center", fontsize=7.5, color=INK_MUTED)
    return _save(plt, fig, "agree_vs_gap.pdf")


# ---------------------------------------------------------------- figure 5
def fig_probe_branches(cname: str):
    """What can a linear probe read out of each branch, and at which rung?

    The single-branch bars are the interpretability result the probe section
    rests on: the fingerprint projection is the strongest branch everywhere,
    and the building-block table collapses exactly where the identifiers stop
    being reusable.
    """
    d = _read("E8_probes.csv")
    if d is None:
        return None
    d = d[d.analysis == "linear_probe"]
    if d.empty:
        return None
    rungs = [r for r in RUNGS if r in set(d.split_id)]
    singles = ["smiles", "fp", "bb"]

    plt, fig, axes = _fig(1, 2, w=7.6, h=3.4)
    ax = axes[0]
    _style(ax)
    _panel_tag(ax, "A")
    w = 0.26
    xs = np.arange(len(rungs))
    for j, br in enumerate(singles):
        ys, allpts = [], []
        for sid in rungs:
            v = d[(d.split_id == sid) & (d.branches == br)].micro_AP_lift.dropna()
            ys.append(v.mean() if len(v) else np.nan)
            allpts.append(v.values if len(v) else np.array([]))
        off = (j - 1) * w
        ax.bar(xs + off, ys, width=w * 0.92, color=BRANCH_C[br],
               label=BRANCH_L[br], zorder=2)
        for i, vals in enumerate(allpts):
            if len(vals):
                ax.scatter(np.full(len(vals), xs[i] + off), vals, s=12,
                           color="white", edgecolor=INK_MUTED, linewidth=0.6,
                           zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels([RUNG_TICK[RUNGS.index(r)] for r in rungs], fontsize=7.5)
    ax.set_ylabel("probe micro-AP lift over prevalence", fontsize=8,
                  color=INK_MUTED)
    ax.legend(frameon=False, fontsize=7, labelcolor=INK_MUTED,
              loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3,
              columnspacing=1.0, handlelength=1.2)
    ax.set_title("each branch alone", fontsize=9, color=INK, loc="left",
                 pad=30)

    ax = axes[1]
    _style(ax)
    _panel_tag(ax, "B")
    # Colour here identifies the CONTRAST, not the branch: panel A's orange
    # is the fingerprint projection and panel B's orange is a SMILES
    # contrast, so the labels name both sides of every difference rather than
    # leaving the reader to carry a mapping across panels.
    contrasts = (("bb+fp", "fp", "(bb+fp) $-$ fp", CAT[2]),
                 ("smiles+fp", "fp", "(smiles+fp) $-$ fp", CAT[0]),
                 ("smiles+bb+fp", "bb+fp", "(all) $-$ (bb+fp)", CAT[1]))
    xs2 = np.arange(len(rungs))
    for j, (add, base, lab, c) in enumerate(contrasts):
        ys, allpts = [], []
        for sid in rungs:
            piv = d[d.split_id == sid].pivot_table(
                index="seed", columns="branches", values="micro_AP")
            if add in piv.columns and base in piv.columns:
                dd = (piv[add] - piv[base]).dropna()
            else:
                dd = pd.Series(dtype=float)
            ys.append(dd.mean() if len(dd) else np.nan)
            allpts.append(dd.values if len(dd) else np.array([]))
        off = (j - 1) * w
        ax.bar(xs2 + off, ys, width=w * 0.92, color=c, label=lab, zorder=2)
        for i, vals in enumerate(allpts):
            if len(vals):
                ax.scatter(np.full(len(vals), xs2[i] + off), vals, s=12,
                           color="white", edgecolor=INK_MUTED, linewidth=0.6,
                           zorder=4)
    ax.axhline(0, color=INK_MUTED, lw=1.2, zorder=3)
    ax.set_xticks(xs2)
    ax.set_xticklabels([RUNG_TICK[RUNGS.index(r)] for r in rungs], fontsize=7.5)
    ax.set_ylabel("change in probe micro-AP", fontsize=8, color=INK_MUTED)
    ax.legend(frameon=False, fontsize=7, labelcolor=INK_MUTED,
              loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3,
              columnspacing=0.9, handlelength=1.2)
    ax.set_title("what each branch adds", fontsize=9, color=INK, loc="left",
                 pad=30)
    return _save(plt, fig, "probe_branches.pdf")


# ---------------------------------------------------------------- figure 6
def fig_agree_matrix(cname: str, sid: str = "S3"):
    """Which arms behave alike? Sequential single hue: this is a magnitude."""
    d = _read("E12_prediction_agreement.csv")
    if d is None:
        return None
    d = d[(d.corpus == cname) & (d.axis == "micro") & (d.split_id == sid)]
    if d.empty:
        return None
    g = d.groupby(["arm_a", "arm_b"]).spearman_rho.mean()
    arms = sorted({a for a, _ in g.index} | {b for _, b in g.index})
    order = [a for a in ("deep", "deep_woBB", "deep_ECFP_only",
                         "deep_SMILES_only", "lightgbm", "logreg")
             if a in arms] + [a for a in arms if a not in (
                 "deep", "deep_woBB", "deep_ECFP_only", "deep_SMILES_only",
                 "lightgbm", "logreg")]
    lab = {"deep": "full", "deep_woBB": "w/o BB", "deep_ECFP_only": "ECFP only",
           "deep_SMILES_only": "SMILES only", "lightgbm": "LightGBM",
           "logreg": "LogReg"}
    n = len(order)
    M = np.full((n, n), np.nan)
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            if i == j:
                M[i, j] = np.nan      # self-agreement is 1 by definition
            elif (a, b) in g.index:
                M[i, j] = g[(a, b)]
            elif (b, a) in g.index:
                M[i, j] = g[(b, a)]

    plt, fig, ax = _fig(w=5.0, h=4.3)
    import matplotlib as mpl
    cmap = mpl.colormaps["Blues"].with_extremes(bad="#f2f3f5")
    lo = float(np.nanmin(M)); hi = float(np.nanmax(M))
    im = ax.imshow(M, cmap=cmap, vmin=lo, vmax=hi)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([lab.get(a, a) for a in order], rotation=40,
                       ha="right", fontsize=7.5, color=INK_MUTED)
    ax.set_yticklabels([lab.get(a, a) for a in order], fontsize=7.5,
                       color=INK_MUTED)
    for i in range(n):
        for j in range(n):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        fontsize=7,
                        color="white" if M[i, j] > lo + 0.72 * (hi - lo)
                        else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("mean Spearman agreement", fontsize=8, color=INK_MUTED)
    cb.ax.tick_params(labelsize=7, colors=INK_MUTED)
    cb.outline.set_visible(False)
    ax.set_title(f"Prediction agreement at {sid}", fontsize=9, color=INK,
                 loc="left")
    return _save(plt, fig, "agree_matrix.pdf")


# ---------------------------------------------------------------- figure 7
def fig_key_audit(cname: str):
    """Which grouping keys can constrain a split at all?

    The bar is the fraction of molecules alone in their group. A key at 100%
    constrains nothing; the molecule-SMILES key is the positive control for
    that condition and the submitted bb_triplet key sits on top of it.
    """
    d = _read("E15_grouping_key_audit.csv")
    if d is None:
        return None
    d = d[d.corpus == cname].copy()
    if d.empty:
        return None
    vcol = {"DEGENERATE": CAT[1], "WEAK": "#8c6d1f", "BINDS": CAT[2]}
    d = d.sort_values("frac_rows_in_singleton_group", ascending=True)
    ys = np.arange(len(d))

    plt, fig, ax = _fig(w=6.2, h=0.52 * len(d) + 1.4)
    _style(ax)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.yaxis.grid(False)
    ax.barh(ys, 100.0 * d.frac_rows_in_singleton_group,
            color=[vcol.get(str(v), INK_MUTED) for v in d.verdict],
            height=0.62, zorder=2)
    ax.set_yticks(ys)
    ax.set_yticklabels([str(k).replace("_", " ") for k in d.key], fontsize=8,
                       color=INK_MUTED)
    ax.set_xlabel("molecules alone in their group (%)", fontsize=8,
                  color=INK_MUTED)
    ax.set_xlim(0, 108)
    for y, (_, r) in zip(ys, d.iterrows()):
        # A key with no singletons draws a bar of zero width, which reads as
        # missing data rather than as the best possible result. The number
        # goes in the label so zero is stated.
        ax.text(100.0 * r.frac_rows_in_singleton_group + 1.5, y,
                f"{100.0 * r.frac_rows_in_singleton_group:.0f}%  ·  "
                f"{str(r.verdict).lower()} · {int(r.n_groups):,} groups",
                va="center", fontsize=7.5, color=INK_MUTED)
    ax.set_title("Can the grouping key constrain a split?", fontsize=9,
                 color=INK, loc="left")
    return _save(plt, fig, "key_audit.pdf")


# ---------------------------------------------------------------- figure 8
def fig_similarity(cname: str):
    """What does the ladder actually do in fingerprint space?

    The rungs are defined combinatorially, in terms of building blocks. This
    is the chemical consequence: how far each rung pushes the test set from
    the training set, which is the quantity the floor converts into score.
    """
    d = _read("E13_retrieval_floor.csv")
    if d is None:
        return None
    d = d[d.corpus == cname]
    if "k" in d.columns:
        d = d[d.k == 25]
    rungs = [r for r in RUNGS if r in set(d.split_id)]
    if not rungs:
        return None
    xs = np.arange(len(rungs))

    plt, fig, ax = _fig(w=5.8, h=3.4)
    _style(ax)
    med, lo, hi = [], [], []
    for sid in rungs:
        g = d[d.split_id == sid]
        med.append(g.max_tanimoto_median.mean())
        lo.append(g.max_tanimoto_p10.mean())
        hi.append(g.max_tanimoto_p90.mean())
    for i, sid in enumerate(rungs):
        ax.plot([xs[i], xs[i]], [lo[i], hi[i]], lw=5, color=RUNG_C[sid],
                alpha=0.35, solid_capstyle="round", zorder=2)
    ax.plot(xs, med, "-o", lw=2.0, ms=8, color=CAT[0], zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([RUNG_TICK[RUNGS.index(r)] for r in rungs], fontsize=7.5)
    ax.set_ylabel("max Tanimoto to the training split", fontsize=8,
                  color=INK_MUTED)
    ax.set_ylim(0, 1)
    ax.set_title("How far each rung pushes the test set from the training set",
                 fontsize=9, color=INK, loc="left")
    _footnote(fig, "Line: median over test molecules. "
              "Band: 10th to 90th percentile.")
    return _save(plt, fig, "ladder_similarity.pdf")


def main(argv: list[str] | None = None) -> int:
    p = base_parser("emit the interpretability figures")
    args = p.parse_args(argv)
    cname = "proxy500k" if args.corpus == "500k" else "full3M"
    made, failed = [], []
    for fn in (fig_leak_vs_perf, fig_repr_ladder, fig_floor_k,
               fig_agree_vs_gap, fig_probe_branches, fig_agree_matrix,
               fig_key_audit, fig_similarity):
        try:
            out = fn(cname)
        except Exception as exc:                        # noqa: BLE001
            failed.append(f"{fn.__name__}: {type(exc).__name__}: {exc}")
            continue
        if out:
            made.append(out.name)
            print(f"[figures2] wrote {out}")
        else:
            failed.append(f"{fn.__name__}: no data")
    print(f"[figures2] {len(made)} figure(s)")
    for f in failed:
        print(f"[figures2] SKIPPED {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
