"""The architecture figure: a real molecule, drawn through the real model.

Three earlier attempts failed. A matplotlib sketch of labelled boxes was
crude. The thesis figure that replaced it is the right KIND of figure -- it
shows what the data looks like at each stage -- but it was drawn by hand, had
drifted from the code, and is too dense for one column. A cleaner box diagram
was still a box diagram: it told a reader the branch widths and nothing about
what a branch consumes.

This draws the same flow with the actual objects. Every panel is rendered
from one real molecule taken from the corpus:

* the molecule and its three building blocks are drawn by RDKit from their
  own SMILES;
* the fingerprint panel is that molecule's ECFP4 bits, at the radius and
  width the model uses, laid out as a bit grid;
* the token chips are its canonical SMILES through the tokenizer the encoder
  was trained with;
* every width comes from a trained run's manifest and from the branch widths
  E19 measured on its checkpoint.

So the figure cannot drift from the model, and a reader sees a fingerprint
rather than the words "ECFP4 fingerprint". `check()` still fails the build if
any dimension disagrees with the recorded configuration.
"""
from __future__ import annotations

import io as _io
import json
import sys

import numpy as np

from .common import RESULTS, base_parser

FIGURE_PDF = RESULTS.parent / "paper" / "figures" / "architecture.pdf"

INK, MUTED = "#1f2328", "#5a6169"
LANE = {
    "bb": {"line": "#009E73", "fill": "#E3F3EE"},
    "smiles": {"line": "#0072B2", "fill": "#E7F0F7"},
    "fp": {"line": "#D55E00", "fill": "#FBEDE4"},
}
GREY_LINE, GREY_FILL = "#6b7280", "#F1F2F4"


# ----------------------------------------------------------------- inputs --
def _config(cname: str) -> dict:
    man = (RESULTS.parent / "runs" / "E4" / f"{cname}_S0_FULL_seed42"
           / "manifest.json")
    if not man.exists():
        return {}
    return json.loads(man.read_text(encoding="utf-8")).get("config", {})


def _measured(cname: str) -> dict:
    import pandas as pd
    p = RESULTS / "E19_embedding_geometry.csv"
    if not p.exists():
        return {}
    d = pd.read_csv(p)
    d = d[d.corpus == cname] if "corpus" in d.columns else d
    return {str(r.branch): int(r.dim)
            for _, r in d.drop_duplicates("branch").iterrows()}


def _dims(cname: str) -> dict | None:
    mc = _config(cname).get("model", {})
    wid = _measured(cname)
    if not mc:
        return None
    d = {"max_len": mc.get("max_len"), "fp_bits": mc.get("fp_bits"),
         "fp_radius": mc.get("fp_radius"), "bb_emb": mc.get("bb_emb_dim"),
         "smiles": wid.get("smiles"), "fp": wid.get("fp", mc.get("fp_proj_dim")),
         "bb": wid.get("bb", mc.get("bb_proj_dim")), "concat": wid.get("concat"),
         "head": mc.get("head_hidden"), "targets": mc.get("n_targets")}
    return None if any(v is None for v in d.values()) else d


def _example(cname: str):
    """One real molecule, preferring a binder so the output row means something."""
    import argparse
    from .common import corpus_of, get_corpus
    args = argparse.Namespace(corpus="500k" if cname == "proxy500k" else "3M",
                              rebuild=False)
    dcfg, name = corpus_of(args)
    df, _ = get_corpus(dcfg, name)
    hit = df[(df.BRD4 == 1) | (df.HSA == 1) | (df.sEH == 1)]
    row = (hit if len(hit) else df).iloc[0]
    return row


# ------------------------------------------------------------- rendering --
def _mol_svg(smiles: str, w: int, h: int, strip_salts: bool = True):
    """RDKit drawing of a SMILES as SVG text, or None if it will not parse.

    SVG, not PNG: a raster structure carries a fixed pixel count into the PDF
    and goes soft as soon as the figure is scaled. Rendering bigger only moves
    the threshold at which it does.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Draw import rdMolDraw2D
    RDLogger.DisableLog("rdApp.*")
    if strip_salts and "." in smiles:
        # Building blocks carry salts; the largest fragment is the block.
        smiles = max(smiles.split("."), key=len)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    o = d.drawOptions()
    o.clearBackground = False
    o.bondLineWidth = 1
    o.scaleBondWidth = False
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    return d.GetDrawingText()


def _ecfp_bits(smiles: str, bits: int, radius: int):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    return gen.GetFingerprintAsNumPy(mol).astype(np.uint8)


def _tokens(smiles: str, k: int = 7):
    """First tokens from the encoder's own tokenizer; a readable fallback if absent."""
    try:
        import os
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoTokenizer
        from .e7 import _dapt_path
        tok = AutoTokenizer.from_pretrained(str(_dapt_path()))
        ids = tok(smiles, add_special_tokens=False)["input_ids"][:k]
        return [tok.convert_ids_to_tokens(i) for i in ids], True
    except Exception:                                       # noqa: BLE001
        return list(smiles[:k]), False


# ----------------------------------------------------------------- figure --
def draw(cname: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    d = _dims(cname)
    if d is None:
        return None
    row = _example(cname)

    fig = plt.figure(figsize=(9.4, 5.0))
    ax = fig.add_axes([0, 0, 1, 1])
    XLIM, YLIM = (0, 106), (-6, 50)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.axis("off")

    def panel(x, y, w, h, line, fill, r=0.9):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
            linewidth=1.1, edgecolor=line, facecolor=fill, zorder=2))

    def label(x, y, t, fs=6.8, colour=INK, weight="normal", ha="center"):
        ax.text(x, y, t, ha=ha, va="center", fontsize=fs, color=colour,
                zorder=6, fontweight=weight)

    def arrow(x0, y0, x1, y1, colour):
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
            linewidth=1.0, color=colour, shrinkA=0, shrinkB=0, zorder=1))

    stamps: list[tuple[str, float, float, float, float]] = []

    def structure(smiles, x, y, w, h, strip_salts=True):
        """Reserve a rectangle; the SVG is stamped in as vector after saving."""
        svg = _mol_svg(smiles, int(w * 26), int(h * 26), strip_salts)
        if svg:
            stamps.append((svg, x, y, w, h))

    def vector(x, y, w, h, line, fill, text, sub=None):
        """A representation, drawn as a slim stack so it reads as a tensor."""
        for k in (2, 1, 0):
            ax.add_patch(FancyBboxPatch(
                (x + k * 0.55, y + k * 0.55), w, h,
                boxstyle="round,pad=0,rounding_size=0.5", linewidth=1.0,
                edgecolor=line, facecolor=fill, zorder=2 + (2 - k)))
        label(x + w / 2, y + h / 2 + 0.4, text, fs=7.4, weight="bold")
        if sub:
            label(x + w / 2, y + h / 2 - 2.6, sub, fs=6.0, colour=MUTED)

    # ---- the molecule ----------------------------------------------------
    MX, MY, MW, MH = 1.0, 17.0, 15.0, 16.0
    panel(MX, MY, MW, MH, GREY_LINE, "#FFFFFF")
    structure(row.molecule_smiles, MX + 0.6, MY + 1.6, MW - 1.2, MH - 2.6,
              strip_salts=False)
    label(MX + MW / 2, MY - 1.4, "one molecule from the library", fs=6.6,
          colour=MUTED)

    FEEDS = []                 # molecule -> each branch input
    ROWY = {"bb": 34.5, "smiles": 19.0, "fp": 3.0}
    ROWH = {"bb": 13.0, "smiles": 13.0, "fp": 13.0}
    C1X, C1W = 20.0, 17.5          # what the branch consumes
    C2X, C2W = 41.5, 17.0          # what the branch does
    C3X, C3W = 62.0, 7.2           # what it emits

    # ---- building-block lane --------------------------------------------
    k = "bb"
    c, f = LANE[k]["line"], LANE[k]["fill"]
    y, h = ROWY[k], ROWH[k]
    panel(C1X, y, C1W, h, c, "#FFFFFF")
    for i, col in enumerate(("buildingblock1_smiles", "buildingblock2_smiles",
                             "buildingblock3_smiles")):
        structure(row[col], C1X + 0.5 + i * (C1W - 1.0) / 3, y + 2.6,
                  (C1W - 1.0) / 3, h - 3.6)
    label(C1X + C1W / 2, y + 1.3, "three building blocks", fs=6.4, colour=MUTED)
    FEEDS.append((y + h / 2, c))

    panel(C2X, y, C2W, h, c, f)
    label(C2X + C2W / 2, y + h - 3.0, "identifier lookup", fs=7.0,
          weight="bold")
    label(C2X + C2W / 2, y + h - 6.2, f"embedding table, width {d['bb_emb']}",
          fs=6.4, colour=MUTED)
    label(C2X + C2W / 2, y + h - 9.0, "averaged over the three", fs=6.4,
          colour=MUTED)
    vector(C3X, y + 2.0, C3W, h - 5.0, c, f, f"{d['bb']}", "blocks")

    # ---- SMILES lane -----------------------------------------------------
    k = "smiles"
    c, f = LANE[k]["line"], LANE[k]["fill"]
    y, h = ROWY[k], ROWH[k]
    panel(C1X, y, C1W, h, c, "#FFFFFF")
    label(C1X + C1W / 2, y + h - 2.4, "canonical SMILES", fs=6.6, colour=MUTED)
    toks, real = _tokens(row.molecule_smiles, k=6)
    tw = (C1W - 2.0) / len(toks)
    for i, t in enumerate(toks):
        tx = C1X + 1.0 + i * tw
        ax.add_patch(FancyBboxPatch(
            (tx, y + 3.4), tw * 0.86, 4.2,
            boxstyle="round,pad=0,rounding_size=0.5", linewidth=0.9,
            edgecolor=c, facecolor=f, zorder=3))
        label(tx + tw * 0.43, y + 5.5, t.replace("$", r"\$")[:4], fs=5.6)
    label(C1X + C1W / 2, y + 1.4,
          "tokens" + ("" if real else " (illustrative)"), fs=6.2, colour=MUTED)
    FEEDS.append((y + h / 2, c))

    panel(C2X, y, C2W, h, c, f)
    label(C2X + C2W / 2, y + h - 3.0, "ChemBERTa encoder", fs=7.0,
          weight="bold")
    label(C2X + C2W / 2, y + h - 6.2, f"$\\leq${d['max_len']} tokens", fs=6.4,
          colour=MUTED)
    label(C2X + C2W / 2, y + h - 9.0, "mean $+$ attention pool", fs=6.4,
          colour=MUTED)
    vector(C3X, y + 2.0, C3W, h - 5.0, c, f, f"{d['smiles']}", "SMILES")

    # ---- fingerprint lane ------------------------------------------------
    k = "fp"
    c, f = LANE[k]["line"], LANE[k]["fill"]
    y, h = ROWY[k], ROWH[k]
    panel(C1X, y, C1W, h, c, "#FFFFFF")
    bits = _ecfp_bits(row.molecule_smiles, d["fp_bits"], d["fp_radius"])
    if bits is not None:
        # One rectangle per SET bit, not a 2,048-cell image: vector, and at
        # 68 set bits cheaper than the bitmap it replaces.
        import matplotlib.patches as mpatches
        rows_, cols_ = 32, bits.size // 32
        gx, gy = C1X + 1.0, y + 3.2
        gw, gh = C1W - 2.0, h - 5.6
        cw, ch = gw / cols_, gh / rows_
        ax.add_patch(mpatches.Rectangle((gx, gy), gw, gh, facecolor="#FFFFFF",
                                        edgecolor=c, linewidth=0.8, zorder=3))
        on = np.nonzero(bits.reshape(rows_, cols_))
        for rr, cc in zip(*on):
            ax.add_patch(mpatches.Rectangle(
                (gx + cc * cw, gy + (rows_ - 1 - rr) * ch), cw, ch,
                facecolor=c, edgecolor="none", zorder=4))
        label(C1X + C1W / 2, y + h - 1.8,
              f"ECFP4, {d['fp_bits']:,} bits, radius {d['fp_radius']}",
              fs=6.4, colour=MUTED)
        label(C1X + C1W / 2, y + 1.4,
              f"{int(bits.sum())} bits set for this molecule", fs=6.2,
              colour=MUTED)
    FEEDS.append((y + h / 2, c))

    panel(C2X, y, C2W, h, c, f)
    label(C2X + C2W / 2, y + h - 3.0, "two-layer MLP", fs=7.0, weight="bold")
    label(C2X + C2W / 2, y + h - 6.4,
          f"{d['fp_bits']:,} $\\to$ 512 $\\to$ {d['fp']}", fs=6.4, colour=MUTED)
    vector(C3X, y + 2.0, C3W, h - 5.0, c, f, f"{d['fp']}", "fingerprint")

    # ---- fusion, head, outputs ------------------------------------------
    for my, mc_ in FEEDS:
        arrow(MX + MW, MY + MH / 2, C1X, my, GREY_LINE)

    cy = ROWY["smiles"] + ROWH["smiles"] / 2
    for k in ("bb", "smiles", "fp"):
        mid = ROWY[k] + ROWH[k] / 2
        arrow(C1X + C1W, mid, C2X, mid, LANE[k]["line"])
        arrow(C2X + C2W, mid, C3X, mid, LANE[k]["line"])
        arrow(C3X + C3W + 1.4, mid, 76.0, cy, LANE[k]["line"])

    vector(76.0, cy - 4.5, 8.6, 9.0, GREY_LINE, GREY_FILL,
           f"{d['concat']:,}", "concatenated")
    panel(88.0, cy - 4.5, 8.4, 9.0, GREY_LINE, GREY_FILL)
    label(92.2, cy + 1.9, "head", fs=7.0, weight="bold")
    label(92.2, cy - 0.6, f"{d['concat']:,} $\\to$ {d['head']}", fs=6.2,
          colour=MUTED)
    label(92.2, cy - 2.8, f"$\\to$ {d['targets']}", fs=6.2, colour=MUTED)
    arrow(85.6, cy, 88.0, cy, GREY_LINE)

    for i, t in enumerate(("BRD4", "HSA", "sEH")):
        ty = cy + 3.0 - i * 3.0
        label(97.4, ty, t, fs=6.4, ha="left", colour=INK)

    # ---- column captions, above everything ------------------------------
    for x, w, t in ((C1X, C1W, "what the branch consumes"),
                    (C2X, C2W, "what the branch does"),
                    (C3X, C3W, "what it emits")):
        label(x + w / 2, 48.4, t, fs=6.6, colour=MUTED)
    label(88.0, 48.4, "fusion and head", fs=6.6, colour=MUTED)

    # A footnote, not a floating label. Placed by the lane it describes, it
    # lay directly across the arrow leaving that same lane.
    label(53.0, -3.4,
          "The molecule feeds all three branches. At S4 every building-block "
          "identifier is unseen,\nso the green branch emits one constant "
          "vector for every molecule.", fs=6.6, colour=MUTED)

    FIGURE_PDF.parent.mkdir(parents=True, exist_ok=True)
    # No tight bounding box: the stamping below maps data coordinates to PDF
    # points directly, and a tight crop would move the origin out from under
    # every rectangle.
    buf = _io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)

    import pymupdf
    doc = pymupdf.open(stream=buf.getvalue(), filetype="pdf")
    page = doc[0]
    W, H = page.rect.width, page.rect.height
    (ax0, ax1), (ay0, ay1) = XLIM, YLIM
    sx, sy = ax1 - ax0, ay1 - ay0

    def _fx(v):
        return (v - ax0) / sx * W

    def _fy(v):                      # PDF y grows upward; rects are top-down
        return H - (v - ay0) / sy * H

    for svg, x, y, w, h in stamps:
        src = pymupdf.open(stream=svg.encode("utf-8"), filetype="svg")
        pdfbytes = src.convert_to_pdf()
        sub = pymupdf.open(stream=pdfbytes, filetype="pdf")
        rect = pymupdf.Rect(_fx(x), _fy(y + h), _fx(x + w), _fy(y))
        page.show_pdf_page(rect, sub, 0)
        sub.close(); src.close()

    tmp = FIGURE_PDF.with_suffix(".tmp.pdf")
    doc.save(tmp, garbage=3, deflate=True)
    prev = FIGURE_PDF.parent / "_preview"
    prev.mkdir(parents=True, exist_ok=True)
    pymupdf.open(tmp)[0].get_pixmap(dpi=210).save(prev / "architecture.png")
    doc.close()
    import os
    os.replace(tmp, FIGURE_PDF)
    return FIGURE_PDF


def check(cname: str) -> list[str]:
    d = _dims(cname)
    if d is None:
        return ["no run manifest; cannot check the architecture figure"]
    mc = _config(cname).get("model", {})
    bad = []
    if d["smiles"] != 2 * 768:
        bad.append(f"pooled SMILES width is {d['smiles']}, expected 1536 "
                   f"(dual pooling over a 768-wide encoder)")
    if d["concat"] != d["smiles"] + d["fp"] + d["bb"]:
        bad.append(f"concat {d['concat']} is not {d['smiles']} + {d['fp']} "
                   f"+ {d['bb']}")
    for key, field in (("fp", "fp_proj_dim"), ("bb", "bb_proj_dim")):
        if mc.get(field) is not None and d[key] != mc[field]:
            bad.append(f"{key} branch measured {d[key]}, config says "
                       f"{mc[field]}")
    return bad


def main(argv=None) -> int:
    p = base_parser("draw and check the architecture figure")
    args = p.parse_args(argv)
    cname = "proxy500k" if args.corpus == "500k" else "full3M"
    bad = check(cname)
    if bad:
        print("[arch] the recorded dimensions are inconsistent:")
        for b in bad:
            print(f"    {b}")
        return 1
    out = draw(cname)
    print(f"[arch] wrote {out}" if out else "[arch] SKIPPED: no manifest")
    return 0 if out else 1


if __name__ == "__main__":
    sys.exit(main())
