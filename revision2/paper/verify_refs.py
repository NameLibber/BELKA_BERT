"""Resolve candidate references against Crossref and arXiv, and emit BibTeX.

A citation typed from memory is the worst defect a paper can carry: it is
invisible to every check we run, it survives review more often than it should,
and it is unrecoverable once printed. The campaign rule has been to cite only
what we verified, which kept the bibliography honest and left it at six
entries -- too few for any venue in this area.

This closes that gap without relaxing the rule. Each candidate is a QUERY, not
a reference. The script asks Crossref (for anything with a DOI) or the arXiv
API (for preprints) and writes BibTeX from the response. Nothing is written
from the candidate list itself except the key and the query string, so a
hallucinated author or year cannot reach the .bib file: the worst outcome is
a candidate that does not resolve, and those are reported, not invented.

Every entry carries the source it was resolved from and the date, so a reader
of the .bib can tell verified metadata from hand-entry.

Usage:
    python verify_refs.py                 # resolve and print
    python verify_refs.py --write out.bib # resolve and write
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date

# A generic client name: the campaign rule is that nothing identifying the
# user or the project leaves this machine in a request header.
UA = "refs-verifier/1.0 (academic bibliography checker)"
TIMEOUT = 30

# key -> (query, kind). kind is "doi" to resolve through Crossref by title, or
# an arXiv id to resolve through the arXiv API. The query is what we SEARCH
# for; the metadata always comes from the response.
# (key, search query, kind[, title to score against])
CANDIDATES: list[tuple] = [
    # --- splitting practice and its failure modes
    ("guo2024scaffold", "Scaffold Splits Overestimate Virtual Screening Performance", "2406.00873"),
    ("wu2018moleculenet", "MoleculeNet: a benchmark for molecular machine learning", "doi"),
    ("sheridan2013timesplit", "Time-split cross-validation as a method for estimating the goodness of prospective prediction", "doi"),
    ("bemis1996", "The properties of known drugs. 1. Molecular frameworks", "doi"),
    # A bare title is too generic to rank: it matched a glossary entry and a
    # blog post. Author and journal narrow it to the article.
    ("rogers2010", "Extended-connectivity fingerprints Rogers Hahn Journal of "
     "Chemical Information and Modeling 2010", "doi",
     "Extended-Connectivity Fingerprints"),

    # --- leakage as a measured quantity
    ("kapoor2023leakage", "Leakage and the reproducibility crisis in machine-learning-based science", "doi"),
    ("vantilborg2022cliffs", "Exposing the limitations of molecular machine "
     "learning with activity cliffs van Tilborg Grisoni Journal of Chemical "
     "Information and Modeling", "doi",
     "Exposing the Limitations of Molecular Machine Learning with Activity Cliffs"),

    # --- representation similarity, and its critics
    ("kornblith2019", "Similarity of neural network representations revisited", "1905.00414"),
    ("davari2023cka", "Reliability of CKA as a Similarity Measure in Deep Learning", "2210.16156"),
    ("raghu2017svcca", "SVCCA: Singular Vector Canonical Correlation Analysis for Deep Learning Dynamics and Interpretability", "1706.05806"),

    # --- multimodal molecular models: the claim this paper examines
    ("stark2022molecule3d", "3D Infomax improves GNNs for Molecular Property Prediction", "2110.04126"),
    ("chithrananda2020chemberta", "ChemBERTa: Large-Scale Self-Supervised Pretraining for Molecular Property Prediction", "2010.09885"),
    ("ahmad2022chemberta2", "ChemBERTa-2: Towards Chemical Foundation Models", "2209.01712"),
    ("gururangan2020dapt", "Don't Stop Pretraining: Adapt Language Models to Domains and Tasks", "2004.10964"),
    ("devlin2019bert", "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", "1810.04805"),
    ("vaswani2017attention", "Attention Is All You Need", "1706.03762"),

    # --- baselines that refuse to lose
    ("ke2017lightgbm", "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", "doi"),
    ("sklearn", "Scikit-learn: Machine Learning in Python", "doi"),
    ("mayr2018largescale", "Large-scale comparison of machine learning methods for drug target prediction on ChEMBL", "doi"),

    # --- DNA-encoded libraries
    ("mccloskey2020del", "Machine Learning on DNA-Encoded Libraries A New "
     "Paradigm for Hit Finding McCloskey Journal of Medicinal Chemistry", "doi",
     "Machine Learning on DNA-Encoded Libraries: A New Paradigm for Hit Finding"),
    ("lim2022del", "Machine Learning on DNA-Encoded Library Count Data Using an Uncertainty-Aware Probabilistic Loss Function", "doi"),
    ("zhang2023", "Building Block-Based Binding Predictions for DNA-Encoded Libraries", "doi"),
    ("binder2022partialproduct", "Partial Product Aware Machine Learning on DNA-Encoded Libraries", "2205.08020"),

    # --- evaluation under extreme class imbalance
    ("saito2015prc", "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets", "doi"),
    ("davis2006prroc", "The relationship between Precision-Recall and ROC curves", "doi"),

    # --- probing as a method, and what it does not establish
    ("belinkov2022probing", "Probing Classifiers: Promises, Shortcomings, and Advances", "doi"),
    ("hewitt2019control", "Designing and Interpreting Probes with Control Tasks", "1909.03368"),
    ("alain2017probes", "Understanding intermediate layers using linear classifier probes", "1610.01644"),

    # --- variance, and comparing models honestly
    ("bouthillier2021variance", "Accounting for Variance in Machine Learning Benchmarks", "2103.03098"),
    ("lones2021pitfalls", "How to avoid machine learning pitfalls: a guide for academic researchers", "2108.02497"),
    ("benjamini1995fdr", "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing", "doi"),

    # --- calibration, which the fusion comparison reports
    ("guo2017calibration", "On Calibration of Modern Neural Networks", "1706.04599"),
    ("niculescu2005probabilities", "Predicting good probabilities with supervised learning", "doi"),

    # --- out-of-distribution evaluation in chemistry
    ("antoniuk2025boom", "BOOM: Benchmarking Out-Of-distribution Molecular Property Predictions of Machine Learning Models", "2505.01912"),
    ("yang2019chemprop", "Analyzing Learned Molecular Representations for Property Prediction", "doi"),
    ("tropsha2010best", "Best Practices for QSAR Model Development, Validation, and Exploitation", "doi"),
    ("huang2021tdc", "Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development", "2102.09548"),

    # --- DNA-encoded libraries: where the format came from
    ("brenner1992encoded", "Encoded combinatorial chemistry Brenner Lerner "
     "Proceedings of the National Academy of Sciences 1992", "doi",
     "Encoded combinatorial chemistry"),
    ("clark2009design", "Design synthesis and selection of DNA-encoded "
     "small-molecule libraries Clark Nature Chemical Biology 2009", "doi",
     "Design, synthesis and selection of DNA-encoded small-molecule libraries"),
    ("goodnow2017del", "DNA-encoded chemistry: enabling the deeper sampling of chemical space", "doi"),
    ("satz2018del", "DNA Encoded Library Selections and Insights Provided by Computational Simulations", "doi"),

    # --- software the results depend on
    ("harris2020numpy", "Array programming with NumPy Harris van der Walt "
     "Nature 2020", "doi", "Array programming with NumPy"),
    ("virtanen2020scipy", "SciPy 1.0 fundamental algorithms for scientific "
     "computing in Python Virtanen Nature Methods 2020", "doi",
     "SciPy 1.0: fundamental algorithms for scientific computing in Python"),
    ("paszke2019pytorch", "PyTorch: An Imperative Style, High-Performance Deep Learning Library", "1912.01703"),
    ("loshchilov2019adamw", "Decoupled Weight Decay Regularization", "1711.05101"),
]


def say(msg: str) -> None:
    """Print to a console that may not be UTF-8.

    Titles from Crossref carry non-breaking hyphens and en-dashes, and this
    Windows console encodes cp1252: printing one raised UnicodeEncodeError
    and killed a run that had already resolved twenty references.
    """
    enc = sys.stdout.encoding or "utf-8"
    print(msg.encode(enc, errors="replace").decode(enc, errors="replace"))


class Transient(Exception):
    """A server said 'later', not 'no'. Never a reason to drop a reference."""


def _get(url: str, tries: int = 4) -> bytes:
    """Fetch with backoff on rate limiting.

    arXiv returns 429 under a sustained request rate, and an earlier version
    of this script reported those as unresolved candidates -- putting five
    real papers under the heading 'these must not be cited'. A refusal to
    serve is not evidence about a reference.
    """
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 503) and attempt < tries - 1:
                time.sleep(5 * (attempt + 1))
                continue
            if exc.code in (429, 500, 503):
                raise Transient(f"HTTP {exc.code} after {tries} attempts") from exc
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            # A read timeout is the same class of event as a 429 and was not
            # treated as one: it fell through to "no such reference" and put
            # five real papers, three of them already cited, under the
            # heading "these must not be cited".
            if attempt < tries - 1:
                time.sleep(5 * (attempt + 1))
                continue
            raise Transient(f"{type(exc).__name__}: {exc}") from exc
    raise Transient("exhausted retries")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _similar(a: str, b: str) -> float:
    """Token overlap. Crossref ranks loosely, so the top hit needs checking."""
    ta, tb = set(_norm(a).split()), set(_norm(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def from_arxiv(key: str, query: str, arxiv_id: str) -> dict | None:
    url = ("http://export.arxiv.org/api/query?id_list="
           + urllib.parse.quote(arxiv_id))
    try:
        root = ET.fromstring(_get(url))
    except Transient as exc:
        say(f"  [{key}] arXiv unavailable: {exc}")
        raise
    except Exception as exc:                                  # noqa: BLE001
        say(f"  [{key}] arXiv error: {exc}")
        return None
    ns = {"a": "http://www.w3.org/2005/Atom"}
    e = root.find("a:entry", ns)
    if e is None:
        return None
    title = " ".join((e.findtext("a:title", "", ns) or "").split())
    if _similar(title, query) < 0.5:
        say(f"  [{key}] arXiv {arxiv_id} is {title!r}, not {query!r}")
        return None
    authors = [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)]
    published = e.findtext("a:published", "", ns) or ""
    doi = e.findtext("{http://arxiv.org/schemas/atom}doi", None, ns)
    return {"key": key, "type": "article", "title": title,
            "authors": [a for a in authors if a],
            "year": published[:4], "journal": f"arXiv:{arxiv_id}",
            "eprint": arxiv_id, "doi": doi, "source": "arXiv API"}


def from_crossref(key: str, query: str, match: str | None = None) -> dict | None:
    # The search string and the title to score against are different things.
    # Adding author and journal hints to a query improves Crossref's ranking
    # but destroys token overlap with the title, so a hinted query that found
    # the right record was then rejected for not looking like it.
    match = match or query
    # No `select=`: restricting the projection returned records with the
    # author and issued fields absent for several works that do have them,
    # which produced BibTeX entries with no author and no year. Full records
    # are larger and correct.
    url = ("https://api.crossref.org/works?rows=5&query.bibliographic="
           + urllib.parse.quote(query))
    try:
        data = json.loads(_get(url))
    except Transient as exc:
        say(f"  [{key}] Crossref unavailable: {exc}")
        raise
    except Exception as exc:                                  # noqa: BLE001
        say(f"  [{key}] Crossref error: {exc}")
        return None
    # Title similarity alone picks the wrong record. Crossref indexes a
    # paper's supporting information under its own DOI (".s001") with the
    # SAME title and no authors, and ranks it alongside the article; scoring
    # on title match therefore chose a record that produced BibTeX with no
    # author and no year. Rejecting those types, and requiring an author
    # list, selects the article.
    REJECT = {"component", "dataset", "peer-review", "grant", "report-series"}
    # Crossref indexes commentary ON a paper under the paper's own title:
    # peer reviews, Faculty Opinions recommendations, and ChemInform
    # abstracting records. One of these resolved Brenner & Lerner 1992 to a
    # 1998 ChemInform abstract -- a real record, the wrong work, and a
    # citation that would have printed with the wrong author and year.
    REJECT_PREFIX = ("review of", "faculty opinions recommendation",
                     "cheminform abstract", "correction to", "erratum",
                     "retraction")
    best, score = None, 0.0
    for it in data.get("message", {}).get("items", []):
        if it.get("type") in REJECT or not it.get("author"):
            continue
        t = (it.get("title") or [""])[0]
        if t.strip().lower().startswith(REJECT_PREFIX):
            continue
        s = _similar(t, match)
        # Prefer the version of record over a preprint of the same work.
        # Without the penalty, van Tilborg et al. resolved to its ChemRxiv
        # posting, which carries no journal and produced an @article with an
        # empty journal field -- a BibTeX warning, and a reference that would
        # have printed without a venue.
        if it.get("type") == "journal-article":
            s += 0.05
        elif it.get("type") == "posted-content":
            s -= 0.10
        if s > score:
            best, score = it, s
    if best is None or score < 0.6:
        got = (best.get("title", [""])[0] if best else "nothing")
        say(f"  [{key}] best Crossref match {score:.2f}: {got!r}")
        return None
    authors = [" ".join(x for x in (a.get("given"), a.get("family"),
                                    a.get("name")) if x)
               for a in best.get("author", [])]
    authors = [a for a in authors if a.strip()]
    issued = best.get("issued", {}).get("date-parts", [[None]])[0]
    journal = (best.get("container-title") or [""])
    journal = journal[0] if journal else ""
    # BibTeX's @article requires a journal. A preprint has none, so it
    # becomes @misc with its server named, rather than an @article with a
    # blank venue that bibtex warns about and the reader never sees.
    kind = "article" if journal else "misc"
    return {"key": key, "type": kind,
            "howpublished": ("" if journal else
                             f"Preprint, {best.get('publisher', 'preprint server')}"),
            "title": (best.get("title") or [""])[0],
            "authors": authors, "year": str(issued[0] or ""),
            "journal": journal,
            "volume": best.get("volume"), "pages": best.get("page"),
            "doi": best.get("DOI"), "source": "Crossref API"}


def to_bibtex(r: dict, stamp: str) -> str:
    def esc(s):
        return str(s).replace("&", r"\&").replace("%", r"\%")
    lines = [f"% Resolved from {r['source']} on {stamp}; not hand-entered.",
             f"@{r['type']}{{{r['key']},"]
    lines.append(f"  title   = {{{esc(r['title'])}}},")
    if r.get("authors"):
        lines.append("  author  = {" + " and ".join(esc(a) for a in r["authors"]) + "},")
    if r.get("journal"):
        lines.append(f"  journal = {{{esc(r['journal'])}}},")
    elif r.get("howpublished"):
        lines.append(f"  howpublished = {{{esc(r['howpublished'])}}},")
    for f in ("volume", "pages"):
        if r.get(f):
            lines.append(f"  {f:<7} = {{{esc(r[f])}}},")
    if r.get("year"):
        lines.append(f"  year    = {{{r['year']}}},")
    if r.get("doi"):
        lines.append(f"  doi     = {{{r['doi']}}},")
    lines.append("}")
    return "\n".join(lines)



def merge_existing(path: str, fresh: str) -> dict:
    """Union the freshly resolved entries with whatever is already there.

    An entry resolved now replaces its earlier version; an entry that could
    not be reached this run is KEPT. The script must never be able to delete
    a verified reference because a server was slow -- that is how a citation
    silently disappears from a manuscript between builds.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            old = fh.read()
    except OSError:
        return {"text": fresh, "new": len(re.findall(r"@\w+\{", fresh)),
                "preserved": 0, "preserved_keys": []}

    def entries(text):
        out = {}
        for m in re.finditer(r"(%[^\n]*\n)?(@\w+\{([^,]+),.*?\n\})",
                             text, re.S):
            out[m.group(3).strip()] = m.group(0).strip()
        return out

    new_e, old_e = entries(fresh), entries(old)
    preserved = [k for k in old_e if k not in new_e]
    head = fresh.split("@", 1)[0] if "@" in fresh else fresh
    body = [new_e[k] for k in new_e]
    if preserved:
        body.append("% Preserved from an earlier run: these were verified "
                    "then and could not be reached this time. A server that "
                    "does not answer is not evidence that a reference is "
                    "wrong.")
        body += [old_e[k] for k in preserved]
    return {"text": head + "\n\n".join(body) + "\n",
            "new": len(new_e), "preserved": len(preserved),
            "preserved_keys": sorted(preserved)}

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", help="path to write the resolved BibTeX to")
    args = p.parse_args(argv)

    stamp = date.today().isoformat()
    out, failed, transient = [], [], []
    for cand in CANDIDATES:
        key, query, kind = cand[0], cand[1], cand[2]
        match = cand[3] if len(cand) > 3 else None
        print(f"[refs] {key}")
        try:
            r = (from_crossref(key, query, match) if kind == "doi"
                 else from_arxiv(key, match or query, kind))
        except Transient as exc:
            transient.append((key, str(exc)))
            continue
        if r is None:
            failed.append((key, query))
        else:
            out.append(r)
            first = (r.get("authors") or [""])[0].split()
            who = first[-1] if first else "?"
            say(f"  ok  {who} {r.get('year')} -- {r['title'][:62]}")
        # arXiv asks for roughly one request every three seconds and
        # enforces it with 429s; Crossref is far more permissive.
        time.sleep(3.0 if kind != "doi" else 0.4)

    print(f"\n[refs] resolved {len(out)}/{len(CANDIDATES)}")
    if failed:
        print("[refs] NOT resolved -- these must not be cited:")
        for key, q in failed:
            say(f"    {key}: {q}")
    if transient:
        print("[refs] NOT CHECKED -- the server refused to answer. These say "
              "nothing about the reference; re-run.")
        for key, why in transient:
            say(f"    {key}: {why}")

    body = ("% Resolved automatically by paper/verify_refs.py.\n"
            f"% Generated {stamp}. Every entry below came from an API\n"
            "% response, not from anyone's memory. Do not hand-edit: re-run\n"
            "% the script, and if an entry is wrong, fix its QUERY.\n\n"
            + "\n\n".join(to_bibtex(r, stamp) for r in out) + "\n")
    if args.write:
        # Write what we resolved FIRST. The merge is an improvement on this
        # file, not a precondition for having one: an earlier version did
        # the merge first, raised inside it, and discarded forty-two
        # references that had taken several minutes of rate-limited
        # requests to obtain.
        with open(args.write, "w", encoding="utf-8") as fh:
            fh.write(body)
        print(f"[refs] wrote {args.write} ({len(out)} resolved)")
        try:
            kept = merge_existing(args.write, body)
        except Exception as exc:                          # noqa: BLE001
            print(f"[refs] merge skipped ({type(exc).__name__}: {exc}); "
                  f"the resolved entries above are intact")
        else:
            if kept["preserved"]:
                with open(args.write, "w", encoding="utf-8") as fh:
                    fh.write(kept["text"])
                print(f"[refs] merged: {kept['preserved']} entry(ies) "
                      f"preserved from a previous run")
                for k in kept["preserved_keys"]:
                    print(f"    preserved: {k}")
    else:
        print(body)
    return 0 if not (failed or transient) else 1


if __name__ == "__main__":
    sys.exit(main())
