"""BELKA revision-2 experimental package.

All experiment logic lives here. The original submission's notebooks and
``revision_results/`` tree are treated as read-only evidence and are never
written to by this package.

Entry points:
    python -m belka.selftest          # E0 acceptance: smoke run end-to-end
    python -m belka.experiments.e1    # (added in E1)
"""

__version__ = "2.0.0-revision"

PROTEINS = ("BRD4", "HSA", "sEH")
BB_COLS = (
    "buildingblock1_smiles",
    "buildingblock2_smiles",
    "buildingblock3_smiles",
)
SMILES_COL = "molecule_smiles"
