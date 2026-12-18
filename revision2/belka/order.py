"""Row-order bookkeeping for length-bucketed predictions. No torch here.

Why this is its own module, with no torch import: repairing an analysis must
never require the training environment. ``eval_row_order`` used to live in
``train.py``, so ``e1 --stats-only`` -- a pure CPU re-analysis of predictions
already on disk -- could not run without CUDA-capable torch importable. A
results table that can only be rebuilt on the GPU box is a results table that
stays broken.

The campaign's one silent-wrong-number bug came from this area, so the
invariant is written down rather than remembered:

    Predictions on disk are in **loader-emission order**, not dataset order.
    Anything that joins them to a second array -- another model's predictions,
    ``test_idx``, a label column -- must map them back first.

There are two ways to know the emission order, in order of trustworthiness:

1.  ``test_row_order.npy``, which ``train_run`` writes from the order the
    sampler actually emitted. This is ground truth; it cannot drift from the
    sampler because it *is* the sampler's output.
2.  ``eval_row_order``, which recomputes it from token lengths and the loader
    config. This is a reconstruction and is only correct while its arithmetic
    matches ``LengthBucketSampler``. It exists for runs saved before (1) was
    recorded, and ``belka.selftest`` pins the two against each other.

Prefer (1). Use (2) only as a fallback, and let ``load_emission_order`` make
that choice so no caller has to remember which is which.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ORDER_FILENAME = "test_row_order.npy"


def eval_row_order(lengths: np.ndarray, batch_size: int, pool_batches: int = 50) -> np.ndarray:
    """Dataset-row order a *non-shuffled* ``LengthBucketSampler`` emits.

    Reconstruction, not ground truth -- see the module docstring. Returns an
    array ``perm`` where ``perm[i]`` is the dataset row that supplied the
    ``i``-th saved prediction.
    """
    n = len(lengths)
    pool_size = batch_size * max(1, pool_batches)
    chunks = []
    for s in range(0, n, pool_size):
        chunk = np.arange(s, min(s + pool_size, n))
        chunks.append(chunk[np.argsort(lengths[chunk], kind="stable")])
    return np.concatenate(chunks) if chunks else np.arange(0, dtype=int)


def to_dataset_order(values: np.ndarray, emitted: np.ndarray) -> np.ndarray:
    """Undo the loader permutation: ``out[emitted[i]] = values[i]``.

    Validates that ``emitted`` is a genuine permutation of ``len(values)``
    rather than trusting it. The failure this guards against does not raise on
    its own -- it silently pairs up unrelated molecules and returns a
    plausible-looking number -- so the check has to be explicit.
    """
    values = np.asarray(values)
    emitted = np.asarray(emitted)
    if emitted.shape[0] != values.shape[0]:
        raise ValueError(
            f"emission order has {emitted.shape[0]} entries but there are "
            f"{values.shape[0]} predictions; these are not from the same run"
        )
    if not np.array_equal(np.sort(emitted), np.arange(values.shape[0])):
        raise ValueError(
            "emission order is not a permutation of 0..n-1; refusing to "
            "reorder predictions with it"
        )
    out = np.empty_like(values)
    out[emitted] = values
    return out


def load_emission_order(
    run_dir: Path, lengths: np.ndarray, batch_size: int, pool_batches: int = 50
) -> tuple[np.ndarray, str]:
    """Emission order for a run, preferring the recorded one.

    Returns ``(order, provenance)`` where provenance is ``"recorded"`` or
    ``"reconstructed"``. Callers put that string in their results CSV: a
    reviewer asking "how do you know these predictions line up?" gets a
    per-row answer instead of a reassurance.

    When both are available they are compared and a mismatch raises, because a
    mismatch means the sampler's behaviour has changed and every
    reconstructed-order analysis in the campaign is suspect.
    """
    recorded_path = Path(run_dir) / ORDER_FILENAME
    reconstructed = eval_row_order(lengths, batch_size, pool_batches)
    if not recorded_path.exists():
        return reconstructed, "reconstructed"
    recorded = np.load(recorded_path)
    if recorded.shape == reconstructed.shape and not np.array_equal(recorded, reconstructed):
        raise RuntimeError(
            f"{recorded_path} disagrees with eval_row_order "
            f"({int((recorded != reconstructed).sum())} of {recorded.shape[0]} positions). "
            "The sampler's emission order has changed. Every analysis that fell back "
            "to reconstruction is now suspect -- fix eval_row_order before trusting "
            "any of them."
        )
    return recorded, "recorded"
