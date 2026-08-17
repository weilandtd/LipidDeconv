"""Mass isotopologue distribution (MID) primitives.

An MID is a 1-D numpy array ``v`` with ``v[i] = P(M+i)``: the probability
that a molecule (or a carbon pool) carries exactly ``i`` heavy (13C) atoms.
Carbon pools with independent labeling origins combine by convolving their
MIDs — this is just the polynomial product of their isotopologue generating
functions, e.g. combining a 2-carbon acetyl unit ``[a0, a1, a2]`` with itself
``n`` times gives the MID of an ``2n``-carbon chain built from ``n`` such
units.
"""

from __future__ import annotations

import numpy as np

# Isotopologue probabilities are only ever meaningfully non-negative down to
# floating point noise; natural-abundance-corrected experimental data in
# particular often has small negative values from the correction procedure.
# Clip anything below this magnitude to zero rather than treating it as a
# real negative probability.
_NEG_CLIP = -1e-9


def normalize(v: np.ndarray) -> np.ndarray:
    """Clip small negative noise and rescale to sum to 1.

    Raises if ``v`` sums to (numerically) zero, or contains a negative entry
    beyond the floating-point noise floor -- both indicate a genuine input
    problem rather than something safe to silently paper over.
    """
    v = np.asarray(v, dtype=float)
    if np.any(v < _NEG_CLIP):
        raise ValueError(f"MID has non-negligible negative entries: {v}")
    v = np.clip(v, 0.0, None)
    total = v.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"MID does not sum to a positive value: {v}")
    return v / total


def pad(v: np.ndarray, length: int) -> np.ndarray:
    """Zero-pad (or validate) ``v`` out to ``length`` entries."""
    v = np.asarray(v, dtype=float)
    if len(v) > length:
        raise ValueError(f"MID of length {len(v)} longer than target {length}")
    if len(v) == length:
        return v
    out = np.zeros(length)
    out[: len(v)] = v
    return out


def delta(n: int, length: int | None = None) -> np.ndarray:
    """A point mass at M+n: the MID of an unlabeled (or fully known) pool."""
    if length is None:
        length = n + 1
    if n >= length:
        raise ValueError(f"delta at M+{n} does not fit in length {length}")
    out = np.zeros(length)
    out[n] = 1.0
    return out


def convolve(*mids: np.ndarray) -> np.ndarray:
    """Convolve any number of MIDs (independent carbon pools) into one.

    ``convolve(a, b)[k] = sum_i a[i] * b[k-i]`` -- the standard "sum of two
    independent random variables" convolution, tree-reduced pairwise so the
    order of arguments doesn't matter beyond floating point round-off.
    """
    if len(mids) == 0:
        raise ValueError("convolve() requires at least one MID")
    result = np.asarray(mids[0], dtype=float)
    for m in mids[1:]:
        result = np.convolve(result, np.asarray(m, dtype=float))
    return result


def single_carbon_marginal(unit: np.ndarray) -> np.ndarray:
    """Marginal MID of one (of two, assumed exchangeable) carbons in a 2-carbon unit.

    Given a 2-carbon pool's MID ``[P(M+0), P(M+1), P(M+2)]``, returns the
    2-entry MID of a single carbon drawn from that pool: ``P(labeled) =
    0.5*P(M+1) + P(M+2)``. The two carbon positions within the unit are
    treated as exchangeable -- this is an MID-only model with no
    positional-isotopomer tracking, so there's no basis to prefer one
    position over the other.

    Used when a condensation reaction consumes only one carbon of an
    otherwise-intact 2-carbon acetyl-CoA unit, e.g. the serine + fatty-acyl
    condensation that forms a sphingoid base (see
    ``model.acetyl_chain_mid``).
    """
    unit = np.asarray(unit, dtype=float)
    if len(unit) != 3:
        raise ValueError(f"single_carbon_marginal expects a 2-carbon (3-entry) MID, got length {len(unit)}")
    p_labeled = 0.5 * unit[1] + unit[2]
    return np.array([1.0 - p_labeled, p_labeled])


def conv_power(v: np.ndarray, n: int) -> np.ndarray:
    """Self-convolve ``v`` with itself ``n`` times (n=0 -> delta at M+0).

    Used for e.g. ``n`` acetyl-CoA units concatenating into one tail. Uses
    exponentiation-by-squaring so this is cheap even for long tails.
    """
    if n < 0:
        raise ValueError(f"conv_power requires n >= 0, got {n}")
    if n == 0:
        return np.array([1.0])
    result = None
    base = np.asarray(v, dtype=float)
    while n > 0:
        if n & 1:
            result = base if result is None else np.convolve(result, base)
        n >>= 1
        if n:
            base = np.convolve(base, base)
    return result
