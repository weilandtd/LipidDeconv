"""Forward model: lipid MID as a function of acetyl-CoA, head group, and old/new fraction.

Each tail is modeled as a simple two-component mixture: with probability
``f_old`` it's intact, never-resynthesized stock (unlabeled, predating the
tracer), and with probability ``1 - f_old`` it's assembled fresh, entirely
from the synthesis-time acetyl-CoA pool ``a`` (one shared pool per sample,
not per lipid or per tail):

    tail MID = f_old * delta(M+0)  +  (1 - f_old) * a^(*k/2)

``f_old`` is fit independently per (lipid, tail) -- "for each species" --
since different fatty acid species can have very different turnover rates,
but the "new" fraction of every tail in a sample draws from the same
common ``a`` pool, exactly like acetyl-CoA is shared in real cell
biochemistry. There is no separate elongation-pool, pre-existing-base-chain,
or route-mixture modeling: a tail's *whole* structural length is either old
or entirely fresh from ``a``, regardless of whether real biosynthesis used
FAS alone or additionally involved an elongase step -- that mechanistic
detail isn't tracked.

A sphingoid-base tail (``LipidSpec.backbone``) is a partial exception to
"every tail carbon is acetyl-CoA-derived": it's assembled by a
decarboxylative condensation of serine with a fatty acyl-CoA, so
``n_serine`` carbons of the product (typically 3, per ``backbone``'s
value -- all of serine) are drawn intact from a separate, fitted **serine
pool**, not the acetyl-CoA pool. The rest of the tail is still fit through
the ordinary acetyl-CoA route -- ``k - n_serine`` carbons, generally *odd*
since ``k`` (e.g. 18 for a d18:1 base) is even but ``n_serine`` (3) isn't
(that oddness is exactly where the condensation's 1-carbon CO2 loss shows
up -- it isn't separately parameterized). :func:`acetyl_chain_mid` handles
the odd remainder: it's one 2-carbon acetyl-CoA unit short of clean, so
it's built from whole units plus one carbon's worth of a partially-consumed
unit (:func:`~lipiddeconv.mid.single_carbon_marginal`). The ``n_serine``
carbons are then convolved in from the serine pool (see
:func:`~lipiddeconv.mid.convolve`), which -- like the acetyl-CoA pool ``a``
-- is shared across every lipid in a sample rather than fit per lipid. The
``f_old``/``1 - f_old`` split applies to the *whole* backbone tail (acyl
portion and serine portion together): an "old" backbone tail is entirely
unlabeled, a "new" one draws its acyl carbons from ``a`` and its serine
carbons from the serine pool.

A glycerolipid's glycerol backbone (``LipidSpec.glycerol_carbons``) is
handled differently from serine, despite the analogous biochemistry
(glycerol-3-phosphate condensing with fatty-acyl-CoAs): glycerol's carbons
are not part of either tail's own chain -- it's a separate 3-carbon unit,
esterified independently to each tail and to the head group -- so instead of
being appended onto a tail (like serine), the ``glycerol_carbons`` carbons
are convolved in as their own piece, alongside ``head`` rather than inside
any ``tail_mid`` call. It is nonetheless a **per-sample** shared pool, just
like ``a`` and the serine pool, not a per-head-class pool like ``head`` --
every glycerolipid in a sample draws from the same fitted glycerol-pool MID
(see :func:`lipid_mid`'s ``glycerol`` argument and
``infer.FitResult.glycerol_table()``). There's no analogous odd-length/CO2
bookkeeping here since glycerol isn't fused into an acetyl-CoA-derived
chain, and no ``f_old`` split for it specifically -- like ``head``, it's fit
directly as a single pool MID.

A long-chain tail (``LipidSpec.unsat_weights``, ``k >=
lipiddeconv.spec.UNSAT_MIN_CARBONS``) can instead have its ``f_old`` decided
by a **known, fixed superposition of three desaturation flavors** --
``:0`` (saturated), ``:1`` (monounsaturated), ``:2`` (2+ double bonds,
i.e. polyunsaturated) -- rather than being its own free parameter. ``:0``
and ``:1`` each draw their old-fraction from a separate, fitted,
**per-sample shared** pool (``f_old_0``, ``f_old_1`` -- shared across every
flavor-split tail in a sample, exactly like ``a``/the serine pool/the
glycerol pool), while ``:2`` is fixed at
``lipiddeconv.spec.UNSAT_FLAVOR2_F_OLD`` (always old, never fit) since a
polyunsaturated tail is never freshly synthesized in this model -- FADS1/2
act on essential, diet-derived precursors, not a purely acetyl-CoA-derived
route. Because every flavor shares the same ``old``/``new`` pieces (same
unlabeled delta, same pool ``a``), the three-component mixture collapses
algebraically to one **effective f_old** per tail (see
:func:`unsat_effective_f_old`):

    f_old_eff = w0*f_old_0 + w1*f_old_1 + w2*UNSAT_FLAVOR2_F_OLD

The weights ``(w0, w1, w2)`` are deliberately a *fixed input*, not fit: since
the prediction only ever depends on that one scalar, letting the weights
float too would make ``f_old_0``/``f_old_1`` unidentifiable (any target
value is reachable by infinitely many weight/pool-value combinations).
Fixed, known weights break that degeneracy -- several tails with
*different* weight compositions, sharing the same two pool values, jointly
constrain them, the same way sharing ``a`` across many tail lengths makes it
identifiable. See :func:`lipid_mid`'s ``unsat_f_old`` argument and
``infer.FitResult.unsat_f_old_table()``.
"""

from __future__ import annotations

import numpy as np

from lipiddeconv.mid import (
    conv_power,
    convolve,
    delta,
    normalize,
    pad,
    single_carbon_marginal,
)
from lipiddeconv.spec import UNSAT_FLAVOR2_F_OLD, LipidSpec


def acetyl_chain_mid(a: np.ndarray, n_carbons: int) -> np.ndarray:
    """MID of an ``n_carbons``-long chain built from acetyl-CoA units, any parity.

    Even ``n_carbons``: ``n_carbons/2`` whole 2-carbon units, i.e. exactly
    ``conv_power(a, n_carbons // 2)``. Odd ``n_carbons``: that, plus one
    marginal carbon from one more, partially-consumed unit -- the situation
    for a sphingoid-base tail's acetyl-CoA-derived portion (see the module
    docstring), where a serine condensation consumes one carbon of what
    would otherwise be a whole acetyl-CoA unit.
    """
    if n_carbons < 0:
        raise ValueError(f"n_carbons must be >= 0, got {n_carbons}")
    n_full, remainder = divmod(n_carbons, 2)
    chain = conv_power(a, n_full)
    if remainder:
        chain = convolve(chain, single_carbon_marginal(a))
    return chain


def tail_mid(a: np.ndarray, k: int, *, f_old: float = 0.0, n_serine: int = 0, serine: np.ndarray | None = None) -> np.ndarray:
    """MID of one ``k``-carbon tail: ``f_old`` old (unlabeled) / ``1 - f_old`` newly assembled.

    Parameters
    ----------
    a:
        Acetyl-CoA MID feeding fresh synthesis.
    k:
        Tail's full structural carbon count.
    f_old:
        Fraction of this tail's population that's intact, never-resynthesized
        stock (unlabeled). Must be in ``[0, 1]``.
    n_serine:
        Carbons of this tail drawn from the serine pool (0 for an ordinary
        acyl tail -- see ``LipidSpec.backbone``). The acetyl-CoA-derived
        remainder is ``k - n_serine``.
    serine:
        Serine-pool MID (length ``n_serine + 1``), only used when
        ``n_serine > 0``. Defaults to unlabeled (``delta(0)``) if omitted.
    """
    if k <= 0:
        raise ValueError(f"tail carbon count must be positive, got {k}")
    if not (0.0 <= f_old <= 1.0):
        raise ValueError(f"f_old must be in [0, 1], got {f_old}")
    if n_serine < 0 or n_serine >= k:
        raise ValueError(f"n_serine must be in [0, k), got {n_serine} for k={k}")

    k_acyl = k - n_serine
    new_acyl = acetyl_chain_mid(a, k_acyl)
    if n_serine > 0:
        serine_mid = delta(0, n_serine + 1) if serine is None else pad(np.asarray(serine, dtype=float), n_serine + 1)
        new_piece = convolve(new_acyl, serine_mid)  # length (k_acyl+1)+(n_serine+1)-1 == k+1
    else:
        new_piece = pad(new_acyl, k + 1)

    old_piece = delta(0, k + 1)
    return f_old * old_piece + (1.0 - f_old) * new_piece


def unsat_effective_f_old(weights: tuple[float, float, float], f_old_01: tuple[float, float]) -> float:
    """Collapse a tail's 3-flavor desaturation mixture to one effective f_old.

    ``weights`` is the tail's fixed ``(w0, w1, w2)`` (see
    ``LipidSpec.unsat_weights``); ``f_old_01`` is the sample's shared
    ``(f_old_0, f_old_1)`` pool. ``:2``'s old-fraction is the fixed
    ``UNSAT_FLAVOR2_F_OLD``, not a parameter -- see the module docstring for
    why this reduction is exact (every flavor shares the same old/new
    pieces, so only this one weighted-average scalar ever affects the
    predicted MID).
    """
    w0, w1, w2 = weights
    f_old_0, f_old_1 = f_old_01
    return w0 * f_old_0 + w1 * f_old_1 + w2 * UNSAT_FLAVOR2_F_OLD


def dominant_unsat_flavor(weights: tuple[float, float, float]) -> int:
    """Which of the 3 desaturation flavors a tail's weights are mostly on.

    Purely a labeling convenience (e.g. for ``infer.FitResult.composition_table``'s
    ``pool`` column and ``plot.plot_composition_by_pool``) -- ties broken
    towards the lower flavor index. In the common case where
    ``LipidSpec.unsat_weights`` assigns a tail entirely to one flavor (a
    one-hot ``(1,0,0)``/``(0,1,0)``/``(0,0,1)``), this just recovers that
    flavor.
    """
    return int(np.argmax(weights))


def lipid_mid(
    spec: LipidSpec,
    a: np.ndarray,
    head: np.ndarray,
    *,
    serine: np.ndarray | None = None,
    glycerol: np.ndarray | None = None,
    unsat_f_old: tuple[float, float] | None = None,
    f_old: list[float] | None = None,
) -> np.ndarray:
    """Predicted MID of an intact lipid.

    Parameters
    ----------
    spec:
        Structural description (tail lengths, head carbons, backbone,
        glycerol backbone, desaturation-flavor weights).
    a:
        Acetyl-CoA MID for fresh synthesis, shared across every tail.
    head:
        Head-group MID, length ``spec.head_carbons + 1``.
    serine:
        Serine-pool MID feeding any backbone tail's serine-derived carbons
        (see ``LipidSpec.backbone``), length ``n_serine + 1`` where
        ``n_serine = spec.backbone_for(i)``. Defaults to unlabeled
        (``delta(0)``) if omitted. Ignored for tails with no backbone entry.
    glycerol:
        Glycerol-pool MID feeding the glycerol backbone's carbons (see
        ``LipidSpec.glycerol_carbons``), length ``spec.glycerol_carbons + 1``.
        Defaults to unlabeled (``delta(0)``) if omitted. Ignored when
        ``spec.glycerol_carbons == 0``. Convolved in alongside ``head``, not
        appended onto any tail (see the module docstring).
    unsat_f_old:
        The sample's shared ``(f_old_0, f_old_1)`` desaturation-flavor pool
        (see ``LipidSpec.unsat_weights`` and :func:`unsat_effective_f_old`).
        Defaults to ``(0.0, 0.0)`` if omitted (matching ``f_old``'s default
        of fully new). Ignored for tails with no ``unsat_weights`` entry.
    f_old:
        One old/new fraction per tail (see :func:`tail_mid`), each in
        ``[0, 1]``. Defaults to ``0.0`` (every tail entirely freshly
        assembled) for every tail. Ignored (but still required, for shape
        consistency) for tails with an ``unsat_weights`` entry -- their
        effective f_old is computed from ``unsat_f_old`` instead.

    Returns
    -------
    MID array of length ``spec.total_carbons + 1``.
    """
    head_pieces = [pad(np.asarray(head, dtype=float), spec.head_carbons + 1)]
    if spec.glycerol_carbons > 0:
        glycerol_mid = (
            delta(0, spec.glycerol_carbons + 1)
            if glycerol is None
            else pad(np.asarray(glycerol, dtype=float), spec.glycerol_carbons + 1)
        )
        head_pieces.append(glycerol_mid)

    if len(spec.tails) == 0:
        return normalize(convolve(*head_pieces))

    if f_old is None:
        f_old = [0.0] * len(spec.tails)
    if len(f_old) != len(spec.tails):
        raise ValueError(f"f_old has {len(f_old)} entries, expected one per tail ({len(spec.tails)})")

    tail_pieces = []
    for i, k in enumerate(spec.tails):
        uw = spec.unsat_weights_for(i)
        fo = unsat_effective_f_old(uw, unsat_f_old if unsat_f_old is not None else (0.0, 0.0)) if uw is not None else f_old[i]
        tail_pieces.append(tail_mid(a, k, f_old=fo, n_serine=spec.backbone_for(i), serine=serine))
    return normalize(convolve(*tail_pieces, *head_pieces))
