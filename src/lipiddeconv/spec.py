"""Lipid specification: tail lengths and head group.

A :class:`LipidSpec` is the structural description of one lipid species --
how many tails it has and how long each is, how many carbons its head group
carries, how many carbons come from each of two non-acetyl-CoA backbone
condensations rather than the acetyl-CoA pool (a sphingoid-base tail's
serine condensation, ``backbone``, and a glycerolipid's glycerol backbone,
``glycerol_carbons``), and, for any ordinary acyl tail, a known desaturation
composition across three flavors with different old/new dynamics
(``unsat_weights``). It says nothing about labeling; that lives in the
model parameters (see ``lipiddeconv.model``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Carbon count of each head group, *after* the glycerol backbone (glycerol's
# 3 carbons are drawn from a separate, fitted glycerol pool -- see
# `LipidSpec.glycerol_carbons` -- not from this head-group MID pool anymore).
# Values follow standard lipid class carbon counts, minus glycerol's 3:
#   PA/DG/TG: nothing beyond the glycerol backbone itself (0C)
#   PE: ethanolamine only (2C)
#   PG: (head-side) glycerol only (3C) -- the second glycerol, attached via
#     the phosphodiester bond, still lumped in here for now (see
#     `LipidSpec.glycerol_carbons`'s docstring)
#   PS: serine only (3C) -- serine here is still lumped into the ordinary
#     head-group pool, not routed through a serine-condensation mechanism
#     the way SM/Cer's sphingoid-base serine is (see `backbone`'s docstring)
#   PC: choline only (5C)
#   PI: inositol only (6C)
HEAD_GROUP_CARBONS: dict[str, int] = {
    "PA": 0,
    "DG": 0,
    "TG": 0,
    "PE": 2,
    "PG": 3,
    "PS": 3,
    "PC": 5,
    "PI": 6,
}

# Every class in HEAD_GROUP_CARBONS is a glycerolipid: glycerol-3-phosphate
# condenses with fatty-acyl-CoAs to form the glycerol backbone, structurally
# independent of either tail's own chain (unlike serine, which is fused into
# a sphingoid-base tail's chain -- see `LipidSpec.backbone`). All 3 carbons
# of that backbone are drawn intact from a separate, fitted glycerol pool.
GLYCEROL_BACKBONE_CARBONS = 3

# The desaturation-flavor mechanism (LipidSpec.unsat_weights) only applies to
# tails at or above this length -- shorter tails keep the ordinary single
# per-tail f_old treatment untouched.
UNSAT_MIN_CARBONS = 16

# Fixed (never fit) old-fraction for the ":2" flavor -- 2 or more double
# bonds, not necessarily exactly 2. In this model, a polyunsaturated tail is
# never freshly synthesized: FADS1/2 act on essential, diet-derived
# precursors rather than a purely acetyl-CoA-derived route, so it's always
# attributed to pre-existing (unlabeled) stock. See
# `model.unsat_effective_f_old`.
UNSAT_FLAVOR2_F_OLD = 1.0

# Lipid classes whose tails are not simple linear acyl chains built purely
# from head-to-tail acetyl-CoA condensation (sphingoid bases mix a serine
# condensation with a fatty acyl-CoA) -- the automatic per-sn name parser
# doesn't know how many of a tail's carbons are the serine-derived backbone,
# so these still raise there; construct a LipidSpec by hand with `backbone=`
# instead (see its docstring below).
_UNSUPPORTED_CLASSES = ("CER", "CERAMIDE", "SM", "SPHINGOMYELIN")


@dataclass
class LipidSpec:
    """Structural description of one lipid species.

    Parameters
    ----------
    name:
        Free-text identifier, e.g. ``"PC(16:0/18:1)"``.
    tails:
        Carbons per tail, e.g. ``[16, 18]``. An empty list is allowed (a
        head-group-only species). Order is not meaningful beyond matching
        ``backbone`` keys.
    head_carbons:
        Number of carbons in the head group, *after* the glycerol backbone
        (see ``glycerol_carbons``) -- e.g. choline alone (5C) for PC, not
        choline + glycerol (8C).
    head_class:
        Descriptive grouping label, e.g. ``"PC"`` -- used for plotting/output
        grouping (see ``infer.FitResult.head_group_table()``), but each lipid
        gets its own independently-fit head-group MID regardless of class
        (see ``head_carbons``'s docstring); lipids sharing a class are *not*
        forced to share one head pool.
    backbone:
        Maps tail index -> number of that tail's carbons drawn intact from a
        serine pool during a decarboxylative serine + fatty-acyl-CoA
        condensation, for a sphingoid-base tail (e.g. ``{0: 3}`` for a
        standard d18:1 base: all 3 carbons of serine, plus ``18 - 3 = 15``
        acetyl-CoA-derived carbons for the fatty-acyl-CoA side -- the
        condensation's CO2 loss isn't separately parameterized, it's simply
        why that 15 comes out odd rather than the clean 16 of a whole
        16:0 acyl-CoA). The acetyl-CoA-derived remainder (``k - n_serine``)
        is still fit through the ordinary acetyl-CoA route; the ``n_serine``
        carbons are convolved with a separate, fitted serine-pool MID that's
        shared across every lipid in a sample, just like the acetyl-CoA pool
        ``a`` (see ``model.lipid_mid``'s ``serine`` argument and
        ``infer.FitResult.serine_table()``). Tails not present in this dict
        are ordinary acyl tails (backbone = 0).
    glycerol_carbons:
        Number of carbons in this lipid's glycerol backbone (3 for a
        standard glycerolipid, 0 for a species with no glycerol backbone,
        e.g. a sphingolipid). Unlike ``backbone``, these carbons are not
        part of any tail's own chain -- glycerol is esterified independently
        to each tail and to the head group, so structurally it behaves like
        a second, independent pool convolved alongside ``head`` rather than
        appended onto a tail (see ``model.lipid_mid``'s ``glycerol``
        argument). It's still a *per-sample* shared pool, just like the
        acetyl-CoA pool ``a`` and the serine pool, not a per-head-class pool
        like ``head`` (see ``infer.FitResult.glycerol_table()``). Only the
        backbone glycerol (esterified to both tails) is routed through this
        mechanism -- a head-side second glycerol (PG's polar head is itself
        glycerol) or head-side serine (PS) still stay lumped into
        ``head_carbons`` for now.
    unsat_weights:
        Maps tail index -> known, fixed ``(w0, w1, w2)`` population
        fractions (summing to 1) of that tail across three desaturation
        flavors: ``:0`` (saturated), ``:1`` (monounsaturated), and ``:2``
        (2 or more double bonds, i.e. polyunsaturated). Only valid for
        tails with ``tails[idx] >= UNSAT_MIN_CARBONS`` carbons, and mutually
        exclusive with ``backbone`` on the same index. ``:0`` and ``:1``
        each draw their old/new split from a separate, fitted, per-sample
        shared old-fraction (like the acetyl-CoA/serine/glycerol pools);
        ``:2`` is fixed at ``UNSAT_FLAVOR2_F_OLD`` (always old, never fit --
        see that constant's docstring). These weights are deliberately a
        *fixed input*, not a free parameter: since the old/new pieces are
        identical across flavors, a tail's predicted MID only ever depends
        on the single scalar ``w0*f_old_0 + w1*f_old_1 + w2*1.0`` (see
        ``model.unsat_effective_f_old``) -- if the weights were also free,
        that scalar would be reachable by infinitely many (weights,
        pool-value) combinations, making the two shared pools
        unidentifiable from a single tail's own data. Fixed weights break
        that degeneracy: multiple tails with *different* known weight
        compositions, sharing the same two pool values, jointly constrain
        them (see ``model.lipid_mid``'s ``unsat_f_old`` argument and
        ``infer.FitResult.unsat_f_old_table()``). Tails not present in this
        dict use the ordinary single free per-tail ``f_old`` instead.
    """

    name: str
    tails: list[int]
    head_carbons: int
    head_class: str
    backbone: dict[int, int] = field(default_factory=dict)
    glycerol_carbons: int = 0
    unsat_weights: dict[int, tuple[float, float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for idx, k in enumerate(self.tails):
            if k <= 0:
                raise ValueError(f"{self.name}: tail carbon counts must be positive, got {k}")
            if idx not in self.backbone and k % 2 != 0:
                raise ValueError(
                    f"{self.name}: tail carbon counts must be even and positive, got {k} "
                    "(odd-chain tails are not supported in v1, other than a backbone tail's "
                    "acetyl-CoA-derived remainder -- see `backbone`)"
                )
        if self.head_carbons < 0:
            raise ValueError(f"{self.name}: head_carbons must be >= 0")
        if self.glycerol_carbons < 0:
            raise ValueError(f"{self.name}: glycerol_carbons must be >= 0")
        for idx, n_serine in self.backbone.items():
            if idx < 0 or idx >= len(self.tails):
                raise ValueError(f"{self.name}: backbone references tail index {idx} out of range")
            k = self.tails[idx]
            if n_serine <= 0 or n_serine >= k:
                raise ValueError(
                    f"{self.name}: backbone serine-carbon count {n_serine} for tail {idx} (k={k}) "
                    "must be positive and less than the tail length"
                )
        for idx, weights in self.unsat_weights.items():
            if idx < 0 or idx >= len(self.tails):
                raise ValueError(f"{self.name}: unsat_weights references tail index {idx} out of range")
            if idx in self.backbone:
                raise ValueError(
                    f"{self.name}: tail {idx} is in both `backbone` and `unsat_weights` -- "
                    "a tail is either a serine-condensed backbone tail or a desaturation-flavor-split "
                    "acyl tail, not both"
                )
            k = self.tails[idx]
            if k < UNSAT_MIN_CARBONS:
                raise ValueError(
                    f"{self.name}: unsat_weights given for tail {idx} (k={k}), but the desaturation-flavor "
                    f"mechanism only applies to tails with >= {UNSAT_MIN_CARBONS} carbons"
                )
            if len(weights) != 3:
                raise ValueError(f"{self.name}: unsat_weights for tail {idx} must have exactly 3 entries, got {len(weights)}")
            if any(w < 0 for w in weights):
                raise ValueError(f"{self.name}: unsat_weights for tail {idx} must be non-negative, got {weights}")
            if abs(sum(weights) - 1.0) > 1e-6:
                raise ValueError(f"{self.name}: unsat_weights for tail {idx} must sum to 1, got {weights} (sum={sum(weights)})")

    @property
    def total_carbons(self) -> int:
        """Total carbon count of the full lipid (all tails + head + glycerol backbone)."""
        return sum(self.tails) + self.head_carbons + self.glycerol_carbons

    def backbone_for(self, tail_index: int) -> int:
        """Number of carbons this tail draws from the serine pool (0 if it's an ordinary acyl tail)."""
        return self.backbone.get(tail_index, 0)

    def unsat_weights_for(self, tail_index: int) -> tuple[float, float, float] | None:
        """Known (w0, w1, w2) desaturation-flavor weights for this tail, or None if it's not flavor-split."""
        return self.unsat_weights.get(tail_index)


_PER_SN_RE = re.compile(
    r"(?P<klass>[A-Za-z]+)\((?P<chains>\d+:\d+(?:/\d+:\d+)*)\)"
)
_SUMMED_RE = re.compile(
    r"(?P<klass>[A-Za-z]+)(?:_[A-Za-z0-9]+)?\((?P<total>\d+):(?P<unsat>\d+)\)"
)


def parse_lipid_name(name: str) -> LipidSpec:
    """Parse a per-sn lipid name like ``PC(16:0/18:1)`` into a LipidSpec.

    Only the per-sn form (individual chain lengths separated by ``/``) is
    supported automatically, since that is the only form that determines
    each tail's carbon count individually. A "summed composition" name like
    ``TG_NH4(52:2)`` is ambiguous about which tails make up the total and
    raises ``ValueError`` -- construct a :class:`LipidSpec` by hand instead.
    Sphingolipids (Cer, SM) also raise, since their sphingoid base is not a
    simple acetyl-CoA-derived tail.
    """
    upper = name.upper()
    klass_match = re.match(r"[A-Za-z]+", name)
    klass = klass_match.group(0).upper() if klass_match else ""
    if klass in _UNSUPPORTED_CLASSES:
        raise ValueError(
            f"'{name}': sphingolipid classes are not supported by the automatic parser "
            "(the sphingoid base is not a plain acetyl-CoA tail) -- construct a LipidSpec by hand"
        )

    per_sn = _PER_SN_RE.match(name)
    if per_sn:
        klass = per_sn.group("klass").upper()
        if klass not in HEAD_GROUP_CARBONS:
            raise ValueError(f"'{name}': unknown lipid class '{klass}'")
        chains = per_sn.group("chains").split("/")
        tails = [int(c.split(":")[0]) for c in chains]
        return LipidSpec(
            name=name,
            tails=tails,
            head_carbons=HEAD_GROUP_CARBONS[klass],
            head_class=klass,
            glycerol_carbons=GLYCEROL_BACKBONE_CARBONS,
        )

    summed = _SUMMED_RE.match(name)
    if summed:
        raise ValueError(
            f"'{name}': looks like a summed-composition name (total carbons:unsaturation) "
            "which does not determine individual tail lengths -- construct a LipidSpec by hand"
        )

    raise ValueError(f"'{name}': could not parse as a per-sn lipid name, e.g. 'PC(16:0/18:1)'")
