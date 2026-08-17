"""Lipid specification: tail lengths and head group.

A :class:`LipidSpec` is the structural description of one lipid species --
how many tails it has and how long each is, how many carbons its head group
carries, and (for a sphingoid-base tail) how many of that tail's carbons
come from a serine condensation rather than the acetyl-CoA pool. It says
nothing about labeling; that lives in the model parameters (see
``lipiddeconv.model``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Carbon count of each head group, glycerol backbone included (the backbone
# carbons are not part of any tail, so they belong here). Values follow
# standard lipid class carbon counts:
#   PA/DG/TG: glycerol only (3C) -- TG/DG head carbons are just the backbone,
#     the "head" beyond backbone is absent or negligible for TG.
#   PE: glycerol (3C) + ethanolamine (2C) = 5C
#   PG: glycerol (3C) + glycerol (3C) = 6C
#   PS: glycerol (3C) + serine (3C) = 6C
#   PC: glycerol (3C) + choline (5C) = 8C
#   PI: glycerol (3C) + inositol (6C) = 9C
HEAD_GROUP_CARBONS: dict[str, int] = {
    "PA": 3,
    "DG": 3,
    "TG": 3,
    "PE": 5,
    "PG": 6,
    "PS": 6,
    "PC": 8,
    "PI": 9,
}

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
        Number of carbons in the head group (backbone included).
    head_class:
        Which head-group MID pool this lipid shares, e.g. ``"PC"``. Lipids
        with the same ``head_class`` are fit with one shared head MID.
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
    """

    name: str
    tails: list[int]
    head_carbons: int
    head_class: str
    backbone: dict[int, int] = field(default_factory=dict)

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
        for idx, n_serine in self.backbone.items():
            if idx < 0 or idx >= len(self.tails):
                raise ValueError(f"{self.name}: backbone references tail index {idx} out of range")
            k = self.tails[idx]
            if n_serine <= 0 or n_serine >= k:
                raise ValueError(
                    f"{self.name}: backbone serine-carbon count {n_serine} for tail {idx} (k={k}) "
                    "must be positive and less than the tail length"
                )

    @property
    def total_carbons(self) -> int:
        """Total carbon count of the full lipid (all tails + head)."""
        return sum(self.tails) + self.head_carbons

    def backbone_for(self, tail_index: int) -> int:
        """Number of carbons this tail draws from the serine pool (0 if it's an ordinary acyl tail)."""
        return self.backbone.get(tail_index, 0)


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
        )

    summed = _SUMMED_RE.match(name)
    if summed:
        raise ValueError(
            f"'{name}': looks like a summed-composition name (total carbons:unsaturation) "
            "which does not determine individual tail lengths -- construct a LipidSpec by hand"
        )

    raise ValueError(f"'{name}': could not parse as a per-sn lipid name, e.g. 'PC(16:0/18:1)'")
