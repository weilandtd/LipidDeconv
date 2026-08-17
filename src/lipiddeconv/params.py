"""Unconstrained <-> constrained parameter transforms and packing.

The forward model's natural parameters live on simplices (MIDs) and the
unit interval (per-tail ``f_old``). Gradient-free-friendly bounded least
squares works better in an unconstrained space, so every constrained
parameter is represented internally as a handful of free reals and only
mapped to its constrained form inside the model call.

:class:`ParamSpace` is the piece that decides, once per :class:`~lipiddeconv.io.Dataset`,
*which* parameters actually need to be free -- one acetyl-CoA MID per
sample, one head-group MID per head-group class, an optional shared serine
MID per sample (only if the dataset has any sphingoid-base tails), and one
``f_old`` scalar per (lipid, tail).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_LOGIT_BOUND = 12.0  # softmax/logistic saturates well before this; keeps the optimizer's domain finite


def simplex_forward(logits: np.ndarray) -> np.ndarray:
    """``m-1`` free reals -> a full m-simplex (last logit pinned to 0)."""
    logits = np.asarray(logits, dtype=float)
    full = np.append(logits, 0.0)
    ex = np.exp(full - full.max())
    return ex / ex.sum()


def simplex_inverse(p: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """A full m-simplex -> ``m-1`` free reals (inverse of :func:`simplex_forward`)."""
    p = np.clip(np.asarray(p, dtype=float), eps, None)
    logp = np.log(p)
    return (logp - logp[-1])[:-1]


def logit(x: float, eps: float = 1e-9) -> float:
    x = min(max(x, eps), 1 - eps)
    return float(np.log(x / (1 - x)))


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


@dataclass
class ParamSpace:
    """Maps between a flat optimizer vector and the model's structured parameters.

    Built once from a dataset's samples/lipids/head-classes; reused across
    multi-start restarts and bootstrap refits of the same problem.
    """

    sample_ids: list[str]
    head_classes: dict[str, int]  # head_class -> head_carbons
    lipid_ids: list[str]
    tail_counts: dict[str, int]  # lipid_id -> number of tails
    fit_serine: bool = False
    serine_length: int | None = None  # shared serine-pool carbon count, if fit_serine

    _blocks: list[tuple] = field(default_factory=list, repr=False)
    _size: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        blocks = []
        offset = 0

        def add(kind: str, key, n_free: int, extra=None) -> None:
            nonlocal offset
            blocks.append((kind, key, offset, n_free, extra))
            offset += n_free

        for s in self.sample_ids:
            add("a", s, 2)  # 3-simplex -> 2 free reals
        if self.fit_serine:
            for s in self.sample_ids:
                add("serine", s, self.serine_length)  # (serine_length+1)-simplex -> serine_length free reals
        for cls, h in self.head_classes.items():
            add("head", cls, h)  # (h+1)-simplex -> h free reals
        for lipid in self.lipid_ids:
            for i in range(self.tail_counts[lipid]):
                add("f_old", (lipid, i), 1)  # unit interval -> 1 free real

        self._blocks = blocks
        self._size = offset

    @property
    def size(self) -> int:
        return self._size

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.full(self._size, -_LOGIT_BOUND)
        hi = np.full(self._size, _LOGIT_BOUND)
        return lo, hi

    def init_flat(self, rng: np.random.Generator, scale: float = 0.5) -> np.ndarray:
        """A random unconstrained starting vector (near-uniform simplices, jittered)."""
        return rng.normal(scale=scale, size=self._size)

    def unpack(self, x: np.ndarray) -> dict:
        x = np.asarray(x, dtype=float)
        struct: dict = {"a": {}, "head": {}, "serine": None, "f_old": {}}
        if self.fit_serine:
            struct["serine"] = {}
        for kind, key, offset, n_free, extra in self._blocks:
            block = x[offset : offset + n_free]
            if kind == "a":
                struct["a"][key] = simplex_forward(block)
            elif kind == "head":
                struct["head"][key] = simplex_forward(block)
            elif kind == "serine":
                struct["serine"][key] = simplex_forward(block)
            elif kind == "f_old":
                lipid, i = key
                struct["f_old"].setdefault(lipid, [])
                struct["f_old"][lipid].append(sigmoid(float(block[0])))
        return struct

    def pack_guess(
        self,
        *,
        a: dict[str, np.ndarray],
        head: dict[str, np.ndarray],
        serine: dict[str, np.ndarray] | None = None,
        f_old: dict[str, list[float]] | None = None,
    ) -> np.ndarray:
        """Pack a structured initial guess into a flat vector (inverse of :meth:`unpack`).

        Any parameter omitted from the guess dicts falls back to a neutral
        default (uniform simplex / f_old=0, i.e. entirely freshly assembled).
        """
        f_old = f_old or {}
        x = np.zeros(self._size)
        for kind, key, offset, n_free, extra in self._blocks:
            if kind == "a":
                x[offset : offset + n_free] = simplex_inverse(a[key])
            elif kind == "head":
                x[offset : offset + n_free] = simplex_inverse(head[key])
            elif kind == "serine":
                default = np.zeros(self.serine_length + 1)
                default[0] = 1.0
                src = (serine or {}).get(key, default)
                x[offset : offset + n_free] = simplex_inverse(src)
            elif kind == "f_old":
                lipid, i = key
                f = f_old.get(lipid, [1e-6] * (i + 1))[i]
                x[offset] = logit(float(f))
        return x
