"""JAX-native mirror of the forward model, used only to build the fit objective.

``mid.py`` / ``model.py`` / ``params.py`` stay plain numpy: they're the public,
eagerly-validated API (``FitResult.predict``, the various ``*_table`` methods,
``plot.py``) and JAX tracing can't tolerate their data-dependent ``raise``s.
This module re-implements just the pure math needed to predict a lipid's MID
from a flat, unconstrained parameter vector, in ``jax.numpy``, so
``infer.py`` can get an exact autodiff gradient/Jacobian of the fit objective
instead of a finite-difference one.

Every shape here (tail lengths, head-group size, number of groups) comes from
a :class:`~lipiddeconv.spec.LipidSpec` or
:class:`~lipiddeconv.params.ParamSpace`, both plain Python objects fixed
before tracing -- only the numeric *values* (acetyl-CoA MIDs, head MIDs,
old/new fractions, ...) are traced. That's what makes it safe to keep the same
"pure functional composition of convolutions" structure as ``model.py``/
``mid.py`` without hitting JAX's usual objections to shape-changing or
data-dependent control flow.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from lipiddeconv.spec import UNSAT_FLAVOR2_F_OLD

# Deconvolved isotopologue fractions span many orders of magnitude (KL's
# epsilon floor in particular), and this whole pipeline mirrors a
# float64 numpy reference -- enable x64 globally so gradients/optimization
# don't silently degrade to float32.
jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# params.py mirror: unconstrained -> constrained transforms
# ---------------------------------------------------------------------------


def simplex_forward(logits: jnp.ndarray) -> jnp.ndarray:
    """``m-1`` free reals -> a full m-simplex (last logit pinned to 0)."""
    full = jnp.concatenate([logits, jnp.zeros(1, dtype=logits.dtype)])
    return jax.nn.softmax(full)


def sigmoid(x: jnp.ndarray) -> jnp.ndarray:
    return jax.nn.sigmoid(x)


def unpack(x: jnp.ndarray, space) -> dict:
    """JAX-traced equivalent of ``ParamSpace.unpack`` -- same structure, jnp leaves.

    ``space._blocks`` is a static Python list (kind, key, offset, n_free,
    extra) built once per fit; iterating it in plain Python is fine since it
    doesn't depend on any traced value, only ``x``'s static offsets do.
    """
    struct: dict = {"a": {}, "head": {}, "serine": None, "glycerol": None, "unsat_f_old": None, "f_old": {}}
    if space.fit_serine:
        struct["serine"] = {}
    if space.fit_glycerol:
        struct["glycerol"] = {}
    if space.fit_unsat:
        struct["unsat_f_old"] = {}
    for kind, key, offset, n_free, extra in space._blocks:
        block = x[offset : offset + n_free]
        if kind == "a":
            struct["a"][key] = simplex_forward(block)
        elif kind == "head":
            struct["head"][key] = simplex_forward(block)
        elif kind == "serine":
            struct["serine"][key] = simplex_forward(block)
        elif kind == "glycerol":
            struct["glycerol"][key] = simplex_forward(block)
        elif kind == "unsat_f_old":
            struct["unsat_f_old"][key] = [sigmoid(block[0]), sigmoid(block[1])]
        elif kind == "f_old":
            lipid, i = key
            struct["f_old"].setdefault(lipid, [])
            struct["f_old"][lipid].append(sigmoid(block[0]))
    return struct


# ---------------------------------------------------------------------------
# mid.py mirror: MID primitives (no raises -- inputs are already valid by
# construction, coming out of simplex_forward/sigmoid)
# ---------------------------------------------------------------------------


def normalize(v: jnp.ndarray) -> jnp.ndarray:
    v = jnp.clip(v, 0.0, None)
    return v / jnp.sum(v)


def pad(v: jnp.ndarray, length: int) -> jnp.ndarray:
    """Zero-pad ``v`` out to ``length`` entries (``length`` is always a static int)."""
    n = v.shape[0]
    if n == length:
        return v
    return jnp.concatenate([v, jnp.zeros(length - n, dtype=v.dtype)])


def delta(n: int, length: int) -> jnp.ndarray:
    """A point mass at M+n: the MID of an unlabeled (or fully known) pool."""
    return jnp.zeros(length, dtype=jnp.float64).at[n].set(1.0)


def convolve(*mids: jnp.ndarray) -> jnp.ndarray:
    result = mids[0]
    for m in mids[1:]:
        result = jnp.convolve(result, m)
    return result


def conv_power(v: jnp.ndarray, n: int) -> jnp.ndarray:
    """Self-convolve ``v`` with itself ``n`` times (``n`` a static int)."""
    if n == 0:
        return jnp.array([1.0], dtype=jnp.float64)
    result = None
    base = v
    while n > 0:
        if n & 1:
            result = base if result is None else jnp.convolve(result, base)
        n >>= 1
        if n:
            base = jnp.convolve(base, base)
    return result


def single_carbon_marginal(unit: jnp.ndarray) -> jnp.ndarray:
    """Marginal MID of one (of two, exchangeable) carbons in a 2-carbon unit.

    Mirrors ``mid.single_carbon_marginal`` -- see its docstring.
    """
    p_labeled = 0.5 * unit[1] + unit[2]
    return jnp.stack([1.0 - p_labeled, p_labeled])


def acetyl_chain_mid(a: jnp.ndarray, n_carbons: int) -> jnp.ndarray:
    """MID of an ``n_carbons``-long chain built from acetyl-CoA units, any parity.

    Mirrors ``model.acetyl_chain_mid`` -- ``n_carbons`` is always a static
    int (derived from a ``LipidSpec``), so the even/odd branch is a plain
    Python ``if``, not a traced one.
    """
    n_full, remainder = divmod(n_carbons, 2)
    chain = conv_power(a, n_full)
    if remainder:
        chain = convolve(chain, single_carbon_marginal(a))
    return chain


# ---------------------------------------------------------------------------
# model.py mirror: forward model
# ---------------------------------------------------------------------------


def tail_mid(a, k: int, *, f_old=0.0, n_serine: int = 0, serine=None) -> jnp.ndarray:
    """Mirrors ``model.tail_mid`` -- see its docstring."""
    k_acyl = k - n_serine
    new_acyl = acetyl_chain_mid(a, k_acyl)
    # n_serine is a static Python int (from a plain-Python LipidSpec, fixed
    # pre-trace), so this is a jit-safe Python-level branch, same as the
    # `if remainder:` branch in acetyl_chain_mid above.
    if n_serine > 0:
        serine_mid = (
            delta(0, n_serine + 1) if serine is None else pad(jnp.asarray(serine, dtype=jnp.float64), n_serine + 1)
        )
        new_piece = convolve(new_acyl, serine_mid)  # (k_acyl+1) + (n_serine+1) - 1 == k+1
    else:
        new_piece = pad(new_acyl, k + 1)

    old_piece = delta(0, k + 1)
    return f_old * old_piece + (1.0 - f_old) * new_piece


def unsat_effective_f_old(weights, f_old_01):
    """Mirrors ``model.unsat_effective_f_old`` -- see its docstring."""
    w0, w1, w2 = weights
    f_old_0, f_old_1 = f_old_01
    return w0 * f_old_0 + w1 * f_old_1 + w2 * UNSAT_FLAVOR2_F_OLD


def lipid_mid(spec, a, head, *, serine=None, glycerol=None, unsat_f_old=None, f_old=None) -> jnp.ndarray:
    head_pieces = [pad(jnp.asarray(head, dtype=jnp.float64), spec.head_carbons + 1)]
    if spec.glycerol_carbons > 0:
        glycerol_mid = (
            delta(0, spec.glycerol_carbons + 1)
            if glycerol is None
            else pad(jnp.asarray(glycerol, dtype=jnp.float64), spec.glycerol_carbons + 1)
        )
        head_pieces.append(glycerol_mid)

    if len(spec.tails) == 0:
        return normalize(convolve(*head_pieces))

    if f_old is None:
        f_old = [0.0] * len(spec.tails)
    tail_pieces = []
    for i, k in enumerate(spec.tails):
        # unsat_weights_for(i) is a static Python value from a plain-Python
        # LipidSpec, fixed pre-trace -- same jit-safe branch pattern as
        # n_serine/backbone_for above.
        uw = spec.unsat_weights_for(i)
        fo = unsat_effective_f_old(uw, unsat_f_old if unsat_f_old is not None else (0.0, 0.0)) if uw is not None else f_old[i]
        tail_pieces.append(tail_mid(a, k, f_old=fo, n_serine=spec.backbone_for(i), serine=serine))
    return normalize(convolve(*tail_pieces, *head_pieces))


# ---------------------------------------------------------------------------
# Objective builders
# ---------------------------------------------------------------------------


def _prepare_groups(groups):
    """Pull the per-group (lipid_id, sample_id, masses, values, sigma_col) out of
    pandas once, up front -- these are constants w.r.t. the parameter vector."""
    prepared = []
    for (lipid_id, sample_id), grp in groups:
        masses = jnp.asarray(grp["mass"].to_numpy(), dtype=jnp.int32)
        values = jnp.asarray(grp["value"].to_numpy(dtype=float), dtype=jnp.float64)
        sigma_col = grp["sigma"].to_numpy(dtype=float) if "sigma" in grp.columns else None
        prepared.append((lipid_id, sample_id, masses, values, sigma_col))
    return prepared


def _predict(struct: dict, spec, lipid_id: str, sample_id: str) -> jnp.ndarray:
    serine = struct["serine"][sample_id] if struct["serine"] is not None else None
    glycerol = struct["glycerol"][sample_id] if struct["glycerol"] is not None else None
    unsat_f_old = struct["unsat_f_old"][sample_id] if struct["unsat_f_old"] is not None else None
    return lipid_mid(
        spec,
        struct["a"][sample_id],
        struct["head"][lipid_id],
        serine=serine,
        glycerol=glycerol,
        unsat_f_old=unsat_f_old,
        f_old=struct["f_old"].get(lipid_id),
    )


def build_residual_fn(space, specs: dict, groups, sigma_floor: float):
    """``x -> residual vector`` for the least-squares loss (no ridge terms)."""
    prepared = []
    for lipid_id, sample_id, masses, values, sigma_col in _prepare_groups(groups):
        sigma_np = np.maximum(sigma_col, sigma_floor) if sigma_col is not None else np.full(len(masses), sigma_floor)
        prepared.append((lipid_id, sample_id, masses, values, jnp.asarray(sigma_np, dtype=jnp.float64)))

    def residual_fn(x):
        struct = unpack(x, space)
        blocks = []
        for lipid_id, sample_id, masses, values, sigma in prepared:
            pred = _predict(struct, specs[lipid_id], lipid_id, sample_id)
            blocks.append((pred[masses] - values) / sigma)
        return jnp.concatenate(blocks)

    return residual_fn


def build_kl_loss_fn(space, specs: dict, groups, floor: float):
    """``x -> scalar`` epsilon-floored ``KL(target || predicted)``, summed over groups.

    Both sides are clipped to ``floor`` and renormalized over the observed
    mass channels before the divergence is taken -- a no-op when a group
    reports the full MID (the common case), and what keeps this a
    well-defined divergence when it only reports a subset.
    """
    prepared = _prepare_groups(groups)

    def loss_fn(x):
        struct = unpack(x, space)
        total = 0.0
        for lipid_id, sample_id, masses, values, _sigma_col in prepared:
            pred = _predict(struct, specs[lipid_id], lipid_id, sample_id)
            p = jnp.clip(values, floor, None)
            p = p / jnp.sum(p)
            q = jnp.clip(pred[masses], floor, None)
            q = q / jnp.sum(q)
            total = total + jnp.sum(p * jnp.log(p / q))
        return total

    return loss_fn


def build_loss_fn(space, specs: dict, groups, config):
    """``x -> scalar`` loss for ``config.loss_kind`` ("least_squares" or "kl")."""
    if config.loss_kind == "least_squares":
        residual_fn = build_residual_fn(space, specs, groups, config.sigma_floor)
        return lambda x: 0.5 * jnp.sum(residual_fn(x) ** 2)
    if config.loss_kind == "kl":
        return build_kl_loss_fn(space, specs, groups, config.kl_floor)
    raise ValueError(f"loss_kind must be 'least_squares' or 'kl', got '{config.loss_kind}'")
