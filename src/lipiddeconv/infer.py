"""Fit the forward model to LC/MS labeling data.

Fits one acetyl-CoA MID per sample, one head-group MID per head-group
class, and one old/new fraction (``f_old``) per (lipid, tail), jointly
across every lipid in a :class:`~lipiddeconv.io.Dataset` -- sharing ``a``
across many tail lengths and ``head`` across many lipids of one class is
what makes the system identifiable at all (see the plan's identifiability
notes). A dataset with any sphingoid-base (``LipidSpec.backbone``) tails
additionally fits one serine-pool MID per sample, shared the same way ``a``
is.

The objective (``FitConfig.loss_kind``) is either plain weighted least
squares or a robust (epsilon-floored) KL divergence between the observed and
predicted MID -- no regularization term; JAX autodiff (see
``_jax_objective.py``) supplies the exact gradient/Jacobian and ``optax``
does the local optimization.

Typical use::

    result = fit(dataset)
    result.acetyl_coa_table()    # inferred acetyl-CoA MID per sample
    result.head_group_table()    # inferred head-group MID per class
    result.serine_table()        # inferred serine-pool MID per sample (backbone tails only)
    result.composition_table()   # per-lipid, per-tail old/new fraction
    boot = bootstrap_fit(dataset)  # confidence intervals via replicate resampling
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd

from lipiddeconv import _jax_objective
from lipiddeconv.io import Dataset
from lipiddeconv.model import lipid_mid
from lipiddeconv.params import _LOGIT_BOUND, ParamSpace


@dataclass
class FitConfig:
    """Knobs controlling what is fit and how.

    loss_kind:
        The data-fit objective. ``"least_squares"`` (default): per-channel
        residuals ``(predicted - observed) / max(sigma, sigma_floor)``,
        summed squared. ``"kl"``: epsilon-floored ``KL(observed ||
        predicted)`` per (lipid, sample) group, summed -- more appropriate
        when you care about relative rather than absolute deviations across
        an MID's simplex. No regularization/ridge term either way.
    kl_floor:
        Epsilon floor clamping both the observed and predicted MID before
        taking the KL divergence, so a channel that is (numerically) exactly
        zero doesn't blow up ``log``. Only used when ``loss_kind == "kl"``.
    n_starts:
        Number of random multi-starts for the local optimizer; the lowest-
        cost result is kept. Mirrors the multi-start pattern already used
        for the two-component binomial fits in this group's prior work.
    sigma_floor:
        Minimum per-channel uncertainty used as the least-squares weight
        denominator, so near-zero observed channels don't dominate the fit.
        Applied as ``max(observed sigma, sigma_floor)``; if no ``sigma``
        column is present, every channel uses ``sigma_floor``. Only used
        when ``loss_kind == "least_squares"``.
    max_iter:
        Maximum L-BFGS iterations per (multi-)start.
    tol:
        Stop a local optimization early once the loss changes by less than
        this between iterations.
    seed:
        Random seed for multi-start initial guesses (and for bootstrap
        resampling in :func:`bootstrap_fit`).
    """

    loss_kind: str = "least_squares"
    kl_floor: float = 1e-6
    n_starts: int = 8
    sigma_floor: float = 0.01
    max_iter: int = 500
    tol: float = 1e-9
    seed: int = 0


@dataclass
class FitResult:
    space: ParamSpace
    struct: dict
    x: np.ndarray
    cost: float
    success: bool
    residuals: np.ndarray | None
    jacobian: np.ndarray | None
    dataset: Dataset
    config: FitConfig

    def predict(self, lipid_id: str, sample_id: str) -> np.ndarray:
        """Predicted MID for one (lipid, sample) under the fitted parameters."""
        spec = self.dataset.specs[lipid_id]
        serine = self.struct["serine"][sample_id] if self.struct["serine"] is not None else None
        return lipid_mid(
            spec,
            self.struct["a"][sample_id],
            self.struct["head"][spec.head_class],
            serine=serine,
            f_old=self.struct["f_old"].get(lipid_id),
        )

    def acetyl_coa_table(self) -> pd.DataFrame:
        """Inferred acetyl-CoA MID per sample, tidy long format."""
        rows = [
            {"sample_id": sample, "mass": i, "value": p}
            for sample, mid in self.struct["a"].items()
            for i, p in enumerate(mid)
        ]
        return pd.DataFrame(rows)

    def serine_table(self) -> pd.DataFrame:
        """Inferred serine-pool MID per sample, tidy long format.

        Empty if the dataset has no sphingoid-base (``LipidSpec.backbone``)
        tails -- no serine pool is fit in that case.
        """
        rows = []
        if self.struct["serine"] is not None:
            for sample, mid in self.struct["serine"].items():
                for i, p in enumerate(mid):
                    rows.append({"sample_id": sample, "mass": i, "value": p})
        return pd.DataFrame(rows)

    def head_group_table(self) -> pd.DataFrame:
        """Inferred head-group MID per head-group class, tidy long format."""
        rows = [
            {"head_class": cls, "mass": i, "value": p}
            for cls, mid in self.struct["head"].items()
            for i, p in enumerate(mid)
        ]
        return pd.DataFrame(rows)

    def composition_table(self) -> pd.DataFrame:
        """Per (lipid, tail) 'how was it made': fraction old/pre-existing vs. freshly assembled.

        ``old_fraction`` is ``f_old`` for that tail; the freshly-assembled
        fraction is ``1 - old_fraction`` and draws entirely from the
        sample's shared acetyl-CoA pool (see ``model.lipid_mid``).
        """
        rows = [
            {"lipid_id": lipid, "tail": i, "old_fraction": fo}
            for lipid, fs in self.struct["f_old"].items()
            for i, fo in enumerate(fs)
        ]
        return pd.DataFrame(rows)

    def param_names(self) -> list[str]:
        names = []
        for kind, key, offset, n_free, extra in self.space._blocks:
            for j in range(n_free):
                names.append(f"{kind}:{key}:{j}")
        return names

    def correlation_matrix(self) -> pd.DataFrame:
        """Parameter correlation matrix from the Jacobian at the optimum.

        Large off-diagonal entries flag parameters the data cannot separate
        (e.g. a head MID trading off against a tail's old fraction) -- read this
        alongside point estimates rather than trusting them blindly. Only
        available for ``loss_kind == "least_squares"`` fits, which have a
        residual vector to differentiate; ``"kl"`` fits have no analogous
        Jacobian.
        """
        if self.jacobian is None:
            raise ValueError("no Jacobian available for this fit")
        jtj = self.jacobian.T @ self.jacobian
        cov = np.linalg.pinv(jtj)
        d = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
        corr = cov / np.outer(d, d)
        names = self.param_names()
        return pd.DataFrame(corr, index=names, columns=names)


def build_param_space(dataset: Dataset, config: FitConfig) -> ParamSpace:
    obs_lipids = set(dataset.observations["lipid_id"].unique())
    missing = obs_lipids - set(dataset.specs.keys())
    if missing:
        raise ValueError(f"observations reference lipids with no LipidSpec: {sorted(missing)}")

    lipid_ids = sorted(obs_lipids)
    sample_ids = sorted(dataset.observations["sample_id"].unique())

    head_classes: dict[str, int] = {}
    for lipid in lipid_ids:
        spec = dataset.specs[lipid]
        prev = head_classes.get(spec.head_class)
        if prev is not None and prev != spec.head_carbons:
            raise ValueError(
                f"head class '{spec.head_class}' has inconsistent head_carbons across lipids "
                f"({prev} vs {spec.head_carbons} for '{lipid}')"
            )
        head_classes[spec.head_class] = spec.head_carbons

    tail_counts: dict[str, int] = {}
    serine_lengths: set[int] = set()
    for lipid in lipid_ids:
        spec = dataset.specs[lipid]
        tail_counts[lipid] = len(spec.tails)
        for i in range(len(spec.tails)):
            n_serine = spec.backbone_for(i)
            if n_serine > 0:
                serine_lengths.add(n_serine)

    if len(serine_lengths) > 1:
        raise ValueError(
            f"dataset has backbone tails with inconsistent serine-pool carbon counts "
            f"{sorted(serine_lengths)} -- a single shared serine pool per sample requires "
            "every backbone tail to draw the same number of serine carbons"
        )
    serine_length = serine_lengths.pop() if serine_lengths else None

    return ParamSpace(
        sample_ids=sample_ids,
        head_classes=head_classes,
        lipid_ids=lipid_ids,
        tail_counts=tail_counts,
        fit_serine=serine_length is not None,
        serine_length=serine_length,
    )


def _build_lbfgs_runner(loss_fn, max_iter: int, tol: float):
    """Compile one ``x0 -> (x_final, final_loss)`` L-BFGS run (via optax), once.

    The whole iterate-to-convergence loop lives inside a single
    ``jax.lax.while_loop``, jitted as one unit -- two things follow from
    that: (1) there's no host<->device sync between iterations the way a
    Python loop checking ``float(value)`` every step would have, so JAX's
    async dispatch isn't defeated; (2) the returned function is one Python
    object, so its XLA compilation is cached and reused verbatim across
    every multi-start restart (``fit()`` calls this once per fit and then
    invokes the result ``n_starts`` times) instead of recompiling per start
    -- recompiling on every restart, not the optimization itself, was the
    actual source of the slowness here.

    ``x`` is clipped to ``[-_LOGIT_BOUND, _LOGIT_BOUND]`` after every step as
    a lightweight stand-in for the box bounds scipy's ``least_squares`` used
    to enforce natively -- ``optax`` has no bounded L-BFGS, but the
    saturating softmax/sigmoid transforms already make this mostly a
    numerical safety net rather than a load-bearing constraint.
    """
    solver = optax.lbfgs()
    value_and_grad = jax.value_and_grad(loss_fn)
    max_iter = max(1, max_iter)

    def cond_fn(carry):
        i, _x, _state, _prev_value, converged = carry
        return (i < max_iter) & jnp.logical_not(converged)

    def body_fn(carry):
        i, x, state, prev_value, _converged = carry
        value, grad = value_and_grad(x)
        updates, state = solver.update(grad, state, x, value=value, grad=grad, value_fn=loss_fn)
        x = jnp.clip(optax.apply_updates(x, updates), -_LOGIT_BOUND, _LOGIT_BOUND)
        converged = jnp.abs(value - prev_value) < tol
        return i + 1, x, state, value, converged

    @jax.jit
    def run(x0):
        init = (jnp.array(0), x0, solver.init(x0), jnp.array(jnp.inf), jnp.array(False))
        _, x_final, _, value_final, _ = jax.lax.while_loop(cond_fn, body_fn, init)
        return x_final, value_final

    return run


def _run_lbfgs(run, x0: np.ndarray) -> tuple[np.ndarray, float, bool]:
    """Run a compiled optimizer (see :func:`_build_lbfgs_runner`) from ``x0``."""
    x_final, value_final = run(jnp.asarray(x0))
    final_loss = float(value_final)
    success = bool(np.isfinite(final_loss))
    return np.asarray(x_final), final_loss, success


def fit(dataset: Dataset, config: FitConfig = FitConfig()) -> FitResult:
    """Fit the forward model to ``dataset``, keeping the best of ``n_starts`` multi-starts."""
    if config.loss_kind not in ("least_squares", "kl"):
        raise ValueError(f"loss_kind must be 'least_squares' or 'kl', got '{config.loss_kind}'")
    dataset.validate()
    space = build_param_space(dataset, config)
    groups = list(dataset.observations.groupby(["lipid_id", "sample_id"], sort=False))
    rng = np.random.default_rng(config.seed)

    loss_fn = _jax_objective.build_loss_fn(space, dataset.specs, groups, config)
    run = _build_lbfgs_runner(loss_fn, config.max_iter, config.tol)

    best = None
    for _ in range(max(1, config.n_starts)):
        x0 = space.init_flat(rng)
        x, cost, success = _run_lbfgs(run, x0)
        if best is None or cost < best[1]:
            best = (x, cost, success)

    x, cost, success = best
    struct = space.unpack(x)

    residuals = None
    jacobian = None
    if config.loss_kind == "least_squares":
        residual_fn = _jax_objective.build_residual_fn(space, dataset.specs, groups, config.sigma_floor)
        x_jax = jnp.asarray(x)
        residuals = np.asarray(residual_fn(x_jax))
        jacobian = np.asarray(jax.jacfwd(residual_fn)(x_jax))

    return FitResult(
        space=space,
        struct=struct,
        x=x,
        cost=cost,
        success=success,
        residuals=residuals,
        jacobian=jacobian,
        dataset=dataset,
        config=config,
    )


def _resample_replicates(dataset: Dataset, rng: np.random.Generator) -> Dataset:
    """Case-resample replicates within each (lipid, sample) group.

    Whole replicates are resampled with replacement (preserving each
    replicate's across-mass-channel structure) and collapsed back to a
    mean/std per mass channel, so the result has the same shape as
    ``dataset.observations`` and can be re-fit directly.
    """
    df = dataset.observations
    pieces = []
    for (lipid, sample), grp in df.groupby(["lipid_id", "sample_id"], sort=False):
        reps = grp["replicate"].unique()
        chosen = rng.choice(reps, size=len(reps), replace=True)
        draws = [grp[grp["replicate"] == r] for r in chosen]
        combined = pd.concat(draws, ignore_index=True)
        agg = combined.groupby("mass")["value"].agg(value="mean", sigma="std").reset_index()
        agg["sigma"] = agg["sigma"].fillna(0.0)
        agg["lipid_id"] = lipid
        agg["sample_id"] = sample
        pieces.append(agg[["lipid_id", "sample_id", "mass", "value", "sigma"]])
    return Dataset(specs=dataset.specs, observations=pd.concat(pieces, ignore_index=True))


def bootstrap_fit(
    dataset: Dataset,
    config: FitConfig = FitConfig(),
    n_boot: int = 200,
    warm_start: bool = True,
) -> pd.DataFrame:
    """Nonparametric bootstrap over replicates: one refit per resample.

    Requires a ``replicate`` column in ``dataset.observations`` (present
    when loaded via ``io.load_long_format`` with its default
    ``replicate_col``). Returns one row per successful bootstrap draw with
    every acetyl-CoA / head-group / serine / f_old value as a column --
    take quantiles of the columns you care about for confidence intervals.
    """
    if "replicate" not in dataset.observations.columns:
        raise ValueError("bootstrap_fit requires a 'replicate' column in dataset.observations")

    base_fit = fit(dataset, config)
    boot_config = replace(config, n_starts=1)
    rng = np.random.default_rng(config.seed + 1)

    records = []
    for b in range(n_boot):
        resampled = _resample_replicates(dataset, rng)
        try:
            space = build_param_space(resampled, boot_config)
            groups = list(resampled.observations.groupby(["lipid_id", "sample_id"], sort=False))
            loss_fn = _jax_objective.build_loss_fn(space, resampled.specs, groups, boot_config)
            run = _build_lbfgs_runner(loss_fn, boot_config.max_iter, boot_config.tol)
            x0 = base_fit.x if (warm_start and space.size == base_fit.space.size) else space.init_flat(rng)
            x, _cost, _success = _run_lbfgs(run, x0)
            struct = space.unpack(x)
        except Exception:
            continue

        record = {"boot": b}
        for sample, mid in struct["a"].items():
            for i, p in enumerate(mid):
                record[f"a[{sample}][M+{i}]"] = p
        for cls, mid in struct["head"].items():
            for i, p in enumerate(mid):
                record[f"head[{cls}][M+{i}]"] = p
        for sample, mid in (struct["serine"] or {}).items():
            for i, p in enumerate(mid):
                record[f"serine[{sample}][M+{i}]"] = p
        for lipid, fs in struct["f_old"].items():
            for i, fo in enumerate(fs):
                record[f"f_old[{lipid}][{i}]"] = fo
        records.append(record)

    return pd.DataFrame(records)
