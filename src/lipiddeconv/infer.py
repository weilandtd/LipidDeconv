"""Fit the forward model to LC/MS labeling data.

Fits one acetyl-CoA MID per sample, one head-group MID **per lipid** (not
shared across a head class -- see ``LipidSpec.head_class``'s docstring), and
one old/new fraction (``f_old``) per (lipid, tail), jointly across every
lipid in a :class:`~lipiddeconv.io.Dataset` -- sharing ``a`` across many
tail lengths (and the desaturation-flavor pools across many flavor-split
tails, see below) is what makes the system identifiable at all despite the
head pool no longer being shared (see the plan's identifiability notes). A
dataset with any sphingoid-base (``LipidSpec.backbone``) tails
additionally fits one serine-pool MID per sample, shared the same way ``a``
is. A dataset with any glycerolipids (``LipidSpec.glycerol_carbons``)
additionally fits one glycerol-pool MID per sample, shared the same way. A
dataset with any flavor-split long-chain tails (``LipidSpec.unsat_weights``)
additionally fits one shared ``(f_old_0, f_old_1)`` desaturation-flavor pool
per sample.

The objective (``FitConfig.loss_kind``) is either plain weighted least
squares or a robust (epsilon-floored) KL divergence between the observed and
predicted MID -- no regularization term; JAX autodiff (see
``_jax_objective.py``) supplies the exact gradient/Jacobian and ``optax``
does the local optimization.

Typical use::

    result = fit(dataset)
    result.acetyl_coa_table()    # inferred acetyl-CoA MID per sample
    result.head_group_table()    # inferred head-group MID per lipid
    result.serine_table()        # inferred serine-pool MID per sample (backbone tails only)
    result.glycerol_table()      # inferred glycerol-pool MID per sample (glycerolipids only)
    result.unsat_f_old_table()   # inferred (f_old_0, f_old_1) desaturation-flavor pool per sample
    result.composition_table()   # per-sample, per-lipid, per-tail old/new fraction and pool
    result.predictions_table()   # observed vs. predicted mole fraction per observed mass channel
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
from lipiddeconv.model import dominant_unsat_flavor, lipid_mid, unsat_effective_f_old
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
        glycerol = self.struct["glycerol"][sample_id] if self.struct["glycerol"] is not None else None
        unsat_f_old = self.struct["unsat_f_old"][sample_id] if self.struct["unsat_f_old"] is not None else None
        return lipid_mid(
            spec,
            self.struct["a"][sample_id],
            self.struct["head"][lipid_id],
            serine=serine,
            glycerol=glycerol,
            unsat_f_old=unsat_f_old,
            f_old=self.struct["f_old"].get(lipid_id),
        )

    def predictions_table(self) -> pd.DataFrame:
        """Observed vs. predicted mole fraction per (sample, lipid, mass channel), tidy long format.

        One row per *observed* mass channel only (not the full
        ``0..total_carbons`` range ``predict()`` returns) -- the same
        comparison ``plot.plot_fit`` draws for one (lipid, sample) pair at a
        time, tabulated across every (lipid, sample) in the fit at once.
        Raw per-replicate rows sharing one (lipid_id, sample_id) are
        averaged first, same as ``plot_fit``, so a duplicated mass channel
        doesn't produce more than one row here.
        """
        rows = []
        for (lipid_id, sample_id), grp in self.dataset.observations.groupby(["lipid_id", "sample_id"], sort=False):
            if grp["mass"].duplicated().any():
                grp = grp.groupby("mass", as_index=False)["value"].mean()
            pred = self.predict(lipid_id, sample_id)
            for mass, observed in zip(grp["mass"], grp["value"]):
                mass = int(mass)
                rows.append(
                    {
                        "sample_id": sample_id,
                        "lipid_id": lipid_id,
                        "mass": mass,
                        "observed": observed,
                        "predicted": pred[mass],
                    }
                )
        df = pd.DataFrame(rows)
        df["residual"] = df["predicted"] - df["observed"]
        return df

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

    def glycerol_table(self) -> pd.DataFrame:
        """Inferred glycerol-pool MID per sample, tidy long format.

        Empty if the dataset has no glycerolipid (``LipidSpec.glycerol_carbons``)
        lipids -- no glycerol pool is fit in that case.
        """
        rows = []
        if self.struct["glycerol"] is not None:
            for sample, mid in self.struct["glycerol"].items():
                for i, p in enumerate(mid):
                    rows.append({"sample_id": sample, "mass": i, "value": p})
        return pd.DataFrame(rows)

    def unsat_f_old_table(self) -> pd.DataFrame:
        """Inferred shared desaturation-flavor old-fraction per sample, tidy long format.

        Columns: ``sample_id``, ``flavor`` (``0`` = saturated, ``1`` =
        monounsaturated), ``value``. Flavor ``2`` (2+ double bonds) is
        deliberately not included here -- it's a fixed constant
        (``lipiddeconv.spec.UNSAT_FLAVOR2_F_OLD``), not something this fit
        estimates. Empty if the dataset has no flavor-split
        (``LipidSpec.unsat_weights``) tails -- no such pool is fit in that
        case.
        """
        rows = []
        if self.struct["unsat_f_old"] is not None:
            for sample, (fo0, fo1) in self.struct["unsat_f_old"].items():
                rows.append({"sample_id": sample, "flavor": 0, "value": fo0})
                rows.append({"sample_id": sample, "flavor": 1, "value": fo1})
        return pd.DataFrame(rows)

    def head_group_table(self) -> pd.DataFrame:
        """Inferred head-group MID per lipid, tidy long format.

        Each lipid is independently fit its own head-group MID (not shared
        across a head class -- see ``LipidSpec.head_class``'s docstring), so
        ``lipid_id`` is the actual key here; ``head_class`` is included as a
        descriptive grouping column (e.g. for faceting a plot by class --
        see ``plot.plot_head_groups``), not because lipids of one class
        share a pool.
        """
        rows = [
            {"lipid_id": lipid, "head_class": self.dataset.specs[lipid].head_class, "mass": i, "value": p}
            for lipid, mid in self.struct["head"].items()
            for i, p in enumerate(mid)
        ]
        return pd.DataFrame(rows)

    def composition_table(self) -> pd.DataFrame:
        """Per (sample, lipid, tail): effective old-fraction and which pool it draws from.

        For an ordinary tail, ``old_fraction`` is its own independently-fit
        ``f_old`` (the same value across every sample in this fit -- ``f_old``
        has no per-sample structure of its own). For a flavor-split tail
        (``LipidSpec.unsat_weights``), it's the *effective* old-fraction
        derived from the tail's fixed flavor weights and this sample's
        shared ``(f_old_0, f_old_1)`` pool (``model.unsat_effective_f_old``)
        -- **not** the tail's own ``f_old`` free-parameter slot, which the
        forward model never references for these tails (see
        ``model.lipid_mid``'s docstring) and so would be meaningless to
        report; the freshly-assembled fraction is always ``1 - old_fraction``.

        ``pool`` names which underlying parameter ``old_fraction`` came
        from: ``"f_old"`` for an ordinary tail, ``"unsat:0"``/``"unsat:1"``/
        ``"unsat:2"`` for a flavor-split one (``model.dominant_unsat_flavor``
        picks the label when a tail's weights aren't purely one flavor).
        """
        rows = []
        for lipid, f_olds in self.struct["f_old"].items():
            spec = self.dataset.specs[lipid]
            for sample in self.struct["a"]:
                unsat_f_old = self.struct["unsat_f_old"][sample] if self.struct["unsat_f_old"] is not None else (0.0, 0.0)
                for i, fo in enumerate(f_olds):
                    uw = spec.unsat_weights_for(i)
                    if uw is not None:
                        old_fraction = unsat_effective_f_old(uw, unsat_f_old)
                        pool = f"unsat:{dominant_unsat_flavor(uw)}"
                    else:
                        old_fraction = fo
                        pool = "f_old"
                    rows.append(
                        {"sample_id": sample, "lipid_id": lipid, "tail": i, "pool": pool, "old_fraction": old_fraction}
                    )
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

    # One head MID per lipid -- no cross-lipid consistency check needed
    # (unlike the old per-head-class pool), since each lipid's head block is
    # sized from its own head_carbons alone.
    lipid_head_carbons: dict[str, int] = {lipid: dataset.specs[lipid].head_carbons for lipid in lipid_ids}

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

    glycerol_lengths: set[int] = set()
    for lipid in lipid_ids:
        spec = dataset.specs[lipid]
        if spec.glycerol_carbons > 0:
            glycerol_lengths.add(spec.glycerol_carbons)

    if len(glycerol_lengths) > 1:
        raise ValueError(
            f"dataset has glycerolipids with inconsistent glycerol-backbone carbon counts "
            f"{sorted(glycerol_lengths)} -- a single shared glycerol pool per sample requires "
            "every glycerolipid to draw the same number of glycerol carbons"
        )
    glycerol_length = glycerol_lengths.pop() if glycerol_lengths else None

    fit_unsat = any(dataset.specs[lipid].unsat_weights for lipid in lipid_ids)

    return ParamSpace(
        sample_ids=sample_ids,
        lipid_head_carbons=lipid_head_carbons,
        lipid_ids=lipid_ids,
        tail_counts=tail_counts,
        fit_serine=serine_length is not None,
        serine_length=serine_length,
        fit_glycerol=glycerol_length is not None,
        glycerol_length=glycerol_length,
        fit_unsat=fit_unsat,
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
        for lipid, mid in struct["head"].items():
            for i, p in enumerate(mid):
                record[f"head[{lipid}][M+{i}]"] = p
        for sample, mid in (struct["serine"] or {}).items():
            for i, p in enumerate(mid):
                record[f"serine[{sample}][M+{i}]"] = p
        for sample, mid in (struct["glycerol"] or {}).items():
            for i, p in enumerate(mid):
                record[f"glycerol[{sample}][M+{i}]"] = p
        for sample, (fo0, fo1) in (struct["unsat_f_old"] or {}).items():
            record[f"unsat_f_old[{sample}][0]"] = fo0
            record[f"unsat_f_old[{sample}][1]"] = fo1
        for lipid, fs in struct["f_old"].items():
            for i, fo in enumerate(fs):
                record[f"f_old[{lipid}][{i}]"] = fo
        records.append(record)

    return pd.DataFrame(records)
