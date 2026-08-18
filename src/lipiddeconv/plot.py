"""Fit diagnostics: measured-vs-predicted MIDs, inferred pools, old/new composition.

Every function returns the ``matplotlib.axes.Axes`` (or array of Axes) it
drew on, so a caller can keep customizing (titles, saving, ``plt.show()``)
in their own notebook rather than being stuck with whatever this module
picked.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from lipiddeconv.infer import FitResult

_STYLE = {"font.size": 12}

# One color per `composition_table()` "pool" -- "f_old" (blue) matches the
# single "new" color this module always used, so an ordinary-tails-only fit
# still looks the same as before; the 3 desaturation-flavor pools each get
# their own color so plot_composition's stacked bars visually "split out"
# which pool a tail's labeling comes from.
_POOL_COLORS = {
    "f_old": "#4C72B0",  # blue -- ordinary, independently-fit per-tail f_old
    "unsat:0": "#55A868",  # green -- saturated flavor pool
    "unsat:1": "#DD8452",  # orange -- monounsaturated flavor pool
    "unsat:2": "#C44E52",  # red -- polyunsaturated (2+ double bonds) flavor pool
}
_POOL_TITLES = {
    "f_old": "Ordinary tails (independent f_old)",
    "unsat:0": "Saturated (:0) flavor pool",
    "unsat:1": "Monounsaturated (:1) flavor pool",
    "unsat:2": "Polyunsaturated (:2) flavor pool",
}


def _resolve_sample_id(df, sample_id: str | None) -> str:
    """Pick which sample's rows to plot from a `composition_table()`-shaped frame.

    A flavor-split tail's old-fraction varies by sample (it's derived from
    that sample's own shared unsat pool), so `composition_table()` now has
    one row per (sample, lipid, tail) rather than one row per (lipid, tail)
    -- callers plotting a single-sample fit (the common case: `fit()` is
    usually called once per sample/condition) don't need to think about
    this, but a multi-sample fit needs to say which one it wants.
    """
    samples = sorted(df["sample_id"].unique())
    if sample_id is not None:
        if sample_id not in samples:
            raise ValueError(f"sample_id '{sample_id}' not found among {samples}")
        return sample_id
    if len(samples) != 1:
        raise ValueError(f"result spans {len(samples)} samples {samples} -- pass sample_id= to pick one")
    return samples[0]


def plot_fit(result: FitResult, lipid_id: str, sample_id: str, ax=None):
    """Bar plot of measured vs. predicted MID for one (lipid, sample).

    ``predicted`` is drawn from the full-length ``lipid_mid`` output, indexed
    down to just the observed mass channels -- if those don't cover the
    lipid's whole ``0..total_carbons`` range (e.g. a real LC/MS panel that
    didn't report every high-mass channel), both bar sets sum to less than 1
    by construction, not from a bug here.
    """
    with plt.rc_context(_STYLE):
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 3.5))

        pred = result.predict(lipid_id, sample_id)
        obs = result.dataset.observations
        grp = obs[(obs["lipid_id"] == lipid_id) & (obs["sample_id"] == sample_id)]

        if grp["mass"].duplicated().any():
            # Multiple rows per mass channel -- raw per-replicate observations
            # sharing one (lipid_id, sample_id), as Dataset.observations keeps
            # them. Plotting those rows directly would silently overdraw one
            # replicate on top of the others at the same M+n bar (each mass
            # channel would include every replicate's own M+0..M+k, which
            # individually sum to 1, so the raw selection sums to
            # n_replicates, not 1) instead of showing one clean aggregate --
            # average them first, over every mass channel including M+0.
            grp = grp.groupby("mass", as_index=False).agg(value=("value", "mean"), sigma=("value", "std"))
            grp["sigma"] = grp["sigma"].fillna(0.0)
        grp = grp.sort_values("mass")

        width = 0.4
        masses = grp["mass"].to_numpy()
        ax.bar(masses - width / 2, grp["value"], width=width, label="observed", color="#4C72B0")
        if "sigma" in grp.columns:
            ax.errorbar(masses - width / 2, grp["value"], yerr=grp["sigma"], fmt="none", ecolor="black", capsize=2)
        ax.bar(masses + width / 2, pred[masses], width=width, label="predicted", color="#DD8452")

        ax.set_xlabel("M+n")
        ax.set_ylabel("mole fraction")
        ax.set_title(f"{lipid_id} ({sample_id})")
        ax.legend(frameon=False)
        ax.set_xticks(masses)
        return ax


def plot_acetyl_coa(result: FitResult, ax=None):
    """Bar plot of the inferred acetyl-CoA MID(s), one group of bars per sample."""
    with plt.rc_context(_STYLE):
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 3.5))
        df = result.acetyl_coa_table()
        sns.barplot(data=df, x="mass", y="value", hue="sample_id", ax=ax)
        ax.set_xlabel("M+n")
        ax.set_ylabel("mole fraction")
        ax.set_title("Inferred acetyl-CoA labeling")
        return ax


def plot_serine(result: FitResult, ax=None):
    """Bar plot of the inferred serine-pool MID(s), one group of bars per sample.

    Raises if the dataset has no sphingoid-base (``LipidSpec.backbone``)
    tails -- no serine pool is fit in that case (see
    ``infer.FitResult.serine_table``).
    """
    with plt.rc_context(_STYLE):
        df = result.serine_table()
        if df.empty:
            raise ValueError("no sphingoid-base (LipidSpec.backbone) tails in this fit -- nothing to plot")
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 3.5))
        sns.barplot(data=df, x="mass", y="value", hue="sample_id", ax=ax)
        ax.set_xlabel("M+n")
        ax.set_ylabel("mole fraction")
        ax.set_title("Inferred serine-pool labeling")
        return ax


def plot_glycerol(result: FitResult, ax=None):
    """Bar plot of the inferred glycerol-pool MID(s), one group of bars per sample.

    Raises if the dataset has no glycerolipid (``LipidSpec.glycerol_carbons``)
    lipids -- no glycerol pool is fit in that case (see
    ``infer.FitResult.glycerol_table``).
    """
    with plt.rc_context(_STYLE):
        df = result.glycerol_table()
        if df.empty:
            raise ValueError("no glycerolipid (LipidSpec.glycerol_carbons) lipids in this fit -- nothing to plot")
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 3.5))
        sns.barplot(data=df, x="mass", y="value", hue="sample_id", ax=ax)
        ax.set_xlabel("M+n")
        ax.set_ylabel("mole fraction")
        ax.set_title("Inferred glycerol-pool labeling")
        return ax


_UNSAT_FLAVOR_LABELS = {0: ":0 (saturated)", 1: ":1 (monounsaturated)"}


def plot_unsat_pool(result: FitResult, ax=None):
    """Bar plot of the inferred shared desaturation-flavor pool, one group of
    bars per sample -- the ``(f_old_0, f_old_1)`` old-fraction pair every
    flavor-split tail (``LipidSpec.unsat_weights``) draws from (see
    ``model.unsat_effective_f_old``). Flavor ``:2`` isn't plotted here since
    it's a fixed constant (``spec.UNSAT_FLAVOR2_F_OLD``), not fit data -- see
    ``infer.FitResult.unsat_f_old_table``.

    Raises if the dataset has no flavor-split tails -- no such pool is fit
    in that case.
    """
    with plt.rc_context(_STYLE):
        df = result.unsat_f_old_table()
        if df.empty:
            raise ValueError("no flavor-split (LipidSpec.unsat_weights) tails in this fit -- nothing to plot")
        df = df.copy()
        df["flavor"] = df["flavor"].map(_UNSAT_FLAVOR_LABELS)
        if ax is None:
            _, ax = plt.subplots(figsize=(4.5, 3.5))
        sns.barplot(data=df, x="flavor", y="value", hue="sample_id", ax=ax)
        ax.set_xlabel("desaturation flavor")
        ax.set_ylabel("old fraction (f_old)")
        ax.set_title("Inferred desaturation-flavor pool")
        return ax


def plot_head_groups(result: FitResult, axes=None):
    """One subplot per head-group class, each showing every lipid of that
    class's own inferred head-group MID, grouped by lipid.

    Head-group MIDs are fit independently *per lipid*, not shared across a
    class (see ``infer.FitResult.head_group_table``) -- faceting by class
    and grouping by lipid within each panel shows how much lipids sharing a
    class actually agree or differ, rather than assuming (as the old
    per-class-shared-pool version of this plot implicitly did) that they
    must look the same. Lipids with no head-group carbons at all
    (``LipidSpec.head_carbons == 0``, e.g. DG/TG/PA -- nothing beyond the
    glycerol backbone) are skipped: their "head MID" is a trivial point mass
    at M+0 by construction, nothing to show. When ``axes`` is left to
    auto-create, panels wrap onto a new row after 3 columns rather than
    growing into one wide row; any unused grid cells in a partial last row
    are hidden. Returns the array of Axes actually drawn on (one per class
    with at least one head_carbons >= 1 lipid -- not the full grid, if the
    last row is partial).
    """
    with plt.rc_context(_STYLE):
        df = result.head_group_table()
        df = df[df["lipid_id"].map(lambda lipid: result.dataset.specs[lipid].head_carbons >= 1)]
        classes = sorted(df["head_class"].unique())
        if not classes:
            raise ValueError("no lipid with head_carbons >= 1 to plot")

        if axes is None:
            n_cols = min(3, len(classes))
            n_rows = -(-len(classes) // n_cols)  # ceil division -- wraps after 3 columns
            _, grid = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)
            flat = grid.flatten()
            for ax in flat[len(classes):]:
                ax.axis("off")  # unused cells in the last, possibly-partial row
            axes = flat[: len(classes)]
        elif len(axes) != len(classes):
            raise ValueError(f"need {len(classes)} axes (one per class present: {classes}), got {len(axes)}")

        for ax, cls in zip(axes, classes):
            sub = df[df["head_class"] == cls]
            sns.barplot(data=sub, x="mass", y="value", hue="lipid_id", ax=ax)
            ax.set_xlabel("M+n")
            ax.set_ylabel("mole fraction")
            ax.set_title(cls)
            ax.legend(frameon=False, fontsize=8)

        return axes


def plot_composition(result: FitResult, sample_id: str | None = None, ax=None):
    """Stacked bar of each (lipid, tail)'s old (pre-existing) vs. newly-assembled fraction.

    The "new" segment is colored by which pool the tail's old-fraction comes
    from (see ``infer.FitResult.composition_table``'s ``pool`` column) --
    ordinary per-tail ``f_old`` tails are blue, exactly as this plot always
    drew "new"; a flavor-split tail (``LipidSpec.unsat_weights``) is colored
    by its dominant desaturation flavor instead, so the different fatty-acid
    pools contributing to a fit are visually distinguishable in one panel.
    For a clearer, fully separated view, see :func:`plot_composition_by_pool`.

    ``sample_id`` is required only if ``result`` was fit across more than one
    sample (a flavor-split tail's old-fraction varies by sample; an ordinary
    tail's doesn't) -- see :func:`_resolve_sample_id`.
    """
    with plt.rc_context(_STYLE):
        comp = result.composition_table()
        sample_id = _resolve_sample_id(comp, sample_id)
        comp = comp[comp["sample_id"] == sample_id].reset_index(drop=True)

        if ax is None:
            _, ax = plt.subplots(figsize=(max(6, 0.5 * len(comp)), 4))

        labels = comp["lipid_id"] + " (tail " + comp["tail"].astype(str) + ")"
        old = comp["old_fraction"].to_numpy()
        new = 1.0 - old

        ax.bar(labels, old, label="old (pre-existing)", color="#777777")
        for pool in [p for p in _POOL_COLORS if p in set(comp["pool"])]:
            mask = (comp["pool"] == pool).to_numpy()
            ax.bar(labels[mask], new[mask], bottom=old[mask], label=f"new ({pool})", color=_POOL_COLORS[pool])

        ax.set_ylabel("fraction of pool")
        ax.set_title(f"Inferred old vs. newly-assembled fraction per tail ({sample_id})")
        ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.tick_params(axis="x", rotation=90)
        return ax


def plot_composition_by_pool(result: FitResult, sample_id: str | None = None, axes=None):
    """One subplot per pool, each showing that pool's own tails' old-vs-new stacked bars.

    A clearer "split" than :func:`plot_composition`'s single combined panel
    when a fit mixes ordinary tails with flavor-split ones -- see
    ``infer.FitResult.composition_table``'s ``pool`` column. Only pools
    actually present in ``result`` get a subplot (fixed order: ``f_old``,
    ``unsat:0``, ``unsat:1``, ``unsat:2``). Returns the array of Axes drawn
    on, one per present pool.
    """
    with plt.rc_context(_STYLE):
        comp = result.composition_table()
        sample_id = _resolve_sample_id(comp, sample_id)
        comp = comp[comp["sample_id"] == sample_id].reset_index(drop=True)

        pool_order = [p for p in _POOL_COLORS if p in set(comp["pool"])]
        if not pool_order:
            raise ValueError("composition_table() is empty -- nothing to plot")

        if axes is None:
            _, axes = plt.subplots(1, len(pool_order), figsize=(5 * len(pool_order), 4), squeeze=False)
            axes = axes[0]
        elif len(axes) != len(pool_order):
            raise ValueError(f"need {len(pool_order)} axes (one per pool present: {pool_order}), got {len(axes)}")

        for ax, pool in zip(axes, pool_order):
            sub = comp[comp["pool"] == pool]
            labels = sub["lipid_id"] + " (tail " + sub["tail"].astype(str) + ")"
            old = sub["old_fraction"].to_numpy()
            new = 1.0 - old

            ax.bar(labels, old, label="old (pre-existing)", color="#777777")
            ax.bar(labels, new, bottom=old, label="new", color=_POOL_COLORS[pool])

            ax.set_ylabel("fraction of pool")
            ax.set_title(_POOL_TITLES[pool])
            ax.legend(frameon=False)
            ax.tick_params(axis="x", rotation=90)

        return axes


def plot_residuals(result: FitResult, ax=None):
    """Residuals (sigma-scaled) across all observed mass channels -- should look unstructured."""
    with plt.rc_context(_STYLE):
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 3.5))
        n_obs = len(result.dataset.observations)
        ax.scatter(np.arange(min(n_obs, len(result.residuals))), result.residuals[:n_obs], s=10, alpha=0.6)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("observation index")
        ax.set_ylabel("(predicted - observed) / sigma")
        ax.set_title("Fit residuals")
        return ax
