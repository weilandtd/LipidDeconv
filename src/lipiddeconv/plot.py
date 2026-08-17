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


def plot_head_groups(result: FitResult, ax=None):
    """Bar plot of the inferred head-group MID per head-group class."""
    with plt.rc_context(_STYLE):
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 3.5))
        df = result.head_group_table()
        sns.barplot(data=df, x="mass", y="value", hue="head_class", ax=ax)
        ax.set_xlabel("M+n")
        ax.set_ylabel("mole fraction")
        ax.set_title("Inferred head-group labeling")
        return ax


def plot_composition(result: FitResult, ax=None):
    """Stacked bar of each (lipid, tail)'s old (pre-existing) vs. newly-assembled fraction."""
    with plt.rc_context(_STYLE):
        comp = result.composition_table()
        if ax is None:
            _, ax = plt.subplots(figsize=(max(6, 0.5 * len(comp)), 4))

        labels = comp["lipid_id"] + " (tail " + comp["tail"].astype(str) + ")"
        old = comp["old_fraction"].to_numpy()
        new = 1.0 - old

        ax.bar(labels, old, label="old (pre-existing)", color="#777777")
        ax.bar(labels, new, bottom=old, label="new (from acetyl-CoA)", color="#4C72B0")

        ax.set_ylabel("fraction of pool")
        ax.set_title("Inferred old vs. newly-assembled fraction per tail")
        ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.tick_params(axis="x", rotation=90)
        return ax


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
