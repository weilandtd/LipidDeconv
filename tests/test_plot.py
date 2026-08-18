import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from lipiddeconv.infer import FitConfig, fit
from lipiddeconv.io import Dataset
from lipiddeconv.model import lipid_mid
from lipiddeconv.plot import (
    plot_composition,
    plot_composition_by_pool,
    plot_fit,
    plot_glycerol,
    plot_head_groups,
    plot_serine,
    plot_unsat_pool,
)
from lipiddeconv.spec import LipidSpec


def _bar_containers(ax):
    from matplotlib.container import BarContainer

    return [c for c in ax.containers if isinstance(c, BarContainer)]


def _replicated_dataset(n_replicates: int = 3):
    # Regression setup for the bug this test guards: dataset.observations
    # keeps one row per replicate (not pre-averaged), sharing one
    # (lipid_id, sample_id) -- exactly what load_wide_isotopologue /
    # load_long_format produce.
    spec = LipidSpec(name="PC(16:0/16:0)", tails=[16, 16], head_carbons=8, head_class="PC")
    a_true = np.array([0.6, 0.05, 0.35])
    head_true = np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.02, 0.01, 0.01, 0.01])
    mid = lipid_mid(spec, a_true, head_true)
    rows = [
        {"lipid_id": spec.name, "sample_id": "S1", "mass": i, "value": v, "replicate": str(rep)}
        for rep in range(n_replicates)
        for i, v in enumerate(mid)
    ]
    return Dataset(specs={spec.name: spec}, observations=pd.DataFrame(rows))


def test_plot_fit_observed_bars_sum_to_one_with_replicated_rows():
    # The bug this guards: plotting raw per-replicate rows directly (instead
    # of averaging first) draws every replicate's own full mass range at the
    # same M+n bar positions -- each replicate individually sums to 1, so
    # the raw selection sums to n_replicates, not 1.
    dataset = _replicated_dataset(n_replicates=3)
    result = fit(dataset, FitConfig(n_starts=1, sigma_floor=0.01, seed=0))
    ax = plot_fit(result, "PC(16:0/16:0)", "S1")
    observed, predicted = _bar_containers(ax)
    observed_heights = np.array([p.get_height() for p in observed])
    predicted_heights = np.array([p.get_height() for p in predicted])
    assert observed_heights.sum() == pytest.approx(1.0, abs=1e-9)
    assert predicted_heights.sum() == pytest.approx(1.0, abs=1e-9)


def test_plot_fit_includes_m0_channel():
    dataset = _replicated_dataset(n_replicates=3)
    result = fit(dataset, FitConfig(n_starts=1, sigma_floor=0.01, seed=0))
    ax = plot_fit(result, "PC(16:0/16:0)", "S1")
    observed, _ = _bar_containers(ax)
    masses = [round(p.get_x() + p.get_width() / 2) for p in observed]
    assert min(masses) == 0


def test_plot_fit_single_row_per_mass_unaffected():
    # No duplicated mass rows (already-aggregated data) -- must not be
    # altered by the replicate-averaging path.
    spec = LipidSpec(name="PC(16:0/16:0)", tails=[16, 16], head_carbons=8, head_class="PC")
    a_true = np.array([0.6, 0.05, 0.35])
    head_true = np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.02, 0.01, 0.01, 0.01])
    mid = lipid_mid(spec, a_true, head_true)
    rows = [{"lipid_id": spec.name, "sample_id": "S1", "mass": i, "value": v} for i, v in enumerate(mid)]
    dataset = Dataset(specs={spec.name: spec}, observations=pd.DataFrame(rows))
    result = fit(dataset, FitConfig(n_starts=1, sigma_floor=0.01, seed=0))
    ax = plot_fit(result, "PC(16:0/16:0)", "S1")
    observed, _ = _bar_containers(ax)
    observed_heights = np.array([p.get_height() for p in observed])
    assert np.allclose(observed_heights, mid)


def _flavor_split_dataset():
    # One ordinary short tail (14C) + one flavor-split long tail (18C, pure
    # ":1" flavor) on the same lipid -- exercises plot_composition's mixed
    # "f_old" + "unsat:N" pool coloring in a single result.
    spec = LipidSpec(
        name="PC(14:0/18:1)",
        tails=[14, 18],
        head_carbons=5,
        head_class="PC",
        glycerol_carbons=3,
        unsat_weights={1: (0.0, 1.0, 0.0)},
    )
    a_true = np.array([0.6, 0.05, 0.35])
    head_true = np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.05])
    mid = lipid_mid(spec, a_true, head_true, unsat_f_old=(0.3, 0.6), f_old=[0.4, -1.0])
    rows = [{"lipid_id": spec.name, "sample_id": "S1", "mass": i, "value": v, "replicate": "0"} for i, v in enumerate(mid)]
    return Dataset(specs={spec.name: spec}, observations=pd.DataFrame(rows))


def test_plot_composition_colors_flavor_split_tail_by_pool():
    dataset = _flavor_split_dataset()
    result = fit(dataset, FitConfig(n_starts=2, sigma_floor=0.01, seed=1, max_iter=1500))
    ax = plot_composition(result)
    legend_labels = {t.get_text() for t in ax.get_legend().get_texts()}
    assert "new (f_old)" in legend_labels
    assert "new (unsat:1)" in legend_labels


def test_plot_composition_requires_sample_id_for_multi_sample_result():
    spec = LipidSpec(name="PC(16:0/16:0)", tails=[16, 16], head_carbons=8, head_class="PC")
    a_true = np.array([0.6, 0.05, 0.35])
    head_true = np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.02, 0.01, 0.01, 0.01])
    mid = lipid_mid(spec, a_true, head_true)
    rows = [
        {"lipid_id": spec.name, "sample_id": sid, "mass": i, "value": v}
        for sid in ("S1", "S2")
        for i, v in enumerate(mid)
    ]
    dataset = Dataset(specs={spec.name: spec}, observations=pd.DataFrame(rows))
    result = fit(dataset, FitConfig(n_starts=1, sigma_floor=0.01, seed=0))

    with pytest.raises(ValueError, match="S1.*S2|S2.*S1"):
        plot_composition(result)
    ax = plot_composition(result, sample_id="S1")  # explicit sample_id works
    assert "S1" in ax.get_title()


def test_plot_composition_by_pool_one_axes_per_present_pool():
    dataset = _flavor_split_dataset()
    result = fit(dataset, FitConfig(n_starts=2, sigma_floor=0.01, seed=1, max_iter=1500))
    axes = plot_composition_by_pool(result)
    assert len(axes) == 2  # only "f_old" and "unsat:1" are present, not unsat:0/unsat:2
    titles = [ax.get_title() for ax in axes]
    assert any("Ordinary" in t for t in titles)
    assert any("Monounsaturated" in t for t in titles)


def _two_class_dataset():
    # Two PC lipids (same class, different true head MIDs) + one PE lipid --
    # exercises plot_head_groups' facet-by-class / group-by-lipid behavior.
    spec_pc1 = LipidSpec(name="PC(16:0/18:1)", tails=[16, 18], head_carbons=5, head_class="PC")
    spec_pc2 = LipidSpec(name="PC(16:0/16:0)", tails=[16, 16], head_carbons=5, head_class="PC")
    spec_pe = LipidSpec(name="PE(16:0/18:1)", tails=[16, 18], head_carbons=2, head_class="PE")
    a_true = np.array([0.6, 0.05, 0.35])
    heads = {
        spec_pc1.name: np.array([0.9, 0.05, 0.03, 0.01, 0.005, 0.005]),
        spec_pc2.name: np.array([0.2, 0.2, 0.2, 0.2, 0.1, 0.1]),
        spec_pe.name: np.array([0.5, 0.3, 0.2]),
    }
    rows = []
    for spec in (spec_pc1, spec_pc2, spec_pe):
        mid = lipid_mid(spec, a_true, heads[spec.name], f_old=[0.3, 0.5])
        rows.extend({"lipid_id": spec.name, "sample_id": "S1", "mass": i, "value": v, "replicate": "0"} for i, v in enumerate(mid))
    specs = {s.name: s for s in (spec_pc1, spec_pc2, spec_pe)}
    return Dataset(specs=specs, observations=pd.DataFrame(rows))


def test_plot_head_groups_facets_by_class_groups_by_lipid():
    dataset = _two_class_dataset()
    result = fit(dataset, FitConfig(n_starts=2, sigma_floor=0.01, seed=1, max_iter=1500))
    axes = plot_head_groups(result)
    assert len(axes) == 2  # one subplot per class present: PC, PE
    titles = {ax.get_title() for ax in axes}
    assert titles == {"PC", "PE"}

    pc_ax = next(ax for ax in axes if ax.get_title() == "PC")
    legend_labels = {t.get_text() for t in pc_ax.get_legend().get_texts()}
    assert legend_labels == {"PC(16:0/18:1)", "PC(16:0/16:0)"}  # grouped by lipid within the class panel


def test_plot_head_groups_wraps_after_three_columns():
    # 4 head classes -- should wrap onto a second row of 3 columns (3 + 1),
    # not lay all 4 out in a single row.
    a_true = np.array([0.6, 0.05, 0.35])
    class_specs = [
        LipidSpec(name="PC(16:0/18:1)", tails=[16, 18], head_carbons=5, head_class="PC"),
        LipidSpec(name="PE(16:0/18:1)", tails=[16, 18], head_carbons=2, head_class="PE"),
        LipidSpec(name="PI(16:0/18:1)", tails=[16, 18], head_carbons=6, head_class="PI"),
        LipidSpec(name="PG(16:0/18:1)", tails=[16, 18], head_carbons=3, head_class="PG"),
    ]
    rows = []
    for spec in class_specs:
        head = np.full(spec.head_carbons + 1, 1.0 / (spec.head_carbons + 1))
        mid = lipid_mid(spec, a_true, head, f_old=[0.3, 0.5])
        rows.extend({"lipid_id": spec.name, "sample_id": "S1", "mass": i, "value": v, "replicate": "0"} for i, v in enumerate(mid))
    specs = {s.name: s for s in class_specs}
    dataset = Dataset(specs=specs, observations=pd.DataFrame(rows))
    result = fit(dataset, FitConfig(n_starts=2, sigma_floor=0.01, seed=1, max_iter=1500))

    axes = plot_head_groups(result)
    assert len(axes) == 4  # one Axes per class, still -- extra grid cells are hidden, not returned
    fig = axes[0].get_figure()
    all_axes = fig.get_axes()
    assert len(all_axes) == 6  # 2 rows x 3 cols grid
    shown = [ax for ax in all_axes if ax.get_visible() and ax in list(axes)]
    hidden = [ax for ax in all_axes if ax not in list(axes)]
    assert len(shown) == 4
    assert len(hidden) == 2
    assert all(not ax.axison for ax in hidden)


def test_plot_head_groups_skips_zero_head_carbon_lipids():
    # TG has no head-group carbons at all (nothing beyond the glycerol
    # backbone) -- its "head MID" is a trivial point mass at M+0, and
    # should be skipped entirely rather than given its own (useless) panel.
    a_true = np.array([0.6, 0.05, 0.35])
    spec_pc = LipidSpec(name="PC(16:0/18:1)", tails=[16, 18], head_carbons=5, head_class="PC")
    spec_tg = LipidSpec(name="TG(16:0/18:1/16:0)", tails=[16, 18, 16], head_carbons=0, head_class="TG")
    rows = []
    for spec, head in [
        (spec_pc, np.array([0.9, 0.05, 0.03, 0.01, 0.005, 0.005])),
        (spec_tg, np.array([1.0])),
    ]:
        mid = lipid_mid(spec, a_true, head, f_old=[0.3] * len(spec.tails))
        rows.extend({"lipid_id": spec.name, "sample_id": "S1", "mass": i, "value": v, "replicate": "0"} for i, v in enumerate(mid))
    specs = {spec_pc.name: spec_pc, spec_tg.name: spec_tg}
    dataset = Dataset(specs=specs, observations=pd.DataFrame(rows))
    result = fit(dataset, FitConfig(n_starts=2, sigma_floor=0.01, seed=1, max_iter=1500))

    axes = plot_head_groups(result)
    assert len(axes) == 1
    assert axes[0].get_title() == "PC"


def test_plot_head_groups_raises_when_every_lipid_has_zero_head_carbons():
    spec_tg = LipidSpec(name="TG(16:0/18:1/16:0)", tails=[16, 18, 16], head_carbons=0, head_class="TG")
    mid = lipid_mid(spec_tg, np.array([0.6, 0.05, 0.35]), np.array([1.0]), f_old=[0.3, 0.3, 0.3])
    rows = [{"lipid_id": spec_tg.name, "sample_id": "S1", "mass": i, "value": v, "replicate": "0"} for i, v in enumerate(mid)]
    dataset = Dataset(specs={spec_tg.name: spec_tg}, observations=pd.DataFrame(rows))
    result = fit(dataset, FitConfig(n_starts=2, sigma_floor=0.01, seed=1, max_iter=1500))

    with pytest.raises(ValueError, match="head_carbons"):
        plot_head_groups(result)


def _sm_like_plot_dataset():
    spec = LipidSpec(name="SM(d18:1/16:0)", tails=[18, 16], head_carbons=5, head_class="SM", backbone={0: 3})
    a_true = np.array([0.6, 0.05, 0.35])
    serine_true = np.array([0.5, 0.2, 0.2, 0.1])
    head_true = np.array([0.3, 0.2, 0.2, 0.1, 0.1, 0.1])
    mid = lipid_mid(spec, a_true, head_true, serine=serine_true)
    rows = [{"lipid_id": spec.name, "sample_id": "S1", "mass": i, "value": v, "replicate": "0"} for i, v in enumerate(mid)]
    return Dataset(specs={spec.name: spec}, observations=pd.DataFrame(rows))


def test_plot_serine_draws_one_bar_group_per_sample():
    dataset = _sm_like_plot_dataset()
    result = fit(dataset, FitConfig(n_starts=2, sigma_floor=0.01, seed=1, max_iter=1500))
    ax = plot_serine(result)
    legend_labels = {t.get_text() for t in ax.get_legend().get_texts()}
    assert legend_labels == {"S1"}
    assert ax.get_title() == "Inferred serine-pool labeling"


def test_plot_serine_raises_without_backbone_tails():
    dataset = _replicated_dataset()
    result = fit(dataset, FitConfig(n_starts=1, sigma_floor=0.01, seed=0))
    with pytest.raises(ValueError, match="backbone"):
        plot_serine(result)


def test_plot_glycerol_draws_one_bar_group_per_sample():
    dataset = _flavor_split_dataset()
    result = fit(dataset, FitConfig(n_starts=2, sigma_floor=0.01, seed=1, max_iter=1500))
    ax = plot_glycerol(result)
    legend_labels = {t.get_text() for t in ax.get_legend().get_texts()}
    assert legend_labels == {"S1"}
    assert ax.get_title() == "Inferred glycerol-pool labeling"


def test_plot_glycerol_raises_without_glycerolipids():
    dataset = _sm_like_plot_dataset()
    result = fit(dataset, FitConfig(n_starts=2, sigma_floor=0.01, seed=1, max_iter=1500))
    with pytest.raises(ValueError, match="glycerol"):
        plot_glycerol(result)


def test_plot_unsat_pool_draws_flavor_0_and_1_only():
    dataset = _flavor_split_dataset()
    result = fit(dataset, FitConfig(n_starts=2, sigma_floor=0.01, seed=1, max_iter=1500))
    ax = plot_unsat_pool(result)
    xtick_labels = {t.get_text() for t in ax.get_xticklabels()}
    assert xtick_labels == {":0 (saturated)", ":1 (monounsaturated)"}
    assert ax.get_title() == "Inferred desaturation-flavor pool"


def test_plot_unsat_pool_raises_without_flavor_split_tails():
    dataset = _replicated_dataset()
    result = fit(dataset, FitConfig(n_starts=1, sigma_floor=0.01, seed=0))
    with pytest.raises(ValueError, match="unsat_weights"):
        plot_unsat_pool(result)
