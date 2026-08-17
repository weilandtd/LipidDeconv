import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from lipiddeconv.infer import FitConfig, fit
from lipiddeconv.io import Dataset
from lipiddeconv.model import lipid_mid
from lipiddeconv.plot import plot_fit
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
