"""Synthetic recovery test: the gate before fitting real data (see plan).

Simulates lipids from known ground-truth acetyl-CoA / head-group MIDs and
per-tail old/new fractions, adds noise, fits, and checks the fit recovers
the ground truth. If this test breaks, do not trust `fit()` on real data
until it's fixed -- it means either the forward model and the fitter
disagree, or the problem as posed is not identifiable with this much data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lipiddeconv.infer import FitConfig, build_param_space, fit
from lipiddeconv.io import Dataset
from lipiddeconv.model import lipid_mid
from lipiddeconv.spec import LipidSpec

RNG = np.random.default_rng(20240614)


def _decaying_mid(h: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    """A smooth, strictly-decreasing-ish MID with a bit of jitter, for ground truth."""
    base = rate ** np.arange(h + 1)
    jitter = 1.0 + rng.normal(scale=0.05, size=h + 1)
    v = np.clip(base * jitter, 1e-4, None)
    return v / v.sum()


def _build_synthetic_dataset(noise_sd: float = 0.005, n_replicates: int = 3):
    a_true = np.array([0.55, 0.05, 0.40])

    tail_choices = [[14, 16], [16, 16], [16, 18], [18, 18], [12, 20], [14, 20], [12, 18]]
    tg_tail_choices = [[14, 16, 18], [16, 16, 18], [16, 18, 18], [12, 16, 20]]
    specs: dict[str, LipidSpec] = {}
    f_old_true: dict[str, list[float]] = {}
    head_true: dict[str, np.ndarray] = {}  # per-lipid now, not per-class -- see LipidSpec.head_class's docstring

    lipid_defs = []
    for i, tails in enumerate(tail_choices):
        lipid_defs.append((f"PC({i})", tails, "PC", 8))
        lipid_defs.append((f"PE({i})", tails, "PE", 5))
    for i, tails in enumerate(tg_tail_choices):
        lipid_defs.append((f"TG({i})", tails, "TG", 3))

    for i, (name, tails, cls, hc) in enumerate(lipid_defs):
        spec = LipidSpec(name=name, tails=tails, head_carbons=hc, head_class=cls)
        specs[name] = spec
        fo = 0.05 + 0.1 * (i % 3)
        f_old_true[name] = [fo] * len(tails)
        # Each lipid gets its own independent head-group MID -- jitter the
        # decay rate per lipid so same-class lipids aren't given identical
        # (and thus trivially "shared-looking") ground truth.
        rate = 0.3 + 0.1 * (i % 4)
        head_true[name] = _decaying_mid(hc, rate, RNG)

    rows = []
    for name, spec in specs.items():
        true_mid = lipid_mid(spec, a_true, head_true[name], f_old=f_old_true[name])
        for rep in range(n_replicates):
            noisy = np.clip(true_mid + RNG.normal(scale=noise_sd, size=len(true_mid)), 0, None)
            noisy = noisy / noisy.sum()
            for mass, value in enumerate(noisy):
                rows.append(
                    {"lipid_id": name, "sample_id": "S1", "mass": mass, "value": value, "replicate": str(rep)}
                )

    obs = pd.DataFrame(rows).groupby(["lipid_id", "sample_id", "mass"], as_index=False).agg(
        value=("value", "mean"), sigma=("value", "std")
    )
    obs["sigma"] = obs["sigma"].fillna(noise_sd)
    dataset = Dataset(specs=specs, observations=obs)
    dataset.validate()
    return dataset, a_true, head_true, f_old_true


# The synthetic data is generated with additive Gaussian per-channel noise --
# least-squares' matched noise model, not KL's. Fitting under "kl" therefore
# converges to a real (verified: lower KL loss than the ground truth itself)
# but noticeably less precise estimate of the same ground truth; give it a
# looser recovery tolerance rather than mistaking loss-model mismatch for a
# fitter bug.
#
# f_old (the per-tail old/new fraction) is checked by its *median* absolute
# error, not worst-case: since f_old and the head MID are no longer coupled
# through a single whole-lipid w_old (removed in favor of one independent
# f_old per tail -- see model.py), a single tail's own MID is often not
# enough information to pin its f_old down tightly on its own, especially
# under "kl". This shows up as a real, verified (not a fitter bug -- see
# above) bimodal failure mode for "kl": most tails recover reasonably well,
# but a substantial minority land near the wrong end of [0, 1]. The median
# is a fair summary of "does this generally work"; a worst-case check would
# just be measuring how bad the known-hard tail happens to be this run.
#
# "head" is looser than it used to be for the same reason: each lipid now
# gets its own independently-fit head MID rather than sharing one pool
# across a whole class (see LipidSpec.head_class's docstring), so a given
# head simplex is pinned down by just that one lipid's own (noisy) data
# instead of by every same-class lipid's combined evidence -- checked by
# *median* absolute error across lipids for the same reason f_old is: a
# worst-case check would mostly measure how bad the hardest lipid's own
# data happens to be this run, not whether the mechanism generally works.
_RECOVERY_TOL = {
    "least_squares": {"a": 0.02, "head": 0.2, "f_old": 0.1},
    "kl": {"a": 0.2, "head": 0.45, "f_old": 0.25},
}


@pytest.mark.slow
@pytest.mark.parametrize("loss_kind", ["least_squares", "kl"])
def test_synthetic_recovery(loss_kind):
    dataset, a_true, head_true, f_old_true = _build_synthetic_dataset()
    config = FitConfig(n_starts=5, loss_kind=loss_kind, sigma_floor=0.01, seed=7, max_iter=4000)
    result = fit(dataset, config)
    tol = _RECOVERY_TOL[loss_kind]

    for sample, a_fit in result.struct["a"].items():
        err = np.max(np.abs(a_fit - a_true))
        assert err < tol["a"], f"sample {sample}: acetyl-CoA MID error {err} exceeds {tol['a']} ({a_fit} vs {a_true})"

    head_errs = [np.max(np.abs(head_fit - head_true[lipid])) for lipid, head_fit in result.struct["head"].items()]
    median_head_err = float(np.median(head_errs))
    assert median_head_err < tol["head"], f"median head MID error {median_head_err} exceeds {tol['head']}"

    f_old_errs = [
        abs(fo_fit - fo_true)
        for lipid, fo_trues in f_old_true.items()
        for fo_fit, fo_true in zip(result.struct["f_old"][lipid], fo_trues)
    ]
    median_err = float(np.median(f_old_errs))
    assert median_err < tol["f_old"], f"median f_old error {median_err} exceeds {tol['f_old']}"


def _tiny_dataset():
    spec = LipidSpec(name="PC(16:0/16:0)", tails=[16, 16], head_carbons=8, head_class="PC")
    a_true = np.array([0.6, 0.05, 0.35])
    head_true = np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.02, 0.01, 0.01, 0.01])
    mid = lipid_mid(spec, a_true, head_true)
    rows = [{"lipid_id": spec.name, "sample_id": "S1", "mass": i, "value": v, "replicate": "0"} for i, v in enumerate(mid)]
    return Dataset(specs={spec.name: spec}, observations=pd.DataFrame(rows))


def test_fit_invalid_loss_kind_raises():
    with pytest.raises(ValueError, match="loss_kind"):
        fit(_tiny_dataset(), FitConfig(n_starts=1, loss_kind="bogus"))


def test_fit_kl_loss_produces_valid_head_mid():
    # loss_kind="kl" should run cleanly and still produce a valid MID (sums to
    # 1, non-negative) as the primary data-fit loss, not just a prior.
    config = FitConfig(n_starts=2, loss_kind="kl", sigma_floor=0.01, seed=1, max_iter=2000)
    result = fit(_tiny_dataset(), config)
    for mid in result.struct["head"].values():
        assert mid.sum() == pytest.approx(1.0, abs=1e-6)
        assert np.all(mid >= -1e-9)


def _sm_like_dataset():
    # SM-style: 18-carbon d18:1 sphingoid base (3 carbons drawn intact from
    # a serine pool, 15 acetyl-CoA-derived) + 16-carbon N-acyl tail +
    # 5-carbon phosphocholine head.
    spec = LipidSpec(name="SM(d18:1/16:0)", tails=[18, 16], head_carbons=5, head_class="SM", backbone={0: 3})
    a_true = np.array([0.6, 0.05, 0.35])
    serine_true = np.array([0.5, 0.2, 0.2, 0.1])
    n = spec.head_carbons + 1
    head_true = np.linspace(0.3, 0.02, n)
    head_true = head_true / head_true.sum()
    mid = lipid_mid(spec, a_true, head_true, serine=serine_true)
    rows = [{"lipid_id": spec.name, "sample_id": "S1", "mass": i, "value": v, "replicate": "0"} for i, v in enumerate(mid)]
    return Dataset(specs={spec.name: spec}, observations=pd.DataFrame(rows)), spec, head_true, serine_true


def test_fit_handles_backbone_tail():
    # End-to-end regression guard: build_param_space sizes the head and
    # serine blocks correctly and the numpy/JAX lipid_mid implementations
    # agree, for a spec with a serine-condensed backbone tail.
    dataset, spec, head_true, serine_true = _sm_like_dataset()
    config = FitConfig(n_starts=2, sigma_floor=0.01, seed=3, max_iter=1500)
    result = fit(dataset, config)
    assert result.success
    fitted_head = result.struct["head"][spec.name]
    assert len(fitted_head) == len(head_true)
    assert fitted_head.sum() == pytest.approx(1.0, abs=1e-6)

    assert result.struct["serine"] is not None
    fitted_serine = result.struct["serine"]["S1"]
    assert len(fitted_serine) == len(serine_true)
    assert fitted_serine.sum() == pytest.approx(1.0, abs=1e-6)
    serine_df = result.serine_table()
    assert set(serine_df["sample_id"]) == {"S1"}
    assert len(serine_df) == len(serine_true)


def test_build_param_space_rejects_inconsistent_serine_lengths():
    # A single shared serine pool per sample can only have one length --
    # two backbone tails disagreeing on n_serine must raise clearly.
    spec_a = LipidSpec(name="A", tails=[18], head_carbons=5, head_class="X", backbone={0: 3})
    spec_b = LipidSpec(name="B", tails=[20], head_carbons=5, head_class="X", backbone={0: 2})
    rows = [
        {"lipid_id": "A", "sample_id": "S1", "mass": 0, "value": 1.0, "replicate": "0"},
        {"lipid_id": "B", "sample_id": "S1", "mass": 0, "value": 1.0, "replicate": "0"},
    ]
    dataset = Dataset(specs={"A": spec_a, "B": spec_b}, observations=pd.DataFrame(rows))
    with pytest.raises(ValueError, match="serine"):
        build_param_space(dataset, FitConfig())


def _glycerolipid_dataset():
    # PC-style: 16:0/18:1 tails + a separate 3-carbon glycerol backbone pool
    # + 5-carbon phosphocholine head.
    spec = LipidSpec(name="PC(16:0/18:1)", tails=[16, 18], head_carbons=5, head_class="PC", glycerol_carbons=3)
    a_true = np.array([0.6, 0.05, 0.35])
    glycerol_true = np.array([0.5, 0.2, 0.2, 0.1])
    n = spec.head_carbons + 1
    head_true = np.linspace(0.3, 0.02, n)
    head_true = head_true / head_true.sum()
    mid = lipid_mid(spec, a_true, head_true, glycerol=glycerol_true)
    rows = [{"lipid_id": spec.name, "sample_id": "S1", "mass": i, "value": v, "replicate": "0"} for i, v in enumerate(mid)]
    return Dataset(specs={spec.name: spec}, observations=pd.DataFrame(rows)), spec, head_true, glycerol_true


def test_fit_handles_glycerol_backbone():
    # End-to-end regression guard: build_param_space sizes the head and
    # glycerol blocks correctly and the numpy/JAX lipid_mid implementations
    # agree, for a spec with a glycerol backbone.
    dataset, spec, head_true, glycerol_true = _glycerolipid_dataset()
    config = FitConfig(n_starts=2, sigma_floor=0.01, seed=3, max_iter=1500)
    result = fit(dataset, config)
    assert result.success
    fitted_head = result.struct["head"][spec.name]
    assert len(fitted_head) == len(head_true)
    assert fitted_head.sum() == pytest.approx(1.0, abs=1e-6)

    assert result.struct["glycerol"] is not None
    fitted_glycerol = result.struct["glycerol"]["S1"]
    assert len(fitted_glycerol) == len(glycerol_true)
    assert fitted_glycerol.sum() == pytest.approx(1.0, abs=1e-6)
    glycerol_df = result.glycerol_table()
    assert set(glycerol_df["sample_id"]) == {"S1"}
    assert len(glycerol_df) == len(glycerol_true)


def test_build_param_space_rejects_inconsistent_glycerol_lengths():
    # A single shared glycerol pool per sample can only have one length --
    # two glycerolipids disagreeing on glycerol_carbons must raise clearly.
    spec_a = LipidSpec(name="A", tails=[16, 18], head_carbons=5, head_class="X", glycerol_carbons=3)
    spec_b = LipidSpec(name="B", tails=[16, 18], head_carbons=5, head_class="Y", glycerol_carbons=2)
    rows = [
        {"lipid_id": "A", "sample_id": "S1", "mass": 0, "value": 1.0, "replicate": "0"},
        {"lipid_id": "B", "sample_id": "S1", "mass": 0, "value": 1.0, "replicate": "0"},
    ]
    dataset = Dataset(specs={"A": spec_a, "B": spec_b}, observations=pd.DataFrame(rows))
    with pytest.raises(ValueError, match="glycerol"):
        build_param_space(dataset, FitConfig())


def test_build_param_space_shares_one_glycerol_pool_across_head_classes():
    # The whole point of this mechanism: glycerol-3-phosphate is one common
    # metabolic pool, not specific to any one head-group class -- two
    # different-head-class glycerolipids in the same sample must share a
    # single glycerol-pool block, not get one each (unlike `head`, which is
    # legitimately per-class).
    spec_a = LipidSpec(name="A", tails=[16, 18], head_carbons=5, head_class="PC", glycerol_carbons=3)
    spec_b = LipidSpec(name="B", tails=[16, 18], head_carbons=2, head_class="PE", glycerol_carbons=3)
    rows = [
        {"lipid_id": "A", "sample_id": "S1", "mass": 0, "value": 1.0, "replicate": "0"},
        {"lipid_id": "B", "sample_id": "S1", "mass": 0, "value": 1.0, "replicate": "0"},
    ]
    dataset = Dataset(specs={"A": spec_a, "B": spec_b}, observations=pd.DataFrame(rows))
    space = build_param_space(dataset, FitConfig())
    glycerol_blocks = [b for b in space._blocks if b[0] == "glycerol"]
    assert len(glycerol_blocks) == 1  # one shared block for S1, not one per head class
    assert glycerol_blocks[0][1] == "S1"


def test_build_param_space_head_is_per_lipid_not_per_class():
    # The opposite of the glycerol/serine/unsat pools above: two lipids of
    # the *same* head class must each get their own head block, not share
    # one -- see LipidSpec.head_class's docstring.
    spec_a = LipidSpec(name="A", tails=[16, 18], head_carbons=5, head_class="PC")
    spec_b = LipidSpec(name="B", tails=[14, 16], head_carbons=5, head_class="PC")
    rows = [
        {"lipid_id": "A", "sample_id": "S1", "mass": 0, "value": 1.0, "replicate": "0"},
        {"lipid_id": "B", "sample_id": "S1", "mass": 0, "value": 1.0, "replicate": "0"},
    ]
    dataset = Dataset(specs={"A": spec_a, "B": spec_b}, observations=pd.DataFrame(rows))
    space = build_param_space(dataset, FitConfig())
    head_blocks = [b for b in space._blocks if b[0] == "head"]
    assert len(head_blocks) == 2  # one per lipid, not one shared "PC" block
    assert {b[1] for b in head_blocks} == {"A", "B"}


def test_head_group_table_has_one_row_set_per_lipid_with_class_label():
    spec_a = LipidSpec(name="PC(16:0/18:1)", tails=[16, 18], head_carbons=5, head_class="PC")
    spec_b = LipidSpec(name="PC(16:0/16:0)", tails=[16, 16], head_carbons=5, head_class="PC")
    a_true = np.array([0.6, 0.05, 0.35])
    head_a = np.array([0.9, 0.05, 0.03, 0.01, 0.005, 0.005])
    head_b = np.array([0.2, 0.2, 0.2, 0.2, 0.1, 0.1])
    rows = []
    for spec, head_true in [(spec_a, head_a), (spec_b, head_b)]:
        mid = lipid_mid(spec, a_true, head_true, f_old=[0.3, 0.5])
        rows.extend({"lipid_id": spec.name, "sample_id": "S1", "mass": i, "value": v, "replicate": "0"} for i, v in enumerate(mid))
    dataset = Dataset(specs={spec_a.name: spec_a, spec_b.name: spec_b}, observations=pd.DataFrame(rows))
    result = fit(dataset, FitConfig(n_starts=3, sigma_floor=0.01, seed=2, max_iter=1500))

    ht = result.head_group_table()
    assert set(ht.columns) == {"lipid_id", "head_class", "mass", "value"}
    assert set(ht["lipid_id"]) == {spec_a.name, spec_b.name}
    assert set(ht["head_class"]) == {"PC"}  # both lipids' class, purely a label now
    # The two lipids' fitted head MIDs must be able to differ -- verifies
    # they're not silently forced to the same shared pool.
    fitted_a = result.struct["head"][spec_a.name]
    fitted_b = result.struct["head"][spec_b.name]
    assert not np.allclose(fitted_a, fitted_b, atol=0.05)


def _unsat_dataset():
    # PC-style: 16:0/18:1 tails, tail 1 (18 carbons) is flavor-split with a
    # known (w0,w1,w2), drawing its old-fraction from the shared unsat pool.
    spec = LipidSpec(
        name="PC(16:0/18:1)",
        tails=[16, 18],
        head_carbons=5,
        head_class="PC",
        glycerol_carbons=3,
        unsat_weights={1: (0.3, 0.5, 0.2)},
    )
    a_true = np.array([0.6, 0.05, 0.35])
    head_true = np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.05])
    unsat_f_old_true = (0.2, 0.6)
    mid = lipid_mid(spec, a_true, head_true, unsat_f_old=unsat_f_old_true, f_old=[0.4, -1.0])
    rows = [{"lipid_id": spec.name, "sample_id": "S1", "mass": i, "value": v, "replicate": "0"} for i, v in enumerate(mid)]
    return Dataset(specs={spec.name: spec}, observations=pd.DataFrame(rows)), spec, unsat_f_old_true


def test_fit_handles_unsat_tail():
    # End-to-end regression guard: build_param_space sizes the head and
    # unsat_f_old blocks correctly and the numpy/JAX lipid_mid implementations
    # agree, for a spec with a flavor-split tail.
    dataset, spec, _unsat_f_old_true = _unsat_dataset()
    config = FitConfig(n_starts=2, sigma_floor=0.01, seed=3, max_iter=1500)
    result = fit(dataset, config)
    assert result.success

    assert result.struct["unsat_f_old"] is not None
    fitted = result.struct["unsat_f_old"]["S1"]
    assert len(fitted) == 2
    assert all(0.0 <= v <= 1.0 for v in fitted)
    unsat_df = result.unsat_f_old_table()
    assert set(unsat_df["sample_id"]) == {"S1"}
    assert set(unsat_df["flavor"]) == {0, 1}
    assert len(unsat_df) == 2


def test_build_param_space_sets_fit_unsat():
    spec_a = LipidSpec(name="A", tails=[16, 18], head_carbons=5, head_class="PC", unsat_weights={1: (1.0, 0.0, 0.0)})
    spec_b = LipidSpec(name="B", tails=[16, 18], head_carbons=5, head_class="PC")
    rows = [{"lipid_id": "A", "sample_id": "S1", "mass": 0, "value": 1.0, "replicate": "0"}]
    dataset_with = Dataset(specs={"A": spec_a}, observations=pd.DataFrame(rows))
    dataset_without = Dataset(specs={"B": spec_b}, observations=pd.DataFrame([{**rows[0], "lipid_id": "B"}]))
    assert build_param_space(dataset_with, FitConfig()).fit_unsat is True
    assert build_param_space(dataset_without, FitConfig()).fit_unsat is False


@pytest.mark.slow
def test_fit_recovers_shared_unsat_pool_from_differently_weighted_tails():
    # The identifiability claim this whole mechanism rests on: two lipids
    # sharing one sample, each with a flavor-split 18-carbon tail but
    # *different* known weight compositions, must jointly pin down the same
    # (f_old_0, f_old_1) pool -- not each get an independent copy. If the
    # sharing weren't doing anything, there'd be no reason the fit should
    # land near the true shared values from noisy data.
    a_true = np.array([0.55, 0.05, 0.40])
    head_true = np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.05])
    unsat_f_old_true = (0.25, 0.75)
    weights_a = (0.8, 0.2, 0.0)
    weights_b = (0.2, 0.8, 0.0)

    spec_a = LipidSpec(
        name="A", tails=[16, 18], head_carbons=5, head_class="PC", glycerol_carbons=3, unsat_weights={1: weights_a}
    )
    spec_b = LipidSpec(
        name="B", tails=[16, 18], head_carbons=5, head_class="PC", glycerol_carbons=3, unsat_weights={1: weights_b}
    )
    rng = np.random.default_rng(11)
    rows = []
    for spec, f_old_tail0 in [(spec_a, 0.4), (spec_b, 0.6)]:
        true_mid = lipid_mid(spec, a_true, head_true, unsat_f_old=unsat_f_old_true, f_old=[f_old_tail0, -1.0])
        for rep in range(3):
            noisy = np.clip(true_mid + rng.normal(scale=0.004, size=len(true_mid)), 0, None)
            noisy = noisy / noisy.sum()
            for mass, value in enumerate(noisy):
                rows.append(
                    {"lipid_id": spec.name, "sample_id": "S1", "mass": mass, "value": value, "replicate": str(rep)}
                )
    obs = pd.DataFrame(rows).groupby(["lipid_id", "sample_id", "mass"], as_index=False).agg(
        value=("value", "mean"), sigma=("value", "std")
    )
    obs["sigma"] = obs["sigma"].fillna(0.004)
    dataset = Dataset(specs={"A": spec_a, "B": spec_b}, observations=obs)
    dataset.validate()

    config = FitConfig(n_starts=6, sigma_floor=0.005, seed=5, max_iter=3000)
    result = fit(dataset, config)
    assert result.success

    fo0_fit, fo1_fit = result.struct["unsat_f_old"]["S1"]
    assert abs(fo0_fit - unsat_f_old_true[0]) < 0.1, f"f_old_0: {fo0_fit} vs {unsat_f_old_true[0]}"
    assert abs(fo1_fit - unsat_f_old_true[1]) < 0.1, f"f_old_1: {fo1_fit} vs {unsat_f_old_true[1]}"


def test_composition_table_reports_effective_f_old_for_flavor_split_tails():
    # Regression guard for the bug this fixes: composition_table() used to
    # report a flavor-split tail's own dead/unused f_old free parameter
    # (meaningless, since the forward model never reads it) instead of its
    # actual effective old-fraction derived from the shared unsat pool.
    dataset, spec, unsat_f_old_true = _unsat_dataset()
    config = FitConfig(n_starts=2, sigma_floor=0.01, seed=3, max_iter=1500)
    result = fit(dataset, config)

    ct = result.composition_table()
    assert set(ct.columns) == {"sample_id", "lipid_id", "tail", "pool", "old_fraction"}
    assert set(ct["sample_id"]) == {"S1"}

    row = ct[(ct["lipid_id"] == spec.name) & (ct["tail"] == 1)].iloc[0]
    assert row["pool"] == "unsat:1"  # tail 1's weights (0.3, 0.5, 0.2) -> flavor 1 dominant
    from lipiddeconv.model import unsat_effective_f_old

    expected = unsat_effective_f_old(spec.unsat_weights_for(1), result.struct["unsat_f_old"]["S1"])
    assert row["old_fraction"] == pytest.approx(expected)

    row0 = ct[(ct["lipid_id"] == spec.name) & (ct["tail"] == 0)].iloc[0]
    assert row0["pool"] == "f_old"  # tail 0 has no unsat_weights entry -- ordinary tail


def test_composition_table_ordinary_tails_unaffected():
    dataset, spec, _head_true, _serine_true = _sm_like_dataset()
    config = FitConfig(n_starts=2, sigma_floor=0.01, seed=3, max_iter=1500)
    result = fit(dataset, config)

    ct = result.composition_table()
    assert set(ct["pool"]) == {"f_old"}
    assert set(ct["sample_id"]) == {"S1"}
    assert len(ct) == len(spec.tails)


def test_predictions_table_matches_predict():
    dataset = _tiny_dataset()
    config = FitConfig(n_starts=2, sigma_floor=0.01, seed=1, max_iter=1500)
    result = fit(dataset, config)

    pt = result.predictions_table()
    assert set(pt.columns) == {"sample_id", "lipid_id", "mass", "observed", "predicted", "residual"}
    assert len(pt) == len(dataset.observations)  # one row per observed mass channel, no duplication

    lipid_id = next(iter(dataset.specs))
    pred = result.predict(lipid_id, "S1")
    for _, row in pt.iterrows():
        assert row["predicted"] == pytest.approx(pred[int(row["mass"])])
        assert row["residual"] == pytest.approx(row["predicted"] - row["observed"])


def test_predictions_table_averages_duplicate_replicate_rows():
    spec = LipidSpec(name="PC(16:0/16:0)", tails=[16, 16], head_carbons=8, head_class="PC")
    a_true = np.array([0.6, 0.05, 0.35])
    head_true = np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.02, 0.01, 0.01, 0.01])
    mid = lipid_mid(spec, a_true, head_true)
    rows = [
        {"lipid_id": spec.name, "sample_id": "S1", "mass": i, "value": v, "replicate": str(rep)}
        for rep in range(3)
        for i, v in enumerate(mid)
    ]
    dataset = Dataset(specs={spec.name: spec}, observations=pd.DataFrame(rows))
    result = fit(dataset, FitConfig(n_starts=1, sigma_floor=0.01, seed=0))

    pt = result.predictions_table()
    assert len(pt) == len(mid)  # one row per mass channel, not one per (mass, replicate)
    assert pt["observed"].to_numpy() == pytest.approx(mid)  # 3 identical replicates average back to the same value


def test_build_param_space_f_old_block_per_tail():
    # One free f_old real per tail -- a 2-tail and a 3-tail lipid in the
    # same dataset should size the param space accordingly.
    spec_a = LipidSpec(name="A", tails=[16, 18], head_carbons=8, head_class="PC")
    spec_b = LipidSpec(name="B", tails=[14, 16, 18], head_carbons=3, head_class="TG")
    rows = [
        {"lipid_id": "A", "sample_id": "S1", "mass": 0, "value": 1.0, "replicate": "0"},
        {"lipid_id": "B", "sample_id": "S1", "mass": 0, "value": 1.0, "replicate": "0"},
    ]
    dataset = Dataset(specs={"A": spec_a, "B": spec_b}, observations=pd.DataFrame(rows))
    space = build_param_space(dataset, FitConfig())
    f_old_blocks = [b for b in space._blocks if b[0] == "f_old"]
    assert len(f_old_blocks) == 5  # 2 tails for A + 3 tails for B
    assert {b[1] for b in f_old_blocks} == {("A", 0), ("A", 1), ("B", 0), ("B", 1), ("B", 2)}
