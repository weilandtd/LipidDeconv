import numpy as np
import pytest
from scipy.stats import binom

from lipiddeconv.mid import conv_power, delta, pad
from lipiddeconv.model import acetyl_chain_mid, lipid_mid, tail_mid
from lipiddeconv.spec import LipidSpec

UNLABELED_ACOA = np.array([1.0, 0.0, 0.0])
LABELED_ACOA = np.array([0.0, 0.0, 1.0])


def pc_16_18() -> LipidSpec:
    return LipidSpec(name="PC(16:0/18:1)", tails=[16, 18], head_carbons=8, head_class="PC")


def test_unlabeled_everything_gives_point_mass_at_m0():
    spec = pc_16_18()
    head = delta(0, spec.head_carbons + 1)
    mid = lipid_mid(spec, UNLABELED_ACOA, head)
    assert len(mid) == spec.total_carbons + 1
    expected = delta(0, spec.total_carbons + 1)
    assert np.allclose(mid, expected)


def test_fully_labeled_tail_is_point_mass_at_mk():
    k = 16
    out = tail_mid(LABELED_ACOA, k)
    assert np.allclose(out, delta(k, k + 1))


def test_fully_labeled_lipid_is_point_mass_at_total_carbons():
    spec = pc_16_18()
    head = delta(spec.head_carbons, spec.head_carbons + 1)
    mid = lipid_mid(spec, LABELED_ACOA, head)
    assert np.allclose(mid, delta(spec.total_carbons, spec.total_carbons + 1))


def test_tail_matches_binomial():
    # a = [1-p, 0, p]: every acetyl unit is either fully unlabeled or fully
    # M+2, never M+1. n = k/2 units concatenate -> binomial on even masses,
    # exactly the special case the existing yeast-notebook fitter assumed.
    k = 16
    n = k // 2
    p = 0.3
    a = np.array([1 - p, 0.0, p])
    out = tail_mid(a, k)
    for i in range(0, k + 1, 2):
        assert np.isclose(out[i], binom.pmf(i // 2, n, p)), i
    for i in range(1, k + 1, 2):
        assert np.isclose(out[i], 0.0)


def test_f_old_one_gives_point_mass_regardless_of_a():
    k = 16
    a = np.array([0.5, 0.3, 0.2])
    out = tail_mid(a, k, f_old=1.0)
    assert np.allclose(out, delta(0, k + 1))


def test_f_old_zero_matches_default():
    k = 16
    a = np.array([0.5, 0.3, 0.2])
    explicit = tail_mid(a, k, f_old=0.0)
    default = tail_mid(a, k)
    assert np.allclose(explicit, default)


def test_f_old_mixture_is_weighted_average():
    k = 16
    a = np.array([0.5, 0.3, 0.2])
    f_old = 0.4
    out = tail_mid(a, k, f_old=f_old)
    expected = f_old * delta(0, k + 1) + (1 - f_old) * pad(acetyl_chain_mid(a, k), k + 1)
    assert np.allclose(out, expected)


def test_tail_mid_rejects_bad_f_old():
    with pytest.raises(ValueError):
        tail_mid(UNLABELED_ACOA, 16, f_old=1.5)


def test_lipid_mid_f_old_one_for_every_tail_leaves_only_head():
    # Every tail forced entirely old (unlabeled) regardless of `a` -- the
    # whole lipid's MID collapses to just the head's own distribution
    # (convolving with two point masses at M+0 is the identity).
    spec = pc_16_18()
    a = np.array([0.5, 0.3, 0.2])
    head = np.array([0.1, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0])
    mid = lipid_mid(spec, a, head, f_old=[1.0, 1.0])
    assert np.allclose(mid, pad(head, spec.total_carbons + 1))


def test_lipid_mid_length_matches_total_carbons():
    spec = LipidSpec(
        name="TG(48:0)", tails=[16, 16, 16], head_carbons=3, head_class="TG"
    )
    a = np.array([0.7, 0.1, 0.2])
    head = np.array([1.0, 0.0, 0.0, 0.0])
    mid = lipid_mid(spec, a, head)
    assert spec.total_carbons == 51
    assert len(mid) == spec.total_carbons + 1 == 52


def test_lipid_mid_no_tails_is_just_head():
    spec = LipidSpec(name="head_only", tails=[], head_carbons=5, head_class="X")
    head = np.array([0.2, 0.3, 0.1, 0.1, 0.1, 0.2])
    mid = lipid_mid(spec, UNLABELED_ACOA, head)
    assert np.allclose(mid, head)


def test_lipid_mid_sums_to_one():
    spec = pc_16_18()
    a = np.array([0.5, 0.3, 0.2])
    head = np.array([0.1, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0])
    mid = lipid_mid(spec, a, head, f_old=[0.3, 0.6])
    assert np.isclose(mid.sum(), 1.0)


def test_lipid_mid_rejects_bad_f_old():
    spec = pc_16_18()
    head = delta(0, spec.head_carbons + 1)
    with pytest.raises(ValueError):
        lipid_mid(spec, UNLABELED_ACOA, head, f_old=[1.5, 0.0])


def test_lipid_mid_rejects_wrong_number_of_f_old_entries():
    spec = pc_16_18()
    head = delta(0, spec.head_carbons + 1)
    with pytest.raises(ValueError):
        lipid_mid(spec, UNLABELED_ACOA, head, f_old=[0.0])


# --- Sphingoid-base backbone (serine condensation) -------------------------
#
# A sphingoid-base tail is made by a decarboxylative condensation of serine
# with a fatty acyl-CoA: all 3 carbons of serine (LipidSpec.backbone's
# value) are drawn intact from a separate, fitted serine pool -- not the
# acetyl-CoA pool, and not forced unlabeled. The rest of the tail is fit
# through the ordinary acetyl-CoA route: tail_length - n_serine carbons,
# generally odd (e.g. 18 - 3 = 15 for a d18:1 base) -- that oddness is
# exactly where the condensation's 1-carbon CO2 loss shows up, it isn't a
# separate parameter.


def sm_like_spec() -> LipidSpec:
    return LipidSpec(
        name="SM(d18:1/16:0)", tails=[18, 16], head_carbons=5, head_class="SM", backbone={0: 3}
    )


def test_acetyl_chain_mid_even_matches_conv_power():
    a = np.array([0.5, 0.3, 0.2])
    assert np.allclose(acetyl_chain_mid(a, 8), conv_power(a, 4))


def test_acetyl_chain_mid_odd_deterministic_case():
    # a = [0, 1, 0]: every 2-carbon unit always has exactly 1 of its 2
    # carbons labeled. 15 carbons = 7 whole units (always exactly 7 labels)
    # + 1 marginal carbon from an 8th, half-consumed unit (50/50) ->
    # P(M+7) = P(M+8) = 0.5, everything else 0.
    a = np.array([0.0, 1.0, 0.0])
    out = acetyl_chain_mid(a, 15)
    expected = np.zeros(16)
    expected[7] = 0.5
    expected[8] = 0.5
    assert np.allclose(out, expected)


def test_acetyl_chain_mid_odd_fully_labeled_is_point_mass():
    out = acetyl_chain_mid(LABELED_ACOA, 15)
    assert np.allclose(out, delta(15, 16))


def test_acetyl_chain_mid_rejects_negative():
    with pytest.raises(ValueError):
        acetyl_chain_mid(np.array([1.0, 0.0, 0.0]), -1)


def test_backbone_lipid_mid_length_and_sum():
    spec = sm_like_spec()
    a = np.array([0.5, 0.3, 0.2])
    n = spec.head_carbons + 1
    head = np.full(n, 1.0 / n)
    mid = lipid_mid(spec, a, head)
    assert len(mid) == spec.total_carbons + 1
    assert np.isclose(mid.sum(), 1.0)


def test_backbone_fully_labeled_acetyl_gives_point_mass():
    # Fully-labeled acetyl-CoA -> every acetyl-CoA-derived carbon is
    # labeled (both tails' acyl-derived portions); the serine pool defaults
    # to unlabeled when omitted, so the backbone tail's 3 serine carbons
    # stay unlabeled, as does the (unlabeled) head.
    spec = sm_like_spec()
    head = delta(0, spec.head_carbons + 1)
    mid = lipid_mid(spec, LABELED_ACOA, head)
    n_acetyl_derived = (18 - 3) + 16  # 31
    assert np.allclose(mid, delta(n_acetyl_derived, spec.total_carbons + 1))


def test_backbone_labeled_serine_pool_shifts_point_mass():
    # A fully-labeled serine pool contributes its 3 carbons on top of the
    # acetyl-CoA-derived ones -- this is the path that was previously
    # impossible to reach (the 3 carbons were hard-forced to M+0).
    spec = sm_like_spec()
    head = delta(0, spec.head_carbons + 1)
    serine = delta(3, 4)  # fully labeled 3-carbon serine pool
    mid = lipid_mid(spec, LABELED_ACOA, head, serine=serine)
    n_labeled = (18 - 3) + 16 + 3  # 34
    assert np.allclose(mid, delta(n_labeled, spec.total_carbons + 1))


def test_backbone_tail_differs_from_naive_full_length_treatment():
    # The bug this fixes: treating the whole 18-carbon backbone as an
    # ordinary tail (all 18 carbons acetyl-CoA-derived, via conv_power(a, 9))
    # gives a different, wrong MID than correctly accounting for the 3
    # serine-derived carbons.
    spec = sm_like_spec()
    naive_spec = LipidSpec(name=spec.name, tails=spec.tails, head_carbons=spec.head_carbons, head_class=spec.head_class)
    a = np.array([0.5, 0.0, 0.5])
    head = np.full(spec.head_carbons + 1, 1.0 / (spec.head_carbons + 1))  # same head_carbons either way

    correct = lipid_mid(spec, a, head)
    naive = lipid_mid(naive_spec, a, head)

    assert not np.allclose(correct, naive)


def test_backbone_lipid_mid_matches_jax_mirror():
    # The JAX objective (_jax_objective.py) reimplements this math
    # independently for autodiff -- this pins the two implementations
    # together for the backbone-tail path specifically, since it's the
    # newest and easiest to let drift.
    from lipiddeconv import _jax_objective

    spec = sm_like_spec()
    a = np.array([0.5, 0.1, 0.4])
    n = spec.head_carbons + 1
    head = np.linspace(0.3, 0.02, n)
    head = head / head.sum()

    serine = np.array([0.2, 0.3, 0.3, 0.2])
    f_old = [0.3, 0.6]
    numpy_mid = lipid_mid(spec, a, head, serine=serine, f_old=f_old)
    jax_mid = np.asarray(_jax_objective.lipid_mid(spec, a, head, serine=serine, f_old=f_old))
    assert np.allclose(numpy_mid, jax_mid)


# --- Glycerol backbone (glycerol-3-phosphate condensation) -----------------
#
# A glycerolipid's glycerol backbone is a distinct 3-carbon unit, esterified
# independently to each tail and to the head group -- unlike serine, it's
# not fused into either tail's own chain, so it's convolved in alongside
# `head` (via the `glycerol` argument) rather than appended onto a tail.
# It's still a per-sample shared pool though, just like the serine pool.


def pc_glycerol_spec() -> LipidSpec:
    return LipidSpec(
        name="PC(16:0/18:1)", tails=[16, 18], head_carbons=5, head_class="PC", glycerol_carbons=3
    )


def test_glycerol_lipid_mid_length_and_sum():
    spec = pc_glycerol_spec()
    a = np.array([0.5, 0.3, 0.2])
    n = spec.head_carbons + 1
    head = np.full(n, 1.0 / n)
    mid = lipid_mid(spec, a, head)
    assert len(mid) == spec.total_carbons + 1
    assert np.isclose(mid.sum(), 1.0)


def test_glycerol_pool_omitted_defaults_unlabeled():
    # Fully-labeled acetyl-CoA -> every acetyl-CoA-derived tail carbon is
    # labeled; the glycerol pool defaults to unlabeled when omitted, so its
    # 3 carbons stay unlabeled, as does the (unlabeled) head.
    spec = pc_glycerol_spec()
    head = delta(0, spec.head_carbons + 1)
    mid = lipid_mid(spec, LABELED_ACOA, head)
    n_acetyl_derived = 16 + 18  # 34
    assert np.allclose(mid, delta(n_acetyl_derived, spec.total_carbons + 1))


def test_glycerol_fully_labeled_pool_shifts_point_mass():
    # A fully-labeled glycerol pool contributes its 3 carbons on top of the
    # acetyl-CoA-derived ones -- this is the path that was previously
    # inexpressible at all (there was no `glycerol` argument, and glycerol's
    # carbons were inseparable from the head pool's own carbons).
    spec = pc_glycerol_spec()
    head = delta(0, spec.head_carbons + 1)
    glycerol = delta(3, 4)  # fully labeled 3-carbon glycerol pool
    mid = lipid_mid(spec, LABELED_ACOA, head, glycerol=glycerol)
    n_labeled = 16 + 18 + 3  # 37
    assert np.allclose(mid, delta(n_labeled, spec.total_carbons + 1))


def test_glycerol_zero_tails_still_convolves():
    # A head-group-only spec (no tails) with a glycerol backbone still needs
    # to convolve the glycerol piece in -- exercises the early-return branch.
    spec = LipidSpec(name="head_only", tails=[], head_carbons=2, head_class="X", glycerol_carbons=3)
    head = delta(0, spec.head_carbons + 1)
    glycerol = delta(3, 4)
    mid = lipid_mid(spec, UNLABELED_ACOA, head, glycerol=glycerol)
    assert np.allclose(mid, delta(3, spec.total_carbons + 1))


def test_glycerol_lipid_mid_matches_jax_mirror():
    # Pins the numpy/JAX implementations together for the glycerol-pool path
    # specifically, since it's the newest and easiest to let drift.
    from lipiddeconv import _jax_objective

    spec = pc_glycerol_spec()
    a = np.array([0.5, 0.1, 0.4])
    n = spec.head_carbons + 1
    head = np.linspace(0.3, 0.05, n)
    head = head / head.sum()

    glycerol = np.array([0.2, 0.3, 0.3, 0.2])
    f_old = [0.3, 0.6]
    numpy_mid = lipid_mid(spec, a, head, glycerol=glycerol, f_old=f_old)
    jax_mid = np.asarray(_jax_objective.lipid_mid(spec, a, head, glycerol=glycerol, f_old=f_old))
    assert np.allclose(numpy_mid, jax_mid)


# --- Desaturation flavors (unsat_weights) -----------------------------------
#
# A long-chain tail (k >= UNSAT_MIN_CARBONS) can have its f_old decided by a
# known, fixed superposition of 3 desaturation flavors instead of being its
# own free parameter: :0 and :1 each draw an old-fraction from the sample's
# shared (f_old_0, f_old_1) pool, :2 is fixed at UNSAT_FLAVOR2_F_OLD (always
# old). Because every flavor shares the same old/new pieces, this collapses
# exactly to one effective f_old per tail -- these tests pin that identity.


def pc_unsat_spec(weights=(0.3, 0.5, 0.2)) -> LipidSpec:
    return LipidSpec(
        name="PC(16:0/18:1)",
        tails=[16, 18],
        head_carbons=5,
        head_class="PC",
        glycerol_carbons=3,
        unsat_weights={1: weights},
    )


def test_unsat_effective_f_old_arithmetic():
    from lipiddeconv.model import unsat_effective_f_old
    from lipiddeconv.spec import UNSAT_FLAVOR2_F_OLD

    fo = unsat_effective_f_old((0.3, 0.5, 0.2), (0.1, 0.4))
    expected = 0.3 * 0.1 + 0.5 * 0.4 + 0.2 * UNSAT_FLAVOR2_F_OLD
    assert np.isclose(fo, expected)
    assert UNSAT_FLAVOR2_F_OLD == 1.0  # ":2" is always old -- pin the constant's value too


def test_unsat_all_flavor2_matches_fully_old_tail():
    # w2=1.0 (100% polyunsaturated) -- the flavor-split tail must predict
    # exactly the same MID as an ordinary tail forced fully old (f_old=1.0),
    # regardless of what (f_old_0, f_old_1) is supplied (their weight is 0).
    spec = pc_unsat_spec(weights=(0.0, 0.0, 1.0))
    a = np.array([0.5, 0.3, 0.2])
    head = np.full(6, 1.0 / 6)

    flavor_split = lipid_mid(spec, a, head, unsat_f_old=(0.9, 0.9), f_old=[0.7, 0.123])
    ordinary_spec = LipidSpec(name=spec.name, tails=spec.tails, head_carbons=spec.head_carbons, head_class=spec.head_class, glycerol_carbons=spec.glycerol_carbons)
    ordinary = lipid_mid(ordinary_spec, a, head, f_old=[0.7, 1.0])
    assert np.allclose(flavor_split, ordinary)


def test_unsat_pure_flavor0_matches_shared_pool_value():
    # w0=1.0 -- the flavor-split tail's effective f_old is exactly f_old_0.
    spec = pc_unsat_spec(weights=(1.0, 0.0, 0.0))
    a = np.array([0.5, 0.3, 0.2])
    head = np.full(6, 1.0 / 6)

    flavor_split = lipid_mid(spec, a, head, unsat_f_old=(0.37, 0.81), f_old=[0.7, 0.0])
    ordinary_spec = LipidSpec(name=spec.name, tails=spec.tails, head_carbons=spec.head_carbons, head_class=spec.head_class, glycerol_carbons=spec.glycerol_carbons)
    ordinary = lipid_mid(ordinary_spec, a, head, f_old=[0.7, 0.37])
    assert np.allclose(flavor_split, ordinary)


def test_unsat_mixed_weights_matches_closed_form():
    # A genuine 3-way mix must match calling the *unmodified* tail_mid with
    # the closed-form effective f_old directly -- the load-bearing identity
    # the whole design rests on (see the module docstring).
    from lipiddeconv.model import unsat_effective_f_old

    spec = pc_unsat_spec(weights=(0.3, 0.5, 0.2))
    a = np.array([0.5, 0.3, 0.2])
    head = np.full(6, 1.0 / 6)
    unsat_f_old = (0.1, 0.6)

    flavor_split = lipid_mid(spec, a, head, unsat_f_old=unsat_f_old, f_old=[0.7, -1.0])
    fo_eff = unsat_effective_f_old((0.3, 0.5, 0.2), unsat_f_old)
    tail0 = tail_mid(a, 16, f_old=0.7)
    tail1 = tail_mid(a, 18, f_old=fo_eff)
    from lipiddeconv.mid import convolve, normalize

    expected = normalize(convolve(tail0, tail1, pad(head, 6), pad(delta(0, 4), 4)))
    assert np.allclose(flavor_split, expected)


def test_unsat_f_old_omitted_defaults_fully_new():
    # Matches f_old's own default-to-0.0 convention: an omitted unsat_f_old
    # means (0.0, 0.0), so a tail entirely in flavor :0 or :1 defaults to
    # fully new (not old).
    spec = pc_unsat_spec(weights=(1.0, 0.0, 0.0))
    mid_omitted = lipid_mid(spec, LABELED_ACOA, delta(0, 6), f_old=[0.0, -1.0])
    mid_explicit_zero = lipid_mid(spec, LABELED_ACOA, delta(0, 6), unsat_f_old=(0.0, 0.0), f_old=[0.0, -1.0])
    assert np.allclose(mid_omitted, mid_explicit_zero)


def test_unsat_lipid_mid_matches_jax_mirror():
    from lipiddeconv import _jax_objective

    spec = pc_unsat_spec(weights=(0.3, 0.5, 0.2))
    a = np.array([0.5, 0.1, 0.4])
    head = np.linspace(0.3, 0.05, 6)
    head = head / head.sum()
    unsat_f_old = (0.2, 0.7)
    f_old = [0.4, -1.0]  # second entry ignored for the flavor-split tail

    numpy_mid = lipid_mid(spec, a, head, unsat_f_old=unsat_f_old, f_old=f_old)
    jax_mid = np.asarray(_jax_objective.lipid_mid(spec, a, head, unsat_f_old=unsat_f_old, f_old=f_old))
    assert np.allclose(numpy_mid, jax_mid)


def test_dominant_unsat_flavor():
    from lipiddeconv.model import dominant_unsat_flavor

    assert dominant_unsat_flavor((1.0, 0.0, 0.0)) == 0
    assert dominant_unsat_flavor((0.0, 1.0, 0.0)) == 1
    assert dominant_unsat_flavor((0.0, 0.0, 1.0)) == 2
    assert dominant_unsat_flavor((0.2, 0.5, 0.3)) == 1  # largest weight wins, not purely one-hot
