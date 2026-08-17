import numpy as np
import pytest

from lipiddeconv.mid import convolve, conv_power, delta, normalize, pad, single_carbon_marginal


def test_delta_is_point_mass():
    d = delta(0, 5)
    assert d.tolist() == [1, 0, 0, 0, 0]
    d3 = delta(3, 5)
    assert d3.tolist() == [0, 0, 0, 1, 0]


def test_delta_out_of_range_raises():
    with pytest.raises(ValueError):
        delta(5, 5)


def test_convolve_with_delta_is_identity():
    v = np.array([0.7, 0.2, 0.1])
    out = convolve(delta(0, 1), v)
    assert np.allclose(out, v)


def test_convolve_sums_to_product_of_sums():
    a = np.array([0.5, 0.3, 0.2])
    b = np.array([0.9, 0.1])
    out = convolve(a, b)
    assert np.isclose(out.sum(), a.sum() * b.sum())
    assert len(out) == len(a) + len(b) - 1


def test_convolve_multiple_args_matches_pairwise():
    a = np.array([0.6, 0.4])
    b = np.array([0.5, 0.5])
    c = np.array([0.9, 0.1])
    multi = convolve(a, b, c)
    pairwise = np.convolve(np.convolve(a, b), c)
    assert np.allclose(multi, pairwise)


def test_conv_power_zero_is_delta():
    v = np.array([0.5, 0.3, 0.2])
    out = conv_power(v, 0)
    assert out.tolist() == [1.0]


def test_conv_power_one_is_identity():
    v = np.array([0.5, 0.3, 0.2])
    out = conv_power(v, 1)
    assert np.allclose(out, v)


def test_conv_power_matches_repeated_convolve():
    v = np.array([0.5, 0.0, 0.5])
    out = conv_power(v, 4)
    expected = convolve(v, v, v, v)
    assert np.allclose(out, expected)


def test_conv_power_fully_labeled_shifts_to_max_mass():
    # Fully labeled 2-carbon unit -> n-fold chain is a point mass at M+2n.
    v = np.array([0.0, 0.0, 1.0])
    out = conv_power(v, 5)
    expected = delta(10, 11)
    assert np.allclose(out, expected)


def test_normalize_rescales_and_clips_noise():
    v = np.array([0.5, 0.5001, -1e-10])
    out = normalize(v)
    assert np.isclose(out.sum(), 1.0)
    assert np.all(out >= 0)


def test_normalize_rejects_real_negative():
    with pytest.raises(ValueError):
        normalize(np.array([0.5, -0.1, 0.6]))


def test_normalize_rejects_zero_sum():
    with pytest.raises(ValueError):
        normalize(np.array([0.0, 0.0, 0.0]))


def test_pad_extends_with_zeros():
    out = pad(np.array([0.5, 0.5]), 4)
    assert out.tolist() == [0.5, 0.5, 0.0, 0.0]


def test_pad_same_length_is_noop():
    v = np.array([0.5, 0.5])
    out = pad(v, 2)
    assert out.tolist() == v.tolist()


def test_pad_too_long_raises():
    with pytest.raises(ValueError):
        pad(np.array([0.1, 0.2, 0.7]), 2)


def test_single_carbon_marginal_unlabeled():
    out = single_carbon_marginal(np.array([1.0, 0.0, 0.0]))
    assert np.allclose(out, [1.0, 0.0])


def test_single_carbon_marginal_fully_labeled():
    out = single_carbon_marginal(np.array([0.0, 0.0, 1.0]))
    assert np.allclose(out, [0.0, 1.0])


def test_single_carbon_marginal_exactly_one_labeled():
    # Unit always has exactly 1 of its 2 carbons labeled -> the one carbon
    # we keep has a 50% chance of being the labeled one.
    out = single_carbon_marginal(np.array([0.0, 1.0, 0.0]))
    assert np.allclose(out, [0.5, 0.5])


def test_single_carbon_marginal_rejects_wrong_length():
    with pytest.raises(ValueError):
        single_carbon_marginal(np.array([0.5, 0.5]))
