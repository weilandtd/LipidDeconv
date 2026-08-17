import numpy as np

from lipiddeconv.params import logit, sigmoid, simplex_forward, simplex_inverse


def test_simplex_round_trip():
    p = np.array([0.5, 0.3, 0.2])
    logits = simplex_inverse(p)
    assert logits.shape == (2,)
    back = simplex_forward(logits)
    assert np.allclose(back, p, atol=1e-8)


def test_simplex_forward_sums_to_one():
    out = simplex_forward(np.array([1.5, -0.5]))
    assert np.isclose(out.sum(), 1.0)
    assert np.all(out >= 0)


def test_simplex_forward_zero_logits_is_uniform():
    out = simplex_forward(np.zeros(3))
    assert np.allclose(out, np.full(4, 0.25))


def test_logit_sigmoid_round_trip():
    for x in (0.01, 0.3, 0.5, 0.9, 0.99):
        assert np.isclose(sigmoid(logit(x)), x, atol=1e-6)
