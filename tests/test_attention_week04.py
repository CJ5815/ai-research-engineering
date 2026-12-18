import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from ai_research.attention import (
    attention,
    causal_mask,
    scaled_dot_product_attention,
    softmax,
    softmax_jacobian,
)


def test_hand_trace_matches_lesson():
    q = np.array([[1.0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 0, 0]])
    k = np.array([[0.0, 0, 0, 0], [1, 1, 0, 0], [2, 2, 0, 0]])
    v = np.array([[10.0, 0], [20, 10], [30, 0]])
    out, w = scaled_dot_product_attention(q, k, v, mask=causal_mask(3))
    e = np.exp([0.0, 1.0, 2.0])
    np.testing.assert_allclose(w[0], [1, 0, 0])
    np.testing.assert_allclose(w[1], [0.5, 0.5, 0])
    np.testing.assert_allclose(w[2], e / e.sum())
    np.testing.assert_allclose(out[2], w[2] @ v)
    np.testing.assert_allclose(out[2], [25.752, 2.447], atol=5e-4)


def test_softmax_is_shift_invariant_and_stable():
    s = np.array([1000.0, 1001.0, 999.0])
    np.testing.assert_allclose(softmax(s), softmax(s - 1000.0))
    assert np.all(np.isfinite(softmax(s)))


def test_fully_masked_row_raises():
    with pytest.raises(ValueError):
        softmax(np.array([-np.inf, -np.inf]))
    q = np.ones((2, 3))
    with pytest.raises(ValueError):
        scaled_dot_product_attention(q, q, q, mask=np.array([[True, True], [False, False]]))


def test_masked_weights_are_exactly_zero_and_rows_sum_to_one():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 4))
    _, w = scaled_dot_product_attention(x, x, x, mask=causal_mask(5))
    assert np.all(w[np.triu_indices(5, 1)] == 0.0)
    np.testing.assert_allclose(w.sum(axis=-1), 1.0)


def test_batched_heads_broadcast_and_shapes():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(2, 3, 6, 8))   # batch, heads, n_q, d_k
    k = rng.normal(size=(2, 3, 10, 8))
    v = rng.normal(size=(2, 3, 10, 5))
    out, w = scaled_dot_product_attention(q, k, v)
    assert out.shape == (2, 3, 6, 5) and w.shape == (2, 3, 6, 10)
    single, _ = scaled_dot_product_attention(q[1, 2], k[1, 2], v[1, 2])
    np.testing.assert_allclose(out[1, 2], single)


def test_shape_validation():
    with pytest.raises(ValueError):
        scaled_dot_product_attention(np.ones((2, 3)), np.ones((2, 4)), np.ones((2, 1)))
    with pytest.raises(ValueError):
        scaled_dot_product_attention(np.ones((2, 3)), np.ones((2, 3)), np.ones((4, 1)))


def test_causal_outputs_ignore_future_inputs():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(6, 4))
    wq, wk, wv = (rng.normal(size=(4, 4)) for _ in range(3))
    changed = x.copy()
    changed[4] += 10.0
    out_a, _ = scaled_dot_product_attention(x @ wq, x @ wk, x @ wv, mask=causal_mask(6))
    out_b, _ = scaled_dot_product_attention(changed @ wq, changed @ wk, changed @ wv, mask=causal_mask(6))
    np.testing.assert_array_equal(out_a[:4], out_b[:4])
    assert not np.allclose(out_a[4:], out_b[4:])


def test_softmax_jacobian_matches_finite_differences():
    s = np.array([0.3, -1.2, 2.0, 0.5])
    p = softmax(s)
    eps = 1e-6
    numeric = np.column_stack(
        [(softmax(s + eps * e) - softmax(s - eps * e)) / (2 * eps) for e in np.eye(4)]
    )
    np.testing.assert_allclose(softmax_jacobian(p), numeric, atol=1e-9)
    np.testing.assert_allclose(softmax_jacobian(p).sum(axis=1), 0.0, atol=1e-15)


def test_legacy_wrapper_matches_new_function():
    x = np.eye(3)
    out, w = attention(x, x, x, causal=True)
    out2, w2 = scaled_dot_product_attention(x, x, x, mask=causal_mask(3))
    np.testing.assert_array_equal(w, w2)
    np.testing.assert_array_equal(out, out2)
