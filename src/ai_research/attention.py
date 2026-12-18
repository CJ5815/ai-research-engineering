"""Scaled dot-product attention in NumPy (Week 4).

Shapes follow the Transformer paper. Queries ``q`` have shape ``(..., n_q, d_k)``,
keys ``k`` have ``(..., n_k, d_k)``, and values ``v`` have ``(..., n_k, d_v)``.
Leading axes (batch, heads) broadcast. A boolean ``mask`` broadcastable to
``(..., n_q, n_k)`` is True where a query may attend to a key.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def softmax(x: ArrayLike, axis: int = -1) -> Array:
    """Numerically stable softmax along ``axis``.

    Subtracting the maximum leaves the result unchanged, because
    ``softmax(s) = softmax(s - c)`` for any constant ``c``, and keeps ``exp`` from
    overflowing. Entries equal to ``-inf`` receive exactly zero weight. A slice
    whose entries are all ``-inf`` has no defined softmax and raises.
    """
    x = np.asarray(x, dtype=np.float64)
    top = x.max(axis=axis, keepdims=True)
    if np.any(np.isneginf(top)):
        raise ValueError("softmax is undefined for a slice where every entry is -inf")
    e = np.exp(x - top)
    return e / e.sum(axis=axis, keepdims=True)


def softmax_jacobian(p: ArrayLike) -> Array:
    """Return ``diag(p) - p p^T``, the Jacobian of softmax at output ``p``.

    Entry ``(i, j)`` is the derivative of ``p_i`` with respect to score ``s_j``.
    Each row sums to zero because the probabilities always sum to one.
    """
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError("p must be a 1-D probability vector")
    return np.diag(p) - np.outer(p, p)


def causal_mask(n_q: int, n_k: int | None = None) -> NDArray[np.bool_]:
    """Boolean ``(n_q, n_k)`` mask that lets query ``i`` attend to keys ``j <= i``."""
    n_k = n_q if n_k is None else n_k
    if n_q < 1 or n_k < 1:
        raise ValueError("sequence lengths must be positive")
    return np.tril(np.ones((n_q, n_k), dtype=bool))


def scaled_dot_product_attention(
    q: ArrayLike,
    k: ArrayLike,
    v: ArrayLike,
    mask: ArrayLike | None = None,
    scale: float | None = None,
) -> tuple[Array, Array]:
    """Return ``(softmax(q k^T * scale) v, weights)``.

    ``scale`` defaults to ``1 / sqrt(d_k)``. Pass ``scale=1.0`` to reproduce
    unscaled dot-product attention. Masked scores are set to ``-inf`` so their
    weights are exactly zero. The weights have shape ``(..., n_q, n_k)`` and
    each row sums to one over the keys. Dense attention costs ``O(n_q n_k d)``
    time and stores ``O(n_q n_k)`` weights per batch element and head.
    """
    q, k, v = (np.asarray(a, dtype=np.float64) for a in (q, k, v))
    if q.ndim < 2 or k.ndim < 2 or v.ndim < 2:
        raise ValueError("q, k, and v need at least two axes: (sequence, feature)")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError(f"query and key widths differ: {q.shape[-1]} != {k.shape[-1]}")
    if k.shape[-2] != v.shape[-2]:
        raise ValueError(f"key and value lengths differ: {k.shape[-2]} != {v.shape[-2]}")
    if scale is None:
        scale = 1.0 / np.sqrt(q.shape[-1])
    scores = (q @ np.swapaxes(k, -1, -2)) * scale
    if mask is not None:
        allowed = np.asarray(mask, dtype=bool)
        scores = np.where(allowed, scores, -np.inf)
    weights = softmax(scores, axis=-1)
    return weights @ v, weights


def attention(q: ArrayLike, k: ArrayLike, v: ArrayLike, causal: bool = False) -> tuple[Array, Array]:
    """Backward-compatible wrapper for square self-attention with an optional causal mask."""
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    mask = None
    if causal:
        if q.shape[-2] != k.shape[-2]:
            raise ValueError("Toy causal attention requires equal sequence lengths")
        mask = causal_mask(q.shape[-2])
    return scaled_dot_product_attention(q, k, v, mask=mask)
