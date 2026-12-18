# Week 4 experiment · Score scale, saturation, and gradient size

This is a controlled teaching example for [Week 4](../weeks/week-04.md). It tests the variance argument for dividing attention scores by $\sqrt{d_k}$, and measures what happens to the softmax and its gradient without that scale.

## Protocol

**Hypothesis:** With independent standard-normal queries and keys, the standard deviation of unscaled scores grows like $\sqrt{d_k}$. The attention distribution then saturates (larger maximum weight, lower entropy), and the Frobenius norm of the softmax Jacobian $J=\operatorname{diag}(p)-pp^\top$ falls. Dividing by $\sqrt{d_k}$ keeps all three roughly constant.

| Element | Specification |
|---|---|
| Data | NumPy random generator, seed 2026. For each $d_k\in\{4,16,64,256,1024\}$, 2,000 independent trials, each with one query and 16 keys whose entries are independent $\mathcal N(0,1)$. This matches the paper’s illustrative assumption, not trained activations. |
| Comparison | Unscaled scores $q^\top k$ versus scaled scores $q^\top k/\sqrt{d_k}$ on the same draws, a paired design. |
| Metrics | Standard deviation of all scores, mean maximum attention weight, mean entropy divided by $\log 16$ (1 = uniform), and mean $\lVert J\rVert_F$. |
| Reproduction | Run the [notebook](../downloads/week-04_attention_from_scratch.ipynb) from top to bottom. The functions are unit-tested in `tests/test_attention_week04.py`. |

## Observed results

Python 3.11.18, NumPy 2.4.6, and Matplotlib 3.11.2. The run is deterministic, so a repeat reproduces these values exactly.

| $d_k$ | Score SD, unscaled | Score SD, scaled | Max weight, unscaled | Max weight, scaled | Entropy, unscaled | Entropy, scaled | $\lVert J\rVert_F$, unscaled | $\lVert J\rVert_F$, scaled |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.02 | 1.01 | 0.430 | 0.236 | 0.633 | 0.857 | 0.3241 | 0.2982 |
| 16 | 3.98 | 0.99 | 0.688 | 0.243 | 0.324 | 0.854 | 0.2766 | 0.3027 |
| 64 | 8.00 | 1.00 | 0.849 | 0.247 | 0.143 | 0.851 | 0.1720 | 0.3052 |
| 256 | 16.08 | 1.00 | 0.925 | 0.249 | 0.068 | 0.848 | 0.0963 | 0.3056 |
| 1024 | 32.12 | 1.00 | 0.963 | 0.249 | 0.032 | 0.849 | 0.0501 | 0.3054 |

The results support the hypothesis. Unscaled score spread matched $\sqrt{d_k}$ to within about 1% at every width (2, 4, 8, 16, 32). By $d_k=256$ the mean maximum weight exceeded 0.9, and at $d_k=1024$ the normalized entropy was 0.03, close to one-hot. The Jacobian norm fell by a factor of about six between the scaled value and the unscaled value at $d_k=1024$. Scaled scores kept every metric nearly constant.

One result runs the other way. At $d_k=4$ the unscaled Jacobian norm (0.324) is slightly *larger* than the scaled one (0.298). Over 16 keys, $\lVert\operatorname{diag}(p)-pp^\top\rVert_F$ is about 0.242 for a uniform $p$, 0.5 when $p$ splits evenly between two keys, and 0 for a one-hot $p$. Moderate sharpening therefore increases gradient size, and only heavy saturation removes it. Under this experiment’s assumption, practical head widths such as 64 or 128 sit well inside the saturated regime, which is why the scale matters.

## Limitations

Trained queries and keys are neither independent nor unit-variance, and layer normalization and learned projections change their scale. The experiment confirms the arithmetic of the paper’s argument, not the behavior of a trained model. The Jacobian norm measures the local sensitivity of one softmax, not the end-to-end gradient through a network. To test the argument on real models, measure score spread and attention entropy per layer and head in a trained checkpoint.

**Follow-up:** Repeat the measurement with $W_Q,W_K$ initialized at several scales and fed Week 3–style embeddings, as in the notebook’s second independent task. Then, in Week 5, record attention entropy in the toy decoder before and after layer normalization.
