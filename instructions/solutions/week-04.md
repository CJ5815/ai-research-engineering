# Week 4 · Answer key

## Conceptual answers

- **Q1: A.** The weights are $(6,10)$ and multiply $V$ of shape $(10,5)$, giving $(6,5)$. B is the shape of $V$. C is the weight matrix before mixing values. D would require $d_v=8$.
- **Q2: A.** Each query’s row is a probability distribution over the keys it may attend to. B normalizes how much each key is used, which is a different quantity. C makes one global distribution. D confuses the score with the vectors that produce it.
- **Q3: B.** $\operatorname{Var}(q^\top k)=d_k=64$, so the standard deviation is 8. A is the scaled value. C is the variance, not the standard deviation. D squares the variance.
- **Q4.** Softmax renormalizes. With $-\infty$ scores, the disallowed terms contribute $e^{-\infty}=0$ to the denominator, so the allowed weights still sum to one. Zeroing afterward leaves a row that sums to less than one, which shrinks the output toward zero and lets masked scores influence the normalization. Full credit names the renormalization.
- **Q5.** Each output is $\sum_jA_{ij}v_j$ with $A_{ij}\ge0$ and $\sum_jA_{ij}=1$, which is a convex combination. One layer can only interpolate between visible values. It cannot produce a vector outside their hull, such as one larger in every coordinate than all of them. Output projections, residual connections, and feedforward layers in Week 5 add that capacity.

## Mathematics

1. **M1.** $d_k=4$, so the scale is $1/2$. Raw scores are $\begin{bmatrix}2&2\\1&2\end{bmatrix}$, and scaled scores are $\begin{bmatrix}1&1\\0.5&1\end{bmatrix}$.
    - No mask: row 1 is $(0.5,0.5)$. Row 2 is $\big(1,e^{0.5}\big)/(1+e^{0.5})\approx(0.3775,0.6225)$. Because $V=I_2$, the outputs equal the weights.
    - Causal mask: row 1 becomes $(1,0)$, and row 2 is unchanged because query 2 may see both keys.
    - Unscaled row 2: $(1,e)/(1+e)\approx(0.2689,0.7311)$. This version is sharper because the score gap doubles from 0.5 to 1.
2. **M2.** For $p=(0.5,0.3,0.2)$: $J=\begin{bmatrix}0.25&-0.15&-0.10\\-0.15&0.21&-0.06\\-0.10&-0.06&0.16\end{bmatrix}$. For $p=(0.98,0.01,0.01)$: $J=\begin{bmatrix}0.0196&-0.0098&-0.0098\\-0.0098&0.0099&-0.0001\\-0.0098&-0.0001&0.0099\end{bmatrix}$. Each row sums to zero because $\sum_ip_i=1$ for every score vector, so adding a constant to all scores changes nothing and $J\mathbf 1=0$. The second matrix’s entries are more than ten times smaller. Gradients reaching the scores, and through them $W_Q$ and $W_K$, are correspondingly small, so a saturated head learns slowly.
3. **M3.** (a) $\operatorname{Var}(q_ik_i)=\mathbb E[q_i^2]\mathbb E[k_i^2]=\sigma^4$, and independence across $i$ gives $\operatorname{Var}(q^\top k)=d_k\sigma^4$. Dividing by $\sigma^2\sqrt{d_k}$ restores unit variance. (b) $8192^2\times2$ bytes $=134{,}217{,}728$ bytes $=128$ MiB per head, and $32\times128$ MiB $=4$ GiB per layer, per sequence. This is the motivation for memory-efficient kernels such as FlashAttention, which avoid storing the full matrix.

## Coding acceptance

- **C1.** Build `pad = np.arange(5)[None, :] < lengths[:, None]`, reshape it to $(2,1,5)$, and use `pad & causal_mask(5)`, which broadcasts to $(2,5,5)$. Required assertions: weights on keys 3 and 4 of the second sequence are exactly zero, all rows sum to one within `1e-12`, and `out[1, :3]` matches attention on the unpadded length-3 sequence with its own causal mask. Padded query rows still attend to real keys and produce values that downstream code must ignore or mask in the loss. Full credit states that.
- **C2.** Changing token $t$ changes row $t$ of $Q,K,V$ only. Under the causal mask, rows $i<t$ assign $-\infty$ to key $t$, so its weight is exactly zero and its value is multiplied by zero. Every term those rows compute is bit-identical, so `np.testing.assert_array_equal` on `out[:t]` must pass. A tolerance would hide a one-position mask error that leaks a small amount of future information. Without the mask, at least one earlier row changes. The reference test is `test_causal_outputs_ignore_future_inputs` in `tests/test_attention_week04.py`.

## Research and executive responses

- **R1.** Features: standardized surprise and pre-announcement drift computed only from data available before the release timestamp. Split: time-ordered development, validation, and test periods, with issuers grouped so that the same firm’s events do not inform their own forecast. Choose the bandwidth on validation, then freeze it. Metric: out-of-sample mean squared or absolute forecast error with block-bootstrap intervals, plus the rank correlation of forecasts with outcomes. Look-ahead risks include analog episodes whose outcome windows overlap the forecast date, and features revised after the fact. Full credit requires point-in-time features, a frozen bandwidth, a matched comparison, and a named look-ahead channel.
- **E1.** “An attention heatmap shows how one layer blended pieces of the text together, not which piece changed the recommendation. Models can reach the same answer through different attention patterns, and the heatmap covers one layer among many. The real test is an intervention: remove or change the highlighted evidence, rerun the model, and see whether the recommendation changes. If it doesn’t, the highlight wasn’t what drove it.” Full credit distinguishes mixing weights from causal influence and proposes an intervention test.
