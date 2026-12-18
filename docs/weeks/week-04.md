# Week 4 · Attention from first principles

**Question:** How can each position in a sequence compute a context-dependent summary of the others, and what keeps that computation numerically and causally sound?

Start with [Week 3’s token embeddings](week-03.md#from-token-ids-to-vectors) and [Week 2’s gradient shapes](week-02.md#backward-pass-from-the-chain-rule). You’ll learn to hand-trace scaled dot-product attention, implement it stably with masks, derive the $\sqrt{d_k}$ scale, and test that a causal mask blocks information from later tokens. Week 5 assembles these pieces into a decoder block.

[Reading](#reading) · [Derivation](#scores-weights-and-outputs) · [Core lab and experiment](#lab-experiment-and-independent-work) · [Assessment and evidence](#assess-and-record-evidence)

**Prerequisites:** Matrix products and transposes with explicit shapes, the softmax from Week 1’s logistic function, and the Week 2 chain rule. The lab uses the existing `ai-research` Conda environment with NumPy and Matplotlib.

**Learning objectives.** Trace attention scores, weights, and outputs with their shapes. Implement a stable, masked softmax and test its invariants. Derive the variance argument for $1/\sqrt{d_k}$ and the softmax Jacobian, then measure saturation. Verify causal invariance, and explain why attention weights are not explanations.

| Block | Minutes | Work |
|---|---:|---|
| Theory and math | 90 | Trace worked example 1 by hand, then derive the score variance and the softmax Jacobian. |
| Reading | 60 | Read the two assigned excerpts in the [reading guide](../chapters/ai-foundations-and-reading-guide.md#week-04-reading) and write one sentence about each. |
| Lab and mini-project | 120 | Run the notebook, reproduce the hand trace, test masks and causal invariance, and complete the guided variation. |
| Experiment | 60 | Run the [score-scaling experiment](../experiments/week-04.md) and explain the Jacobian result at $d_k=4$. |
| Assessment | 60 | Work the required mix in the [practice bank](../assessments/week-04.md). |
| Research notes | 30 | Record the hand trace, the experiment table, and one limitation of the independence assumption. |

For six hours, read only §3.2.1 of the Transformer paper and Raschka §§3.3.1 and 3.5.1, for 30 minutes in total, and run the experiment without the plot. For an eighth hour, do the key-padding mask task or read Bahdanau et al. (2015).

## Reading

Follow the [Week 4 assignments in the AI Foundations and Reading Guide](../chapters/ai-foundations-and-reading-guide.md#week-04-reading).

- **Vaswani et al. (2017), *Attention Is All You Need*, §3.2 introduction and §3.2.1, “Scaled Dot-Product Attention” (30 min).** Find the footnote that justifies the $\sqrt{d_k}$ scale and restate its assumption in your own words. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) · [Paper guide](../papers/transformer.md)
- **Raschka, Ch. 3 (30 min).** Skim §§3.1–3.2 for motivation. Read §3.3 (self-attention without trainable weights), §3.4 (trainable $W_Q,W_K,W_V$), and §§3.5.1 and 3.5.3 (causal masking). Section 3.5.2 on dropout is optional, and §3.6 on multi-head attention belongs to Week 5. Section numbers follow the author’s [Chapter 3 notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb).

While you read, note which axis the softmax normalizes over and where the mask enters relative to the softmax.

## Scores, weights, and outputs

Let $Q\in\mathbb R^{n_q\times d_k}$ hold one query per row, $K\in\mathbb R^{n_k\times d_k}$ one key per row, and $V\in\mathbb R^{n_k\times d_v}$ one value per row. Scaled dot-product attention computes

| Operation | Shapes | Role |
|---|---|---|
| $S=QK^\top/\sqrt{d_k}$ | $(n_q,d_k)(d_k,n_k)\to(n_q,n_k)$ | Score every query against every key. |
| $A=\operatorname{softmax}_{\text{row}}(S)$ | $(n_q,n_k)\to(n_q,n_k)$ | Normalize over keys, so each row is a probability vector. |
| $O=AV$ | $(n_q,n_k)(n_k,d_v)\to(n_q,d_v)$ | Mix value rows using each query’s weights. |

Each output row is a convex combination of value rows, so it lies inside their convex hull. Dense attention costs $O(n_qn_kd)$ arithmetic and stores $n_qn_k$ weights per head. For self-attention over $n$ tokens that is quadratic in $n$, a cost Weeks 5 and 17 return to.

In **self-attention**, all three inputs come from one sequence $X\in\mathbb R^{n\times d_{\text{model}}}$: $Q=XW_Q$, $K=XW_K$, $V=XW_V$. Row $i$ of each depends only on token $i$. That is the fact that makes causal masking work.

### Worked example 1 · Trace three tokens with a causal mask

Let $d_k=4$, so the scale is $1/2$, and let query $i$ see only keys $1,\dots,i$.

$$
Q=\begin{bmatrix}1&0&0&0\\0&0&1&1\\1&1&0&0\end{bmatrix},\quad
K=\begin{bmatrix}0&0&0&0\\1&1&0&0\\2&2&0&0\end{bmatrix},\quad
V=\begin{bmatrix}10&0\\20&10\\30&0\end{bmatrix}.
$$

1. Query 1 sees only key 1, so its weight is 1 and its output is $(10,0)$.
2. Query 2 is orthogonal to keys 1 and 2. Both scores are 0, so the weights are $(\tfrac12,\tfrac12)$ and the output is the plain average $(15,5)$.
3. Query 3 has raw scores $(0,2,4)$ and scaled scores $(0,1,2)$. Its weights are $(1,e,e^2)/(1+e+e^2)\approx(0.090,0.245,0.665)$, and its output is about $(25.75,2.45)$.

```python
import numpy as np

Q = np.array([[1.0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 0, 0]])
K = np.array([[0.0, 0, 0, 0], [1, 1, 0, 0], [2, 2, 0, 0]])
V = np.array([[10.0, 0], [20, 10], [30, 0]])

S = Q @ K.T / np.sqrt(4)
S = np.where(np.tril(np.ones((3, 3), dtype=bool)), S, -np.inf)
A = np.exp(S - S.max(axis=1, keepdims=True))
A /= A.sum(axis=1, keepdims=True)
np.testing.assert_allclose(A.sum(axis=1), 1.0)
np.testing.assert_allclose(A @ V, [[10, 0], [15, 5], [25.752, 2.447]], atol=5e-4)
```

## Stable softmax and masks

Softmax is invariant to a constant shift, $\operatorname{softmax}(s)=\operatorname{softmax}(s-c\mathbf 1)$, because the factor $e^{-c}$ cancels between numerator and denominator. Taking $c=\max_js_j$ keeps every exponent at or below zero. Without the shift, scores near 1,000 overflow and every weight becomes `nan`.

A boolean mask marks which keys each query may use. Set disallowed scores to $-\infty$ **before** the softmax: their weights become exactly zero and the others renormalize. Zeroing weights after the softmax leaves rows that sum to less than one. A causal mask allows $j\le i$. A key-padding mask hides padded positions in a batch of unequal lengths. If every key in a row is masked, the softmax is $0/0$. Raise an error in that case rather than propagating `nan`.

## Why divide by $\sqrt{d_k}$

Assume the entries of $q,k\in\mathbb R^{d_k}$ are independent with mean 0 and variance 1. Then $\mathbb E[q_ik_i]=0$ and $\operatorname{Var}(q_ik_i)=\mathbb E[q_i^2]\mathbb E[k_i^2]=1$. The $d_k$ terms are independent, so

$$
\operatorname{Var}(q^\top k)=d_k,\qquad \operatorname{Var}\!\left(\frac{q^\top k}{\sqrt{d_k}}\right)=1.
$$

Without the scale, scores spread like $\sqrt{d_k}$ and the softmax approaches one-hot. To see why that hurts learning, differentiate $p_i=e^{s_i}/\sum_me^{s_m}$:

$$
\frac{\partial p_i}{\partial s_j}=p_i(\delta_{ij}-p_j),\qquad J=\operatorname{diag}(p)-pp^\top .
$$

Every row of $J$ sums to zero, because $\sum_ip_i=1$ for any scores. When $p$ is nearly one-hot, every entry of $J$ is nearly zero. The chain rule then passes almost no gradient back to $S$, and through it to $W_Q$ and $W_K$.

### Worked example 2 · Attention as weighting of historical analogs

Attention is a learned kernel regression: a weighted average of stored values, with weights set by query–key similarity. Treat the current situation as a query, past episodes as keys, and the outcome after each episode as its value. All numbers here are invented.

The query $q=(1.0,0.5)$ holds a standardized earnings surprise and pre-announcement drift. The episode keys are $(1.2,0.4)$, $(0.9,0.7)$, $(-1.0,-0.5)$, and $(0.1,-1.2)$. Their subsequent abnormal returns are $2.0\%$, $1.5\%$, $-1.8\%$, and $-0.4\%$.

1. The dot products are $(1.40,1.25,-1.25,-0.50)$. Scaled by $1/\sqrt2$, they become $(0.990,0.884,-0.884,-0.354)$.
2. The softmax weights are about $(0.432,0.389,0.066,0.113)$, so the weighted outcome is $1.28\%$.
3. A scale of 4 puts weights $(0.645,0.354,0,0)$ on the two nearest analogs and gives $1.82\%$. A scale of 0.05 gives nearly equal weights and $0.41\%$, close to the plain mean of $0.33\%$.

The scale acts like a kernel bandwidth: it sets how sharply the estimate concentrates on the most similar cases.

```python
import numpy as np

q = np.array([1.0, 0.5])
keys = np.array([[1.2, 0.4], [0.9, 0.7], [-1.0, -0.5], [0.1, -1.2]])
outcomes = np.array([2.0, 1.5, -1.8, -0.4])

for scale in [4.0, 1 / np.sqrt(2), 0.05]:
    s = keys @ q * scale
    w = np.exp(s - s.max())
    w /= w.sum()
    print(f"scale {scale:.3f}: weights {np.round(w, 3)}, outcome {w @ outcomes:+.2f}%")
```

**Contrast.** A dot product rewards length as well as direction. Adding a fifth episode at $(3.5,-0.3)$, the farthest from $q$ in Euclidean distance, gives it the largest weight (about 0.63). A distance-based kernel would rank it last. The notebook’s guided variation shows why the expansion $-\lVert q-k\rVert^2=2q^\top k-\lVert q\rVert^2-\lVert k\rVert^2$ explains the difference.

## Lab, experiment, and independent work

1. Open the [core Week 4 notebook](../downloads/week-04_attention_from_scratch.ipynb) in the existing Python 3.11 environment and run the cells in order. NumPy and Matplotlib cover the full lab. An optional cell checks the NumPy implementation against PyTorch’s `scaled_dot_product_attention` when PyTorch is installed. The repository version of the same functions, with unit tests, is `src/ai_research/attention.py`.
2. Reproduce worked examples 1 and 2. Confirm the stable softmax on scores near 1,000, and confirm that a fully masked row raises an error.
3. Run the [score-scaling experiment](../experiments/week-04.md). Explain where the unscaled maximum weight passes 0.9 and why the Jacobian norm is slightly larger without scaling at $d_k=4$.
4. Run the causal-invariance test, then complete the guided variation on distance-based scores. Finish one independent task: the key-padding mask with acceptance checks, or measuring score spread under learned-style projections. The [lab notes](../labs/02_attention_from_scratch.md) summarize the original short exercise.

## Assess and record evidence

Complete the required subset in the [Week 4 practice bank](../assessments/week-04.md). Save your hand trace with shapes, the experiment table with your explanation of the $d_k=4$ result, and the causal-invariance output. Use the [evidence record](../assessments/index.md#record-your-evidence) to identify your independent contribution and one next gap.

[Preview Week 5’s reading](../chapters/ai-foundations-and-reading-guide.md#week-05-reading) · [View the Week 5 checkpoint](../assessments/index.md#checkpoint-05)

## Investment research perspective

- Attention is a learned, context-dependent weighting of evidence. The analog example is the same operation as similarity-weighted forecasting from historical episodes, with a bandwidth that a Transformer learns rather than an analyst sets.
- High attention weights are not, by themselves, explanations. A weight shows how one layer mixed values, not which input changed the final output. Jain and Wallace (2019) found that different attention distributions can yield the same predictions, and Wiegreffe and Pinter (2019) qualified that claim, so the question is still debated. Test attributions by removing or changing the evidence and measuring the change in output.
- Causal masking is the model-level version of point-in-time discipline. Apply the same test to research pipelines: changing information dated after a decision must leave the decision unchanged.

**Hypothesis:** For post-earnings abnormal returns, an analog forecast with softmax weights over standardized event features, with the bandwidth chosen on a validation period, has lower out-of-sample error than both equal weighting and a single nearest neighbor. Use point-in-time features, a time-ordered split, and issuer-level grouping.

**Communication exercise:** Write a short note explaining to an investment committee why an attention heatmap shown by a vendor does not by itself show what drove a model’s recommendation, and what test would.
