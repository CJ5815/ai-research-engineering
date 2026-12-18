# Week 4 assessment · Attention from first principles

Use the notation from the [lesson](../weeks/week-04.md). A separate answer key is in the repository at `instructions/solutions/week-04.md`.

## Required work · 60 minutes

Complete **Q1** and **Q3** (10 minutes), **M1** (15 minutes), **C2** (25 minutes), and **E1** (10 minutes). The other questions are additional practice.

## Conceptual questions

1. **Q1 · Multiple choice.** For $Q$ of shape $(6,8)$, $K$ of shape $(10,8)$, and $V$ of shape $(10,5)$, what is the shape of $\operatorname{softmax}(QK^\top/\sqrt8)V$? A. $(6,5)$ · B. $(10,5)$ · C. $(6,10)$ · D. $(6,8)$.
2. **Q2 · Multiple choice.** Over which axis must the attention weights sum to one? A. Over keys, within each query’s row · B. Over queries, within each key’s column · C. Over all entries of the weight matrix · D. Over the feature dimension $d_k$.
3. **Q3 · Multiple choice.** Query and key entries are independent with mean 0 and variance 1, and $d_k=64$. What is the standard deviation of the *unscaled* score $q^\top k$? A. 1 · B. 8 · C. 64 · D. 4,096.
4. **Q4 · Short answer.** Explain why a mask sets disallowed scores to $-\infty$ before the softmax instead of setting their weights to zero afterward.
5. **Q5 · Short answer.** Explain why each attention output lies inside the convex hull of the value rows it can see. Give one consequence for what a single attention layer can and cannot output.

## Mathematics problems

1. **M1 · Trace with and without a mask.** Let $Q=\begin{bmatrix}2&0&0&0\\1&1&1&1\end{bmatrix}$, $K=\begin{bmatrix}1&0&0&0\\1&1&0&0\end{bmatrix}$, and $V=I_2$. Compute the scaled scores and the attention weights with no mask and with a causal mask. Then compute the second row’s weights without the $1/\sqrt{d_k}$ scale, and say which version is sharper.
2. **M2 · Softmax Jacobian.** Compute $J=\operatorname{diag}(p)-pp^\top$ for $p=(0.5,0.3,0.2)$ and for $p=(0.98,0.01,0.01)$. Verify that each row sums to zero and explain why it must. Compare the two matrices and explain what the second implies for training $W_Q$ and $W_K$.
3. **M3 · Variance and memory.** (a) If query and key entries are independent with mean 0 and variance $\sigma^2$, derive $\operatorname{Var}(q^\top k)$ and the scale that restores unit variance. (b) Dense attention over $n=8{,}192$ tokens stores one $n\times n$ weight matrix per head. In 16-bit floats, how much memory is that per head, and for 32 heads in one layer?

## Coding exercises

1. **C1 · Key-padding mask.** Build a batch of two sequences with lengths 5 and 3, padded to 5, with shape $(2,5,d)$. Construct a key-padding mask of shape $(2,1,5)$ and combine it with a causal mask by broadcasting. Accept only if padded keys get exactly zero weight, every row sums to one, and the short sequence’s real positions match an unpadded computation.
2. **C2 · Causal invariance test.** With random $W_Q,W_K,W_V$ and Week 3–style token embeddings, write a test that changes one token at position $t$. Assert that outputs before $t$ are bit-for-bit identical with the causal mask, and that at least one earlier output changes without it. Explain why exact equality, not a tolerance, is the right check here.

## Research and executive communication

- **R1.** Design an out-of-sample test of analog weighting for post-earnings abnormal returns. Compare softmax-weighted analogs (bandwidth chosen on validation data), equal weighting, and a single nearest neighbor. Specify point-in-time features, the split, the metric, and one source of look-ahead bias to guard against.
- **E1.** In 100 words or fewer, explain to an investment committee why a vendor’s attention heatmap does not by itself show what drove a model’s recommendation, and what test would.
