# Week 3 · NLP, tokenization, and embeddings

**Question:** How does raw text become integer IDs and vectors a model can learn from, and what does each choice discard?

Start with [Week 2’s gradient shapes](week-02.md#backward-pass-from-the-chain-rule). You’ll learn to estimate a count-based language model, train and trace byte-pair encoding, and compare count and embedding representations of financial text. Week 4’s attention operates on token-embedding matrices like the ones built here.

[Reading](#reading) · [Derivation](#from-text-to-token-ids) · [Core lab and experiment](#lab-experiment-and-independent-work) · [Assessment and evidence](#assess-and-record-evidence)

**Prerequisites:** Python dictionaries, `collections.Counter`, and regular expressions at the level of `re.findall`. Week 1 dot products and Week 2 gradient shapes. The lab uses the existing `ai-research` Conda environment with NumPy and Matplotlib.

**Learning objectives.** Trace text through tokens, IDs, and vectors with their shapes. Derive and compute bigram estimates with smoothing. Train byte-level BPE by hand and in code, and test its round-trip guarantee. Diagnose what bag-of-words and co-occurrence similarity can and cannot detect in financial text.

| Block | Minutes | Work |
|---|---:|---|
| Theory and math | 90 | Derive the bigram estimate, trace three BPE merges, and derive the embedding-lookup gradient below. |
| Reading | 60 | Read the two assigned excerpts in the [reading guide](../chapters/ai-foundations-and-reading-guide.md#week-03-reading) and write one sentence about each. |
| Lab and mini-project | 120 | Run the notebook, verify the hand traces, and complete the guided digit-splitting variation. |
| Experiment | 60 | Run the [vocabulary and compression experiment](../experiments/week-03.md) and explain one result you did not predict. |
| Assessment | 60 | Work the required mix in the [practice bank](../assessments/week-03.md). |
| Research notes | 30 | Record the round-trip check, the experiment table, and one limitation. |

For six hours, read Raschka §§2.2, 2.5, and 2.7 for 30 minutes and skip the AIMA section. Run the experiment cell as given and interpret it for 30 minutes. For an eighth hour, try the optional production-tokenizer comparison or the add-$k$ perplexity exercise.

## Reading

Follow the [Week 3 assignments in the AI Foundations and Reading Guide](../chapters/ai-foundations-and-reading-guide.md#week-03-reading) for the Raschka and Russell–Norvig excerpts and timing. In Raschka’s Chapter 2, skim §2.1 and read §§2.2–2.5 and §2.7. Note where text becomes token IDs (§2.3) and where token IDs become vectors (§2.7). Sections 2.6 and 2.8 are optional previews of Weeks 4–6. Section numbers follow the author’s [Chapter 2 notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb). In AIMA §22.1, identify the independence assumption that makes an n-gram model countable.

Optional primary source: Sennrich, Haddow, and Birch (2016), *Neural Machine Translation of Rare Words with Subword Units*, ACL, introduced BPE for open-vocabulary translation. [arXiv:1508.07909](https://arxiv.org/abs/1508.07909)

## From text to token IDs

A **tokenizer** maps a string $s$ to a sequence of tokens. A **vocabulary** $V$ assigns each token an integer ID in $\{0,\dots,|V|-1\}$. Encoding composes the two, $s\mapsto(i_1,\dots,i_m)$. Decoding maps IDs back to text.

Two properties decide what information survives.

- **Coverage.** A word vocabulary fit on training text sends any unseen word to a reserved $\langle unk\rangle$ ID. All unseen words then share one ID, so the model cannot tell a new issuer from a misspelling.
- **Round trip.** A tokenizer is lossless when $\operatorname{decode}(\operatorname{encode}(s))=s$ for every string. Lowercasing, whitespace collapsing, and $\langle unk\rangle$ each break this property. Byte-level BPE keeps it by construction.

Sequence length matters as much as coverage. Compute and context windows are budgeted in tokens, so a tokenizer that splits a word into five pieces uses five times the context of one that keeps it whole.

## A count-based language model

A bigram model assumes each token depends only on the previous one. With sentence markers $w_0=\langle s\rangle$ and $w_{m+1}=\langle/s\rangle$,

$$
P(w_{1:m})=\prod_{t=1}^{m+1}P(w_t\mid w_{t-1}).
$$

Let $\theta_{b\mid a}=P(b\mid a)$, let $c(a,b)$ count the adjacent pair, and let $c(a)=\sum_b c(a,b)$ count $a$ as a left context. For one context $a$, maximize $\sum_b c(a,b)\log\theta_{b\mid a}$ subject to $\sum_b\theta_{b\mid a}=1$. The Lagrangian condition $c(a,b)/\theta_{b\mid a}=\lambda$ gives $\theta_{b\mid a}=c(a,b)/\lambda$, and the constraint forces $\lambda=c(a)$:

$$
\hat\theta_{b\mid a}=\frac{c(a,b)}{c(a)},\qquad
\hat\theta^{(k)}_{b\mid a}=\frac{c(a,b)+k}{c(a)+k|V|}.
$$

The add-$k$ estimate adds $k$ pseudo-counts to each of the $|V|$ possible next tokens, which keeps the distribution normalized. Every unseen pair gets nonzero probability, and probability moves away from the pairs that were observed. Choose $k$ on a validation block, not the test block.

### Worked example 1 · Count three sentences

Take *revenue rose*, *sales rose*, and *revenue fell*. The possible next tokens are revenue, sales, rose, fell, and $\langle/s\rangle$, so $|V|=5$.

1. Pad and count: $c(\langle s\rangle)=3$ and $c(\text{revenue})=2$, with $c(\text{revenue},\text{rose})=c(\text{revenue},\text{fell})=1$.
2. The maximum-likelihood estimate is $\hat P(\text{rose}\mid\text{revenue})=1/2$, and $\hat P(\text{sales}\mid\text{revenue})=0$.
3. With $k=1$, $\hat P(\text{rose}\mid\text{revenue})=(1+1)/(2+5)=2/7$ and $\hat P(\text{sales}\mid\text{revenue})=1/7$. The five smoothed probabilities $1/7,1/7,2/7,2/7,1/7$ sum to one.

```python
from collections import Counter

sentences = [["revenue", "rose"], ["sales", "rose"], ["revenue", "fell"]]
pairs, contexts = Counter(), Counter()
for s in sentences:
    padded = ["<s>", *s, "</s>"]
    for a, b in zip(padded, padded[1:]):
        pairs[a, b] += 1
        contexts[a] += 1

def p(a, b, k=0.0, v=5):
    return (pairs[a, b] + k) / (contexts[a] + k * v)

assert p("revenue", "rose") == 0.5
assert abs(sum(p("revenue", b, k=1) for b in ["revenue", "sales", "rose", "fell", "</s>"]) - 1) < 1e-12
```

## Byte-pair encoding

Byte-level BPE starts from the 256 byte values, so its base vocabulary already covers every UTF-8 string and it never needs $\langle unk\rangle$. Training repeats one step $M$ times:

1. Split the training text into chunks, such as letter runs, digit runs, and punctuation runs, each with an optional leading space. Merges never cross chunk boundaries.
2. Count adjacent ID pairs across all chunks, weighted by chunk frequency.
3. Replace the most frequent pair with a new ID $256+t$ and record the merge.

Encoding applies the recorded merges in training order. Decoding concatenates each token’s bytes, so $\operatorname{decode}(\operatorname{encode}(s))=s$ holds by construction. The vocabulary has $256+M$ entries. This transparent version costs $O(Mn)$ to encode $n$ bytes. Production tokenizers use priority queues and caches.

### Worked example 2 · Three merges, then an unseen word

Take chunk counts {rate: 4, rates: 2, ratio: 3}. Ties go to the numerically smaller pair of IDs.

| Step | Most frequent pair | Count | Corpus after the merge | Tokens |
|---|---|---:|---|---:|
| Start | — | — | r·a·t·e (×4), r·a·t·e·s (×2), r·a·t·i·o (×3) | 41 |
| 1 | *a t* ties *r a*. Since `a`=97 < `r`=114, choose *a t* | 9 | r·at·e, r·at·e·s, r·at·i·o | 32 |
| 2 | *r at* | 9 | rat·e, rat·e·s, rat·i·o | 23 |
| 3 | *rat e* | 6 | rate, rate·s, rat·i·o | 17 |

The unseen word *rated* encodes as *rate* + *d*. A word vocabulary built from {rate, rates, ratio} would return $\langle unk\rangle$ and lose the word entirely.

```python
from collections import Counter

chunks = {"rate": 4, "rates": 2, "ratio": 3}
pairs = Counter()
for word, n in chunks.items():
    for pair in zip(word, word[1:]):
        pairs[pair] += n
best = max(pairs, key=lambda p: (pairs[p], -ord(p[0]), -ord(p[1])))
assert pairs["r", "a"] == pairs["a", "t"] == 9
assert best == ("a", "t")
```

### Contrast · Numbers in financial text

Frequent words compress well because they repeat. Amounts such as \$3,125.3 million rarely repeat exactly, so their pieces stay short. With 400 requested merges on the lab corpus, the toy tokenizer splits “ \$3,125.3 million” into “ \$”, “3”, “,”, “12”, “5”, “.”, “3”, “ million”. The split of *125* into *12* + *5* depends on which digit pairs happened to be frequent in training. Two amounts that differ by one digit can therefore have different token boundaries. Some production tokenizers split numbers into single digits or short fixed-length groups for this reason.

## From token IDs to vectors

**One-hot and lookup.** Let token $i$ be a one-hot column $x=e_i\in\{0,1\}^{|V|}$ and let $E\in\mathbb R^{|V|\times d}$ be an embedding matrix. Then $x^\top E=E_{i,:}$, so multiplying by a one-hot vector is a row lookup. For $n$ IDs, `E[ids]` has shape $(n,d)$ and costs $O(nd)$, not $O(n|V|d)$.

**Gradient.** Stack the one-hot rows into $X\in\{0,1\}^{n\times|V|}$, so the lookup is $XE$. If $G\in\mathbb R^{n\times d}$ is the loss gradient for the looked-up rows, Week 2’s rule gives $\nabla_E L=X^\top G$. Rows of tokens absent from the batch get zero gradient. A token that appears $r$ times gets the sum of its $r$ rows of $G$.

**Bag-of-words.** Summing one-hot rows over a document gives a count vector in $\mathbb R^{|V|}$. Documents become rows of an $(n_{\text{docs}},|V|)$ matrix, and word order is discarded.

**Distributional embeddings.** Count co-occurrences within a window to get $C\in\mathbb R^{|V|\times|V|}$, with $N=\sum_{ij}C_{ij}$. Positive pointwise mutual information compares each count with its value under independence:

$$
\operatorname{PPMI}_{ij}=\max\!\left(0,\ \log\frac{C_{ij}N}{C_{i\cdot}C_{\cdot j}}\right).
$$

Truncated SVD, $W=U_k\Sigma_k^{1/2}\in\mathbb R^{|V|\times k}$, gives dense word vectors. Levy and Goldberg (2014) relate this factorization to skip-gram word2vec. Two words become similar when they share neighbors, even if they never appear together.

### Worked example 3 · A repeated token’s gradient

Let $|V|=4$, $d=3$, the batch IDs be $(2,0,2)$, and every upstream gradient row be $(1,1,1)$. Row 2 of $\nabla_E L$ must be $(2,2,2)$, because token 2 appears twice. Row 1 and row 3 stay zero. NumPy’s buffered fancy-index assignment `grad[ids] += G` writes row 2 only once and returns $(1,1,1)$. Use `np.add.at`, which accumulates.

```python
import numpy as np

ids = np.array([2, 0, 2])
G = np.ones((3, 3))
one_hot = np.eye(4)[ids]           # shape (n, |V|)

grad = np.zeros((4, 3))
np.add.at(grad, ids, G)
np.testing.assert_array_equal(grad, one_hot.T @ G)
np.testing.assert_array_equal(grad[2], [2.0, 2.0, 2.0])

buggy = np.zeros((4, 3))
buggy[ids] += G
assert buggy[2, 0] == 1.0           # the repeated update was lost
```

## Lab, experiment, and independent work

1. Open the [core Week 3 notebook](../downloads/week-03_tokenization_embeddings.ipynb) in the existing Python 3.11 environment and run the cells in order. NumPy and Matplotlib cover the full lab. An optional cell compares the toy tokenizer with `tiktoken` when it is installed. Its first use downloads an encoding file but needs no API key. The repository version of the same functions, with unit tests, is `src/ai_research/tokenization.py`.
2. Confirm that the notebook reproduces worked examples 1–3. Then run the round-trip check on a string with accented characters, double spaces, and a newline.
3. Run the [vocabulary and compression experiment](../experiments/week-03.md). Explain where the curve flattens, why training stops before 400 merges, and what the new company name costs each tokenizer.
4. Complete the guided variation. Split digits individually, retrain, and compare tokens per amount and per word with the original run. Then do one independent task from the notebook: held-out perplexity under add-$k$ smoothing, or an `<amount>` placeholder with acceptance tests.

## Assess and record evidence

Complete the required subset in the [Week 3 practice bank](../assessments/week-03.md). Save your hand trace of a BPE merge sequence, the experiment table with one unexpected result, and the variation’s before-and-after numbers. Use the [evidence record](../assessments/index.md#record-your-evidence) to identify your independent contribution and one next gap.

[Preview Week 4’s reading](../chapters/ai-foundations-and-reading-guide.md#week-04-reading) · [View the Week 5 checkpoint](../assessments/index.md#checkpoint-05)

## Investment research perspective

- Token counts, not word counts, set API cost and context limits. Numeric tables and tickers can use several times more tokens per character than prose. Estimate token budgets from your own documents before planning a large extraction run.
- A word vocabulary frozen at one date cannot represent issuers, products, or tickers that appear later. Subword tokenizers avoid the unknown token, but the new name arrives as fragments whose meaning must come from context.
- Distributional similarity measures how replaceable words are in context. *Rose* and *fell* are near neighbors, so similarity search alone cannot tell guidance raised from guidance cut. Direction and sign need explicit extraction or verification.

**Hypothesis:** On held-out earnings-release sentences, a language model’s numeric extraction error rate rises with the number of tokens per numeric value, after controlling for value magnitude and formatting. Week 7 tests extraction on a fixed synthetic fixture. Measure tokens per value with the model’s own tokenizer and compare exact-match accuracy across fragmentation bins.

**Communication exercise:** Write a short note for a portfolio manager explaining why “the model read the whole 10-K” depends on token limits, and why tables cost more than prose.
