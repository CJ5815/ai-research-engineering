# Week 3 experiment · Vocabulary, compression, and numbers

This is a controlled teaching example for [Week 3](../weeks/week-03.md). It measures how byte-level BPE trades vocabulary size against sequence length, and how a word vocabulary fails on unseen text.

## Protocol

**Hypothesis:** On held-out synthetic earnings sentences, more BPE merges reduce tokens per word with diminishing returns, but dollar amounts stay split into several tokens. A word vocabulary fit on training sentences will map an unseen company name to $\langle unk\rangle$, while byte-level BPE will round-trip every held-out sentence.

| Element | Specification |
|---|---|
| Data | Three fixed sentence templates filled with four metrics, six direction verbs, amounts drawn uniformly from 50 to 5,000 (one decimal, comma-grouped), percentages from 0.5 to 25, quarters, and years. Fictional company names only. No real disclosures. |
| Split | 400 training sentences (seed 2026) use five companies. 200 held-out sentences (seed 2027) add a sixth, *Fernhill*. That name is a deliberate, controlled distribution shift. |
| Independent variable | Requested BPE merges: 0, 25, 50, 100, 200, 400. Training stops early when no pair occurs at least twice. |
| Baseline | Lowercased word and punctuation tokens with a vocabulary built from the training sentences, plus $\langle unk\rangle$. |
| Metrics | Held-out tokens per whitespace-separated word, UTF-8 bytes per token, exact round-trip rate, mean tokens per dollar amount (with its leading space), and the word baseline’s unknown-token rate by token type. |
| Reproduction | Run the [notebook](../downloads/week-03_tokenization_embeddings.ipynb) from top to bottom. The same functions are unit-tested in `tests/test_tokenization.py`. |

## Observed results

Python 3.11.18, NumPy 2.4.6, and Matplotlib 3.11.2. The run is deterministic, so a repeat reproduces these values exactly.

**Word vocabulary baseline.** The training vocabulary has 309 entries, including $\langle unk\rangle$. Of the 3,318 held-out tokens, 4.6% are unknown. The rate is 2.7% for alphabetic tokens and 13.8% for digit runs. All 38 unknown alphabetic tokens are *fernhill*.

| Requested merges | Learned merges | Tokens per word | Bytes per token | Round trip | Tokens per amount | “ Fernhill” |
|---:|---:|---:|---:|---|---:|---|
| 0 | 0 | 5.90 | 1.00 | 200/200 | 8.61 | 9 tokens |
| 25 | 25 | 4.00 | 1.48 | 200/200 | 7.53 | 7 tokens |
| 50 | 50 | 3.21 | 1.84 | 200/200 | 7.53 | 7 tokens |
| 100 | 100 | 2.29 | 2.57 | 200/200 | 7.53 | 7 tokens |
| 200 | 200 | 1.97 | 3.00 | 200/200 | 6.82 | 7 tokens |
| 400 | 226 | 1.96 | 3.01 | 200/200 | 6.74 | 7 tokens |

The results support the hypothesis on this corpus. Tokens per word fell by about 60% over the first 100 merges and then flattened. Training ran out of repeated pairs at 226 merges, because a templated corpus has few distinct word forms. Dollar amounts kept 6.74 tokens each. The first drop came from merging “ \$” into one token, and later drops from a few frequent digit pairs. BPE represented *Fernhill* without an unknown token, but as seven fragments (“ ”, “F”, “er”, “n”, “h”, “il”, “l”) that carry no learned meaning of their own.

**Guided-variation reference.** With one chunk per digit and 400 requested merges, training learns 112 merges. Held-out text uses 2.44 tokens per word, and amounts use 7.61 tokens each. Every amount now splits at digit boundaries, so \$1,250.5 and \$1,205.5 differ in exactly the two transposed digit tokens.

## Representation check

The notebook also compares bag-of-words with PPMI–SVD co-occurrence vectors (window 2) fit on the training sentences.

| Comparison | Bag-of-words cosine | Note |
|---|---:|---|
| “Revenue rose 4%.” vs “Sales increased 4%.” | 0.60 | Same meaning, different words |
| “Revenue rose 4%.” vs “Revenue fell 4%.” | 0.80 | Opposite direction, shared words |

| Word pair | $d=2$ | $d=8$ | $d=16$ |
|---|---:|---:|---:|
| revenue ~ sales | 0.957 | 0.985 | 0.957 |
| rose ~ increased | 0.998 | 0.997 | 0.996 |
| rose ~ fell | 0.999 | 0.999 | 0.984 |
| revenue ~ rose | 0.992 | 0.961 | 0.853 |
| revenue ~ million | 0.578 | 0.255 | 0.223 |

*Revenue* and *sales* never share a window, yet their vectors are close because they fill the same template slot. *Rose* and *fell* are just as close for the same reason. At low dimension, nearly every pair of content words looks similar. More dimensions separate metrics from verbs, but not directions from each other.

## Limitations

The corpus is a small set of fixed templates. Its alphabetic vocabulary is closed except for one injected name, so the alphabetic unknown-token rate measures that single shift. Real filings and transcripts contain tables, tickers, footnotes, and inconsistent formatting. The embedding similarities describe template slots in 400 sentences, and they change with the seed, window, and dimension. No result here is evidence about a production tokenizer or language model.

**Follow-up:** Measure tokens per numeric value with a production tokenizer on public earnings releases, then test whether fragmentation predicts numeric extraction errors in [Week 7](../curriculum.md). Hold the document set and prompt fixed, and stratify by value magnitude.
