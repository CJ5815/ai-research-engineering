# Week 3 assessment · Tokenization and text representations

Use the notation from the [lesson](../weeks/week-03.md). A separate answer key is in the repository at `instructions/solutions/week-03.md`.

## Required work · 60 minutes

Complete **Q1** and **Q3** (10 minutes), **M2** (15 minutes), **C1** (25 minutes), and **E1** (10 minutes). The other questions are additional practice.

## Conceptual questions

1. **Q1 · Multiple choice.** Why does a byte-level BPE tokenizer never need an unknown token? A. Its base vocabulary contains all 256 byte values · B. Its merges are learned from a very large corpus · C. Pre-tokenization splits text on whitespace · D. It lowercases text before encoding.
2. **Q2 · Multiple choice.** A context has $c(\text{revenue})=2$ and $c(\text{revenue},\text{rose})=1$, with $|V|=5$ possible next tokens. What is the add-$k$ estimate of $P(\text{rose}\mid\text{revenue})$ for $k=0.5$? A. $1/2$ · B. $1/3$ · C. $3/14$ · D. $2/7$.
3. **Q3 · Multiple choice.** An embedding-gradient implementation uses `grad[ids] += G`, and token 7 appears three times in a batch. What does row 7 of `grad` receive? A. The sum of the three corresponding rows of `G` · B. Only one of the three rows · C. Nothing, because NumPy raises an `IndexError` · D. The mean of the three rows.
4. **Q4 · Short answer.** Explain why lowercasing before tokenization breaks $\operatorname{decode}(\operatorname{encode}(s))=s$. Give one example from financial text where the lost information changes the meaning.
5. **Q5 · Short answer.** Explain how two words can have high cosine similarity in PPMI–SVD embeddings without ever appearing in the same window. Why does the same mechanism make *rose* and *fell* similar?

## Mathematics problems

1. **M1 · Score two sentences.** The training sentences are *margin rose*, *margin fell*, *sales rose*, and *margin rose*. The possible next tokens are margin, sales, rose, fell, and $\langle/s\rangle$. Compute the maximum-likelihood and add-one probabilities of the full sentences *margin rose* and *sales fell*, including both sentence markers. Explain why smoothing lowers the probability of the first sentence.
2. **M2 · Trace BPE.** The chunk counts are {sell: 4, sells: 3, spell: 2}. Break ties toward the smaller pair of byte values. Give the first three merges with their counts, and the total token count before and after them. Then encode the unseen chunks *spells* and *sellers*. Explain why *spells* does not contain the token *sell*.
3. **M3 · Compute PPMI.** A symmetric co-occurrence matrix over three words is $C=\begin{bmatrix}0&4&0\\4&0&2\\0&2&0\end{bmatrix}$. Compute every PPMI entry. Then compute the cosine similarity between the PPMI rows of words 1 and 3, which never co-occur.

## Coding exercises

1. **C1 · Smoothed held-out likelihood.** Using the notebook’s training and held-out word tokens, fit a bigram model with add-$k$ smoothing. Map held-out tokens outside the training vocabulary to $\langle unk\rangle$, and count $\langle unk\rangle$ and $\langle/s\rangle$ among the possible next tokens. Report the held-out average negative log-likelihood per token for $k\in\{0.01,0.1,1\}$. Show that $k=0$ fails, and assert that every conditional distribution you use sums to one.
2. **C2 · Digit-level chunks.** Change the pre-tokenization so that each digit is its own chunk. Retrain with 400 requested merges and report learned merges, held-out tokens per word, tokens per dollar amount, and the round-trip rate. Compare the token sequences for \$1,250.5 and \$1,205.5 under both tokenizers.

## Research and executive communication

- **R1.** Design an experiment to test whether numeric fragmentation predicts a language model’s extraction errors on earnings-release sentences. Specify the independent variable, controls, the outcome metric, the sample, and one confounder.
- **E1.** In 100 words or fewer, explain to a portfolio manager why the cost and context limit of reading a filing with an LLM depend on tokens rather than words or pages, and why tables of numbers cost more.
