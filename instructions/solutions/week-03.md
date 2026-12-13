# Week 3 · Answer key

## Conceptual answers

- **Q1: A.** The 256 byte values cover every UTF-8 string before any merge is learned. Merges only add longer tokens. B confuses compression with coverage: a corpus of any size can miss a new name. C describes chunking, which limits where merges occur. D is lossy normalization and has nothing to do with coverage.
- **Q2: B.** $(1+0.5)/(2+0.5\cdot5)=1.5/4.5=1/3$. A is the unsmoothed maximum-likelihood estimate. C adds $|V|$ to the denominator without multiplying it by $k$: $1.5/7$. D is the add-one result $(1+1)/(2+5)$.
- **Q3: B.** Buffered fancy-index assignment evaluates `grad[ids] + G` and then writes each target row once, so the last write for row 7 wins. The correct gradient $X^\top G$ sums the three rows, as `np.add.at` does. A is the intended result, not what this code produces. C does not happen because repeated indices are legal. D would also require a division the code does not perform.
- **Q4.** Encoding maps “US” and “us” to the same token, so decoding cannot know which to emit. Financial text uses case to separate a country from a pronoun, the IT sector from the pronoun *it*, and tickers from ordinary words. Full credit names the lost case information and gives an example where it changes meaning.
- **Q5.** PPMI–SVD vectors summarize each word’s context counts. Words that fill the same slot, such as metric names before a verb, have similar context rows and therefore nearby vectors, whether or not they appear together. *Rose* and *fell* occur in the same templates with the same neighbors, so their context rows nearly coincide. Distributional similarity measures substitutability, not agreement in meaning.

## Mathematics

1. **M1.** Counts: $c(\langle s\rangle)=4$, $c(\text{margin})=3$, $c(\text{sales})=1$, $c(\text{rose})=3$, $c(\text{fell})=1$. Pair counts: $(\langle s\rangle,\text{margin})=3$, $(\langle s\rangle,\text{sales})=1$, $(\text{margin},\text{rose})=2$, $(\text{margin},\text{fell})=1$, $(\text{sales},\text{rose})=1$, $(\text{rose},\langle/s\rangle)=3$, $(\text{fell},\langle/s\rangle)=1$.
    - Maximum likelihood: *margin rose* $=\tfrac34\cdot\tfrac23\cdot\tfrac33=\tfrac12$. *Sales fell* $=\tfrac14\cdot\tfrac01\cdot\tfrac11=0$.
    - Add-one with $|V|=5$: *margin rose* $=\tfrac{4}{9}\cdot\tfrac{3}{8}\cdot\tfrac{4}{8}=\tfrac1{12}\approx0.083$. *Sales fell* $=\tfrac29\cdot\tfrac16\cdot\tfrac26=\tfrac1{81}\approx0.012$.
    - Smoothing assigns pseudo-counts to every next token, including ones never observed after a context. With tiny counts and five outcomes, that moved mass is large, so each observed transition loses probability. Check: each smoothed conditional still sums to one, for example $\tfrac{1+1+3+2+1}{3+5}=1$ for the context *margin*.
2. **M2.** Start: $4\cdot4+5\cdot3+5\cdot2=41$ tokens.
    1. *e l* and *l l* both occur $4+3+2=9$ times. `e`=101 is smaller than `l`=108, so merge *el*. Tokens: 32.
    2. *el l* occurs 9 times. Merge *ell*. Tokens: 23.
    3. *s ell* occurs $4+3=7$ times. Merge *sell*. Tokens: $4+6+6=16$.

    *Spells* becomes s·p·e·l·l·s, then s·p·el·l·s, then s·p·ell·s. The third merge needs *s* directly before *ell*, but *p* sits between them, so the result is 4 tokens: s, p, ell, s. *Sellers* becomes sell·e·r·s, also 4 tokens. Merges apply in training order to adjacent pairs, not as a dictionary of substrings.
3. **M3.** Row sums are $(4,6,2)$ and $N=12$. $\operatorname{PPMI}_{12}=\log\frac{4\cdot12}{4\cdot6}=\log2\approx0.693$. $\operatorname{PPMI}_{23}=\log\frac{2\cdot12}{6\cdot2}=\log2$. By symmetry $\operatorname{PPMI}_{21}=\operatorname{PPMI}_{32}=\log2$. Every zero count maps to zero. Rows 1 and 3 are both $(0,\log2,0)$, so their cosine similarity is exactly 1, although the two words never co-occur. They share their only neighbor.

## Coding acceptance

- **C1.** Build the next-token outcome set from the training tokens, plus $\langle/s\rangle$ and $\langle unk\rangle$. With the notebook’s data that gives $|V|=310$. Map held-out tokens outside the training vocabulary to $\langle unk\rangle$ before scoring. The reference implementation gives average negative log-likelihoods of 2.037 ($k=0.01$), 2.123 ($k=0.1$), and 2.836 ($k=1$) nats per token, measured over all predictions including $\langle/s\rangle$. At $k=0$ any unseen pair, such as a new digit run after the dollar sign, gets probability zero and the loss is infinite. A fair report picks $k$ on a validation block and notes that tuning on held-out data overstates performance. Accept small differences if the outcome set or the $\langle unk\rangle$ handling is stated. Require a normalization assertion for at least every context that appears in the held-out data.
- **C2.** Replace ` ?\d+` with `\d` in the chunk pattern. Reference values: 112 learned merges, 2.44 held-out tokens per word, 7.61 tokens per amount, and 200/200 round trips. Digit splitting lengthens sequences (2.44 against 1.96 tokens per word, 7.61 against 6.74 per amount) but makes number boundaries consistent: \$1,250.5 and \$1,205.5 now differ in exactly the two transposed digit tokens. Full credit states the trade-off between sequence length and a consistent digit representation.

## Research and executive responses

- **R1.** Independent variable: tokens per numeric value under the evaluated model’s own tokenizer, binned. Controls: the same documents, prompt, schema, decoding settings, and model version. Stratify by value magnitude, decimal places, and formatting (commas, units, parentheses for negatives). Outcome: exact-match accuracy of extracted values against a hand-verified key, with confidence intervals. Sample: public earnings releases from a fixed period, with documents assigned to development and test sets before any prompt tuning. A key confounder is that larger or more precise numbers both fragment more and are intrinsically harder to copy. Full credit requires a stated control for that confounder and a frozen test set.
- **E1.** “LLMs read and bill in tokens, which are word pieces, not words or pages. Plain prose averages a bit more than one token per word, but numbers, tickers, and tables split into many short pieces, so a page of financials can cost several times a page of commentary. The context limit is also counted in tokens, so a long filing may not fit in one pass, and the system must choose what to include. Before committing to a workflow, measure token counts on our own documents.” Full credit names tokens as the unit for both cost and limits and explains why numbers cost more.
