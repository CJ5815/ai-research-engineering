"""Transparent tokenizers and count-based text representations (Week 3).

The functions favor readability over speed. They are reference implementations
for small, hand-checkable corpora and for the later retrieval weeks.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

UNK = "<unk>"
BOS = "<s>"
EOS = "</s>"

# Words, or single punctuation characters. Digits count as word characters, so
# "1,250.5" becomes ["1", ",", "250", ".", "5"].
WORD_PATTERN = re.compile(r"\w+|[^\w\s]")

# Byte-level BPE pre-tokenization: an optional leading space joins a letter run,
# a digit run, or a punctuation run. Merges never cross these chunk boundaries.
CHUNK_PATTERN = re.compile(r" ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s+")


def word_tokenize(text: str, lowercase: bool = True) -> list[str]:
    """Split text into word and punctuation tokens.

    Lowercasing is a lossy normalization: the original casing cannot be
    recovered from the tokens.
    """
    if lowercase:
        text = text.lower()
    return WORD_PATTERN.findall(text)


@dataclass(frozen=True)
class Vocabulary:
    """A fixed token-to-ID mapping with an unknown-token fallback."""

    tokens: tuple[str, ...]
    index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("Vocabulary tokens must be unique")
        if UNK not in self.tokens:
            raise ValueError(f"Vocabulary must contain {UNK!r}")
        object.__setattr__(self, "index", {tok: i for i, tok in enumerate(self.tokens)})

    @classmethod
    def build(
        cls,
        corpus: Iterable[Sequence[str]],
        min_count: int = 1,
        specials: Sequence[str] = (UNK,),
    ) -> Vocabulary:
        """Build a vocabulary from tokenized sentences.

        Special tokens come first. The remaining tokens are sorted by descending
        count, then alphabetically, so the IDs are deterministic.
        """
        if min_count < 1:
            raise ValueError("min_count must be at least 1")
        counts = Counter(tok for sentence in corpus for tok in sentence)
        kept = sorted(
            (tok for tok, c in counts.items() if c >= min_count and tok not in specials),
            key=lambda tok: (-counts[tok], tok),
        )
        specials = tuple(specials) if UNK in specials else (UNK, *specials)
        return cls(tuple(specials) + tuple(kept))

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, tokens: Sequence[str]) -> list[int]:
        """Map tokens to IDs, sending unseen tokens to the unknown ID."""
        unk = self.index[UNK]
        return [self.index.get(tok, unk) for tok in tokens]

    def decode(self, ids: Sequence[int]) -> list[str]:
        """Map IDs back to tokens. Unknown tokens cannot be recovered."""
        return [self.tokens[i] for i in ids]


def bigram_counts(
    sentences: Iterable[Sequence[str]],
) -> tuple[Counter[tuple[str, str]], Counter[str]]:
    """Count adjacent pairs and their left contexts, with sentence markers.

    Each sentence ``w_1..w_m`` is padded to ``<s> w_1..w_m </s>``. The context
    counter records how often each token appears as the left element of a pair.
    """
    pairs: Counter[tuple[str, str]] = Counter()
    contexts: Counter[str] = Counter()
    for sentence in sentences:
        padded = [BOS, *sentence, EOS]
        for prev, word in zip(padded, padded[1:]):
            pairs[(prev, word)] += 1
            contexts[prev] += 1
    return pairs, contexts


def bigram_probability(
    pairs: Counter[tuple[str, str]],
    contexts: Counter[str],
    prev: str,
    word: str,
    vocab_size: int,
    k: float = 0.0,
) -> float:
    """Return the add-k estimate of P(word | prev).

    ``k = 0`` gives the maximum-likelihood estimate ``c(prev, word) / c(prev)``.
    ``vocab_size`` is the number of possible next tokens, including ``</s>``.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    if vocab_size < 1:
        raise ValueError("vocab_size must be positive")
    denominator = contexts[prev] + k * vocab_size
    if denominator == 0:
        raise ValueError(f"Context {prev!r} is unseen; use k > 0 to smooth")
    return (pairs[(prev, word)] + k) / denominator


def merge_pair(ids: Sequence[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace each non-overlapping occurrence of ``pair``, scanning left to right."""
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def count_pairs(sequences: Iterable[tuple[Sequence[int], int]]) -> Counter[tuple[int, int]]:
    """Count adjacent ID pairs, weighting each sequence by its frequency."""
    counts: Counter[tuple[int, int]] = Counter()
    for ids, weight in sequences:
        for pair in zip(ids, ids[1:]):
            counts[pair] += weight
    return counts


def chunk_text(text: str) -> list[str]:
    """Split text into BPE pre-tokenization chunks. Joining them restores the text."""
    return CHUNK_PATTERN.findall(text)


@dataclass(frozen=True)
class BPETokenizer:
    """Byte-level byte-pair encoding.

    IDs 0-255 are raw bytes. Merge ``i`` creates ID ``256 + i``. Any string can
    be encoded without an unknown token, and decoding restores it exactly.
    """

    merges: tuple[tuple[int, int], ...]
    _bytes: tuple[bytes, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        table = [bytes([b]) for b in range(256)]
        for i, (left, right) in enumerate(self.merges):
            if left >= 256 + i or right >= 256 + i:
                raise ValueError(f"Merge {i} refers to an ID that does not exist yet")
            table.append(table[left] + table[right])
        object.__setattr__(self, "_bytes", tuple(table))

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    def token_bytes(self, token_id: int) -> bytes:
        """Return the byte string that one token ID stands for."""
        return self._bytes[token_id]

    def encode_chunk(self, chunk: str) -> list[int]:
        """Encode one chunk by applying the merges in training order."""
        ids = list(chunk.encode("utf-8"))
        for i, pair in enumerate(self.merges):
            if len(ids) < 2:
                break
            ids = merge_pair(ids, pair, 256 + i)
        return ids

    def encode(self, text: str) -> list[int]:
        """Encode text chunk by chunk, matching how the merges were learned."""
        return [tok for chunk in chunk_text(text) for tok in self.encode_chunk(chunk)]

    def decode(self, ids: Sequence[int]) -> str:
        """Concatenate token bytes and decode them as UTF-8."""
        return b"".join(self._bytes[i] for i in ids).decode("utf-8")


def train_bpe(texts: Iterable[str], num_merges: int) -> BPETokenizer:
    """Learn byte-level BPE merges from text.

    Each step merges the most frequent adjacent pair within chunks. Ties go to
    the numerically smallest pair, so training is deterministic. Training stops
    early if no pair occurs at least twice.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")
    chunk_counts = Counter(chunk for text in texts for chunk in chunk_text(text))
    sequences = [(list(chunk.encode("utf-8")), n) for chunk, n in chunk_counts.items()]
    merges: list[tuple[int, int]] = []
    for step in range(num_merges):
        counts = count_pairs(sequences)
        if not counts:
            break
        best = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
        if counts[best] < 2:
            break
        new_id = 256 + step
        sequences = [(merge_pair(ids, best, new_id), n) for ids, n in sequences]
        merges.append(best)
    return BPETokenizer(tuple(merges))


def bag_of_words(docs: Sequence[Sequence[str]], vocab: Vocabulary) -> Array:
    """Return a ``(n_docs, |V|)`` count matrix. Word order is discarded."""
    matrix = np.zeros((len(docs), len(vocab)))
    for row, doc in enumerate(docs):
        for token_id in vocab.encode(doc):
            matrix[row, token_id] += 1.0
    return matrix


def cooccurrence_matrix(
    sentences: Iterable[Sequence[str]], vocab: Vocabulary, window: int = 2
) -> Array:
    """Count symmetric co-occurrences within ``window`` positions. Shape ``(|V|, |V|)``."""
    if window < 1:
        raise ValueError("window must be at least 1")
    counts = np.zeros((len(vocab), len(vocab)))
    for sentence in sentences:
        ids = vocab.encode(sentence)
        for i, center in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    counts[center, ids[j]] += 1.0
    return counts


def ppmi(counts: Array) -> Array:
    """Positive pointwise mutual information, ``max(0, log(C_ij N / (C_i C_j)))``.

    Zero counts map to zero instead of ``-inf``.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 2 or np.any(counts < 0):
        raise ValueError("counts must be a non-negative matrix")
    total = counts.sum()
    if total == 0:
        return np.zeros_like(counts)
    row = counts.sum(axis=1, keepdims=True)
    col = counts.sum(axis=0, keepdims=True)
    expected = row @ col / total
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(counts / expected)
    return np.where(counts > 0, np.maximum(pmi, 0.0), 0.0)


def svd_embeddings(matrix: Array, dim: int) -> Array:
    """Return rank-``dim`` word vectors ``U_k diag(sqrt(s_k))`` with shape ``(|V|, dim)``."""
    if not 1 <= dim <= min(matrix.shape):
        raise ValueError("dim must be between 1 and the smaller matrix dimension")
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    return u[:, :dim] * np.sqrt(s[:dim])


def cosine_similarity(a: Array, b: Array) -> float:
    """Cosine of the angle between two vectors. Raises on a zero vector."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    norms = np.linalg.norm(a) * np.linalg.norm(b)
    if norms == 0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    return float(a @ b / norms)
