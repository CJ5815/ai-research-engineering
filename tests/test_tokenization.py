import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from ai_research.tokenization import (
    UNK,
    BPETokenizer,
    Vocabulary,
    bag_of_words,
    bigram_counts,
    bigram_probability,
    chunk_text,
    cooccurrence_matrix,
    cosine_similarity,
    merge_pair,
    ppmi,
    svd_embeddings,
    train_bpe,
    word_tokenize,
)


def test_word_tokenize_splits_numbers_and_punctuation():
    assert word_tokenize("Revenue rose 4.2%.") == ["revenue", "rose", "4", ".", "2", "%", "."]


def test_vocabulary_is_deterministic_and_maps_unseen_to_unk():
    vocab = Vocabulary.build([["b", "a", "b"], ["c", "a", "b"]])
    assert vocab.tokens == (UNK, "b", "a", "c")
    assert vocab.encode(["a", "zzz"]) == [2, 0]
    assert vocab.decode(vocab.encode(["a", "zzz"])) == ["a", UNK]


def test_bigram_mle_and_add_one_match_hand_counts():
    sentences = [["revenue", "rose"], ["sales", "rose"], ["revenue", "fell"]]
    pairs, contexts = bigram_counts(sentences)
    assert contexts["<s>"] == 3
    assert bigram_probability(pairs, contexts, "revenue", "rose", vocab_size=5) == pytest.approx(0.5)
    # Vocabulary of next tokens: revenue, sales, rose, fell, </s>.
    assert bigram_probability(pairs, contexts, "revenue", "sales", 5, k=1.0) == pytest.approx(1 / 7)
    with pytest.raises(ValueError):
        bigram_probability(pairs, contexts, "margin", "rose", 5)


def test_bigram_probabilities_sum_to_one_over_next_tokens():
    sentences = [["a", "b"], ["a", "a", "c"]]
    pairs, contexts = bigram_counts(sentences)
    next_tokens = ["a", "b", "c", "</s>"]
    for k in (0.0, 0.5):
        total = sum(bigram_probability(pairs, contexts, "a", w, len(next_tokens), k) for w in next_tokens)
        assert total == pytest.approx(1.0)


def test_merge_pair_is_left_to_right_and_non_overlapping():
    assert merge_pair([1, 1, 1], (1, 1), 9) == [9, 1]
    assert merge_pair([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]


def test_bpe_hand_trace():
    # Chunk counts {"rate": 4, "rates": 2, "ratio": 3}. Ties go to the smaller pair.
    texts = ["rate"] * 4 + ["rates"] * 2 + ["ratio"] * 3
    tok = train_bpe(texts, num_merges=3)
    assert [tok.token_bytes(256 + i) for i in range(3)] == [b"at", b"rat", b"rate"]
    assert [tok.token_bytes(i) for i in tok.encode("rated")] == [b"rate", b"d"]


def test_bpe_round_trip_on_unseen_unicode_and_numbers():
    tok = train_bpe(["Revenue rose 4.2% to $1,250.5 million."] * 3, num_merges=40)
    for text in ["Net income fell 12.75%  in Q3 2025.\n", "Café — €3,4 Mrd.", ""]:
        assert tok.decode(tok.encode(text)) == text
    assert "".join(chunk_text("a  b, 1,2")) == "a  b, 1,2"


def test_bpe_rejects_merges_that_reference_future_ids():
    with pytest.raises(ValueError):
        BPETokenizer(((256, 97),))


def test_training_stops_when_no_pair_repeats():
    assert train_bpe(["abc"], num_merges=10).merges == ()


def test_bag_of_words_and_cooccurrence_counts():
    vocab = Vocabulary.build([["a", "b", "c"]])
    bow = bag_of_words([["a", "a", "z"]], vocab)
    np.testing.assert_array_equal(bow, [[1.0, 2.0, 0.0, 0.0]])
    co = cooccurrence_matrix([["a", "b", "c"]], vocab, window=1)
    np.testing.assert_array_equal(co, co.T)
    assert co[vocab.index["a"], vocab.index["c"]] == 0.0
    assert co[vocab.index["a"], vocab.index["b"]] == 1.0


def test_ppmi_is_non_negative_and_finite():
    counts = np.array([[0.0, 2.0, 1.0], [2.0, 0.0, 0.0], [1.0, 0.0, 4.0]])
    values = ppmi(counts)
    assert np.all(np.isfinite(values)) and np.all(values >= 0)
    assert values[0, 0] == 0.0


def test_svd_embeddings_reconstruct_symmetric_psd_matrix():
    m = np.array([[2.0, 1.0], [1.0, 2.0]])
    e = svd_embeddings(m, dim=2)
    np.testing.assert_allclose(e @ e.T, m, atol=1e-12)


def test_cosine_similarity_bounds_and_zero_vector():
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 2.0])) == pytest.approx(0.0)
    assert cosine_similarity(np.array([1.0, 1.0]), np.array([2.0, 2.0])) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cosine_similarity(np.zeros(2), np.ones(2))
