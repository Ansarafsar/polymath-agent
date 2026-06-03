import pytest

from polymath.retrieval.chunking import chunk_text


def test_short_text_one_chunk():
    assert chunk_text("a b c", chunk_size=200) == ["a b c"]


def test_empty_text():
    assert chunk_text("   ", chunk_size=10, overlap=2) == []


def test_overlap_and_coverage():
    words = " ".join(str(i) for i in range(100))
    chunks = chunk_text(words, chunk_size=30, overlap=10)
    assert len(chunks) > 1
    # First word present in chunk 0, last word present in final chunk.
    assert chunks[0].split()[0] == "0"
    assert chunks[-1].split()[-1] == "99"
    # Consecutive chunks share overlap words.
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]


def test_invalid_params():
    with pytest.raises(ValueError):
        chunk_text("x y z", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("x y z", chunk_size=10, overlap=10)
