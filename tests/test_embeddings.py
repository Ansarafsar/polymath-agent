from polymath.retrieval.embeddings import MockEmbedder


def _cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_deterministic():
    e = MockEmbedder(dim=128)
    assert e.embed_one("freight cost reduction") == e.embed_one("freight cost reduction")


def test_normalized():
    e = MockEmbedder(dim=128)
    v = e.embed_one("warehouse lead time")
    assert abs(sum(x * x for x in v) ** 0.5 - 1.0) < 1e-9


def test_on_topic_more_similar_than_off_topic():
    e = MockEmbedder(dim=256)
    q = e.embed_one("how to reduce freight cost")
    on = e.embed_one("freight cost per shipment is lower with full truckload")
    off = e.embed_one("bananas ripen faster near other fruit")
    assert _cosine(q, on) > _cosine(q, off)


def test_empty_string_nonzero():
    e = MockEmbedder(dim=16)
    v = e.embed_one("")
    assert any(v)
