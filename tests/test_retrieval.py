from polymath.retrieval.retriever import Retriever
from polymath.retrieval.types import Document


def test_ingest_and_retrieve_on_topic(settings):
    r = Retriever.from_settings(settings)
    docs = [
        Document(text="Full truckload freight lowers cost per unit at high volume. "
                      "LTL is cheaper for small shipments but slower.", source="freight.md"),
        Document(text="Bananas ripen faster when stored beside apples and other fruit.",
                 source="fruit.md"),
    ]
    n = r.ingest(docs, chunk_size=50, overlap=10)
    assert n >= 2

    hits = r.retrieve("how to lower freight cost per unit", top_k=1)
    assert hits
    assert hits[0].source == "freight.md"
    assert hits[0].score > 0


def test_retrieve_empty_store(settings):
    r = Retriever.from_settings(settings)
    assert r.retrieve("anything", top_k=3) == []


def test_count_reflects_ingest(settings):
    r = Retriever.from_settings(settings)
    r.ingest([Document(text="one two three four five six seven", source="a")], chunk_size=3, overlap=1)
    assert r.store.count() >= 2
