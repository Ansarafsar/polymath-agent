from polymath.domains.loader import list_domains, load_corpus, load_domain


def test_list_domains_includes_samples():
    names = list_domains()
    assert {"logistics", "hr", "finance"} <= set(names)


def test_load_domain_by_bare_name():
    cfg = load_domain("logistics")
    assert cfg.name == "logistics"
    assert cfg.retrieval.top_k == 5
    assert cfg.prompts.persona
    assert cfg.corpus_path  # resolved to absolute


def test_corpus_resolves_and_loads():
    cfg = load_domain("finance")
    docs = load_corpus(cfg.corpus_path)
    assert docs
    assert all(d.text for d in docs)


def test_missing_domain_raises():
    import pytest

    with pytest.raises(FileNotFoundError):
        load_domain("nonexistent-domain-xyz")


def test_defaults_applied_minimal_config(tmp_path):
    f = tmp_path / "min.yaml"
    f.write_text("name: tiny\n", encoding="utf-8")
    cfg = load_domain(f)
    assert cfg.name == "tiny"
    assert cfg.retrieval.top_k == 5  # default
    assert "{title}" in cfg.report_template
