"""Domain config system — swap research domain via one YAML file."""

from polymath.domains.loader import list_domains, load_corpus, load_domain
from polymath.domains.schema import DomainConfig

__all__ = ["DomainConfig", "list_domains", "load_corpus", "load_domain"]
