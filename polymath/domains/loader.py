"""Load + validate domain YAML files and their document corpora."""

from __future__ import annotations

from pathlib import Path

import yaml

from polymath.domains.schema import DomainConfig
from polymath.retrieval.types import Document

# Bundled sample configs live next to this module.
CONFIGS_DIR = Path(__file__).parent / "configs"

_CORPUS_EXTS = {".txt", ".md"}


def load_domain(path: str | Path) -> DomainConfig:
    """Read and validate a domain YAML file into a DomainConfig."""
    p = Path(path)
    if not p.exists():
        # Allow bare names: "logistics" -> bundled configs/logistics.yaml
        candidate = CONFIGS_DIR / f"{p.name}.yaml"
        if candidate.exists():
            p = candidate
        else:
            raise FileNotFoundError(f"Domain config not found: {path}")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    cfg = DomainConfig(**data)
    # Resolve a relative corpus_path against the config file's directory.
    if cfg.corpus_path and not Path(cfg.corpus_path).is_absolute():
        cfg.corpus_path = str((p.parent / cfg.corpus_path).resolve())
    return cfg


def list_domains(directory: str | Path | None = None) -> list[str]:
    """List available domain names (yaml stems) in a directory."""
    d = Path(directory) if directory else CONFIGS_DIR
    if not d.exists():
        return []
    return sorted(f.stem for f in d.glob("*.yaml"))


def load_corpus(path: str | Path) -> list[Document]:
    """Read every .txt/.md file under `path` into Documents."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Corpus path not found: {path}")
    files = (
        [p] if p.is_file() else [f for f in p.rglob("*") if f.suffix.lower() in _CORPUS_EXTS]
    )
    docs: list[Document] = []
    for f in sorted(files):
        text = f.read_text(encoding="utf-8").strip()
        if text:
            docs.append(Document(text=text, source=f.name, metadata={"path": str(f)}))
    return docs
