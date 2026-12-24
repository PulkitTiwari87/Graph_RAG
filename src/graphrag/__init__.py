"""GraphRAG: ingestion, knowledge-graph construction, hybrid retrieval and cited answers."""

from importlib import metadata

try:
    __version__ = metadata.version("graphrag")
except metadata.PackageNotFoundError:  # running from a checkout that is not installed
    __version__ = "0.0.0+local"

__all__ = ["__version__"]
