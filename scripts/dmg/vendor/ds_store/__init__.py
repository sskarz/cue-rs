# Vendored from the `ds_store` PyPI package, version 1.3.4 (MIT; see LICENSE).
# Local change: static __version__ (no importlib.metadata lookup) for vendoring.

from .store import DSStore, DSStoreEntry

__version__ = "1.3.4"

__all__ = ["DSStore", "DSStoreEntry", "__version__"]
