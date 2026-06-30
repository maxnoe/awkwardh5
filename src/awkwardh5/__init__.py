try:
    from ._version import __version__
except ImportError:
    __version__ = "0+unknown"

from ._core import (
    get_hdf5_version,
)


__all__ = [
    "__version__",
    "get_hdf5_version",
]
