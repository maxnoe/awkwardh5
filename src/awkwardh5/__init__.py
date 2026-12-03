try:
    from ._version import __version__
except ImportError:
    __version__ = "0+unknown"

from ._core import Dataset, Datatype, Field, File, Filter, Group, get_hdf5_version

__all__ = [
    "Dataset",
    "Datatype",
    "Field",
    "File",
    "Filter",
    "Group",
    "__version__",
    "get_hdf5_version",
]
