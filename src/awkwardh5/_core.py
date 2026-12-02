import os
from collections.abc import KeysView, Mapping, ValuesView

from . import _native
from ._native import Datatype as Datatype
from ._native import Field as Field
from ._native import get_hdf5_version as get_hdf5_version


class _AttributeKeysView(KeysView):
    def __repr__(self):
        return f"dict_keys({list(iter(self))!r})"


class _AttributeValuesView(ValuesView):
    def __repr__(self):
        values = ", ".join(self._mapping._value_repr(name) for name in self._mapping)
        return f"dict_values([{values}])"


class _Attributes(Mapping):
    def __init__(self, node):
        self._node = node

    def __getitem__(self, name):
        return self._node.read_attribute(str.encode(name, "utf-8", "surrogateescape"))

    def __iter__(self):
        return iter(self._node.attribute_names())

    def __len__(self):
        return len(self._node.attribute_names())

    def __contains__(self, name):
        return name in self._node.attribute_names()

    def keys(self):
        return _AttributeKeysView(self)

    def values(self):
        return _AttributeValuesView(self)

    def __repr__(self):
        pairs = ", ".join(f"{name!r}: {self._value_repr(name)}" for name in self)
        return "{" + pairs + "}"

    def _value_repr(self, name):
        try:
            value = self[name]
        except NotImplementedError:
            return "<unsupported HDF5 attribute>"
        return repr(value)


class _Object:
    def __init__(self, node):
        self._node = node

    def __repr__(self):
        return f"<{type(self).__name__} name={self.name!r}>"

    @property
    def name(self):
        """Absolute HDF5 path to this object."""
        return self._node.name

    @property
    def attrs(self):
        """Read-only mapping of HDF5 attributes."""
        return _Attributes(self._node)


class Dataset(_Object):
    """A read-only HDF5 dataset."""

    @property
    def dtype(self):
        """The HDF5 datatype describing the dataset's elements."""
        return self._node.dtype

    @property
    def shape(self):
        """Dataspace dimensions, or None for a null dataspace."""
        return self._node.shape

    def read(self):
        """Read the whole dataset into an Awkward Array.

        A scalar dataspace gives a one-element array. A null dataspace gives None.
        Unsupported datatypes raise NotImplementedError.
        """
        return self._node.read()


class Group(_Object):
    """An HDF5 group containing named objects."""

    def keys(self):
        """List the immediate hard-linked children in name order."""
        return self._node.keys()

    def values(self):
        """List the immediate child groups and datasets in name order."""
        return list(self)

    def items(self):
        """List (name, child) pairs for the immediate children in name order."""
        return [(name, self[name]) for name in self.keys()]

    def __iter__(self):
        """Yield the immediate child groups and datasets in name order."""
        for name in self.keys():
            yield self[name]

    def __getitem__(self, path):
        node = self._node.at(str.encode(path, "utf-8", "surrogateescape"))
        if isinstance(node, _native._Group):
            return Group(node)
        return Dataset(node)

    def walk(self):
        """Yield this group and its descendants in depth-first order."""
        active = set()
        stack = [(None, iter((self,)))]
        while stack:
            identity, children = stack[-1]
            node = next(children, None)
            if node is None:
                active.discard(identity)
                stack.pop()
                continue

            yield node
            if isinstance(node, Group):
                identity = node._node.identity()
                if identity not in active:
                    active.add(identity)
                    stack.append((identity, iter(node)))


class File:
    """An HDF5 file opened for read-only exploration."""

    def __init__(self, path):
        path = os.fspath(path)
        try:
            self._file = _native._File(os.fsencode(path))
        except RuntimeError as error:
            raise OSError(f"{error}: {path!r}") from error
        self._path = os.fsdecode(path)

    def __repr__(self):
        return f"<{type(self).__name__} path={self._path!r} mode='r'>"

    def __enter__(self):
        if not self._file:
            raise ValueError("HDF5 file is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        """Close the file handle."""
        self._file.close()

    @property
    def root(self):
        """The root group."""
        return Group(self._file.root)

    @property
    def attrs(self):
        """Read-only mapping of root-group attributes."""
        return self.root.attrs

    def keys(self):
        """List the immediate hard-linked children of the root group."""
        return self.root.keys()

    def __getitem__(self, path):
        return self.root[path]

    def walk(self):
        """Yield the root group and its descendants in depth-first order."""
        return self.root.walk()
