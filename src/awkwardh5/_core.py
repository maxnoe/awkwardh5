import operator
import os
from collections.abc import KeysView, Mapping, Sequence, ValuesView
from math import prod
from numbers import Integral

from numpy import asarray, bool_, ndarray
from numpy.ma import is_masked

from . import _native
from ._native import Datatype as Datatype
from ._native import Field as Field
from ._native import Filter as Filter
from ._native import get_hdf5_version as get_hdf5_version

# HDF5 registered filter IDs are stable even when the codec is unavailable.
_DEFLATE = 1
_SHUFFLE = 2
_FLETCHER32 = 3
_SZIP = 4
_SCALEOFFSET = 6
_COMPRESSION_NAMES = {_DEFLATE: "gzip", _SZIP: "szip", 32000: "lzf"}
_SZIP_EC = 4
_SZIP_NN = 32


def _hdf5_os_error(error, name):
    operation, newline, stack = str(error).partition("\n")
    return OSError(f"{operation}: {name!r}{newline}{stack}")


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

    def __setitem__(self, name, value):
        encoded = str.encode(name, "utf-8", "surrogateescape")
        if not encoded or b"\0" in encoded:
            raise ValueError("Attribute names must be nonempty and cannot contain NUL")
        values = _attribute_array(value)
        try:
            _write_attribute(self._node, encoded, values)
        except RuntimeError as error:
            raise _hdf5_os_error(error, name) from None

    def __iter__(self):
        return iter(self._node.attribute_names())

    def __len__(self):
        return self._node.attribute_count()

    def __contains__(self, name):
        if not isinstance(name, str):
            return False
        try:
            encoded = str.encode(name, "utf-8", "surrogateescape")
        except UnicodeEncodeError:
            return False
        return self._node.attribute_exists(encoded)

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
        """HDF5 attributes, with assignment available on writable files."""
        return _Attributes(self._node)

    @property
    def filters(self):
        """HDF5 filters in pipeline order."""
        return self._node.filters

    @property
    def tracks_attribute_creation_order(self):
        """Whether the object tracks attribute creation order."""
        return self._node.tracks_attribute_creation_order


def _normalize_selection(selection, shape):
    indices = selection if isinstance(selection, tuple) else (selection,)
    ellipses = sum(index is Ellipsis for index in indices)
    if ellipses > 1:
        raise ValueError("only one ellipsis is allowed in a dataset selection")
    implicit_axes = len(shape) - (len(indices) - ellipses)
    if implicit_axes < 0:
        raise IndexError("too many indices for dataset")
    if ellipses:
        position = next(i for i, index in enumerate(indices) if index is Ellipsis)
        indices = indices[:position] + (slice(None),) * implicit_axes + indices[position + 1 :]
    else:
        indices += (slice(None),) * implicit_axes

    axes = []
    for axis, (index, extent) in enumerate(zip(indices, shape, strict=True)):
        if isinstance(index, slice):
            start, stop, step = index.indices(extent)
            if step < 0:
                raise ValueError("dataset slice steps must be positive")
            count = max(0, (stop - start + step - 1) // step)
            axes.append((start, step if count > 1 else 1, count, True))
            continue
        if isinstance(index, (bool, bool_)):
            raise TypeError("boolean dataset selectors are unsupported")
        try:
            position = operator.index(index)
        except TypeError as error:
            raise TypeError("dataset selectors must be integers, slices, or ellipsis") from error
        if position < 0:
            position += extent
        if not 0 <= position < extent:
            raise IndexError(f"dataset index is out of bounds for axis {axis} of size {extent}")
        axes.append((position, 1, 1, False))
    return axes


def _encode_fields(fields):
    if isinstance(fields, str):
        names = (fields,)
    elif isinstance(fields, Sequence) and not isinstance(fields, (bytes, bytearray)):
        names = tuple(fields)
    else:
        raise TypeError("fields must be a field name or a sequence of field names")
    if not names:
        raise ValueError("fields must contain at least one name")
    if not all(isinstance(name, str) for name in names):
        raise TypeError("field names must be strings")
    encoded = [str.encode(name, "utf-8", "surrogateescape") for name in names]
    if len(set(encoded)) != len(encoded):
        raise ValueError("field names must be unique")
    return encoded


def _has_masked_values(data):
    if isinstance(data, (list, tuple)):
        return any(_has_masked_values(value) for value in data)
    return is_masked(data)


def _validate_attribute_input(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            _validate_attribute_input(item)
    elif is_masked(value):
        raise TypeError("Attribute data must not contain masked values")
    elif isinstance(value, (bool, bool_)) or (
        isinstance(value, ndarray) and value.dtype.kind == "b"
    ):
        raise TypeError("Boolean attribute values are unsupported")
    elif (isinstance(value, str) and "\0" in value) or (
        isinstance(value, bytes) and b"\0" in value
    ):
        raise ValueError("Attribute strings cannot contain NUL")


def _attribute_array(value):
    _validate_attribute_input(value)
    values = asarray(value, order="C")
    if not isinstance(value, (list, tuple)) or not values.size:
        return values

    kind = values.dtype.kind
    if kind in ("S", "U", "f"):
        original = asarray(value, dtype=object)
        if kind in ("S", "U"):
            if any(not isinstance(item, (str, bytes)) for item in original.flat):
                raise TypeError("String attributes require string or bytes values")
        elif all(isinstance(item, Integral) for item in original.flat):
            # NumPy may infer float64 for an integer sequence spanning the signed boundary.
            minimum = min(map(int, original.flat))
            maximum = max(map(int, original.flat))
            if 0 <= minimum and maximum < 2**64:
                return asarray(value, dtype="u8", order="C")
            if -(2**63) <= minimum and maximum < 2**63:
                return asarray(value, dtype="i8", order="C")
            raise OverflowError("Attribute integers do not fit a single 64-bit integer datatype")
    return values


def _write_attribute(node, name, values):
    kind = values.dtype.kind
    metadata = values.dtype.metadata or {}
    if kind in ("U", "T"):
        encoded = [str.encode(item, "utf-8", "surrogateescape") for item in values.flat]
        node.write_vlen_attribute(name, values.shape, encoded, True)
        return
    if kind != "O":
        node.write_array_attribute(name, values, metadata.get("h5py_encoding") == "utf-8")
        return

    items = list(values.flat)
    vlen = metadata.get("vlen")
    if vlen is str or vlen is bytes:
        utf8 = vlen is str
        encoding = "utf-8" if utf8 else "ascii"
        encoded = []
        for item in items:
            if isinstance(item, str):
                item = str.encode(item, encoding, "surrogateescape")
            if not isinstance(item, bytes):
                raise TypeError("String attributes require string or bytes values")
            encoded.append(item)
        node.write_vlen_attribute(name, values.shape, encoded, utf8)
    elif items and all(isinstance(item, str) for item in items):
        encoded = [str.encode(item, "utf-8", "surrogateescape") for item in items]
        node.write_vlen_attribute(name, values.shape, encoded, True)
    elif items and all(isinstance(item, bytes) for item in items):
        for item in items:
            _validate_attribute_input(item)
        width = max(1, max(map(len, items)))
        node.write_array_attribute(name, asarray(values, dtype=f"S{width}", order="C"), False)
    else:
        raise TypeError("Object-dtype attributes require homogeneous string or bytes values")


class Dataset(_Object):
    """An HDF5 dataset with readable data and attributes."""

    @property
    def layout(self):
        """HDF5 storage layout for the dataset."""
        return self._node.layout

    @property
    def chunks(self):
        """Chunk dimensions, or None for a non-chunked dataset."""
        return self._node.chunks

    @property
    def maxshape(self):
        """Maximum dataspace dimensions, with None for each unlimited dimension."""
        return self._node.maxshape

    @property
    def storage_size(self):
        """Number of bytes allocated to the dataset's raw data."""
        return self._node.storage_size

    @property
    def ndim(self):
        """Number of dataspace axes (zero for scalar and null dataspaces)."""
        return len(self.shape or ())

    @property
    def size(self):
        """Number of dataspace elements, or None for a null dataspace."""
        shape = self.shape
        return None if shape is None else prod(shape)

    def _compression_filter(self):
        return next((f for f in self.filters if f.id in _COMPRESSION_NAMES), None)

    @property
    def compression(self):
        """First recognized compression codec in pipeline order, or None."""
        codec = self._compression_filter()
        return None if codec is None else _COMPRESSION_NAMES[codec.id]

    @property
    def compression_opts(self):
        """Gzip level or SZIP (coding, pixels per block), when configured."""
        codec = self._compression_filter()
        if codec is not None:
            if codec.id == _DEFLATE and codec.options:
                return codec.options[0]
            if codec.id == _SZIP and len(codec.options) >= 2:
                mask, pixels = codec.options[:2]
                if mask & _SZIP_EC:
                    return ("ec", pixels)
                if mask & _SZIP_NN:
                    return ("nn", pixels)
        return None

    @property
    def shuffle(self):
        """Whether the pipeline includes the HDF5 byte shuffle filter."""
        return any(f.id == _SHUFFLE for f in self.filters)

    @property
    def fletcher32(self):
        """Whether the pipeline includes the Fletcher32 checksum filter."""
        return any(f.id == _FLETCHER32 for f in self.filters)

    @property
    def scaleoffset(self):
        """Scale-offset factor, or None when absent."""
        for f in self.filters:
            if f.id == _SCALEOFFSET and len(f.options) >= 2:
                return f.options[1]
        return None

    @property
    def dtype(self):
        """The HDF5 datatype describing the dataset's elements."""
        return self._node.dtype

    @property
    def shape(self):
        """Dataspace dimensions, or None for a null dataspace."""
        return self._node.shape

    def __getitem__(self, selection):
        """Read selected dataspace axes and compound fields using brackets."""
        indices = selection if isinstance(selection, tuple) else (selection,)
        fields = tuple(index for index in indices if isinstance(index, str))
        if not fields:
            return self.read(selection)
        axes = tuple(index for index in indices if not isinstance(index, str))
        return self.read(axes, fields=fields[0] if len(fields) == 1 else fields)

    def read(self, selection=..., *, fields=None):
        """Read the selected region of the dataset into an Awkward Array.

        Select dataspace axes with integers, positive-step slices, or ellipsis.
        A scalar dataspace or a fully indexed element gives a one-element array.
        A null dataspace gives None.

        For compounds, a field name returns its values and a sequence of field
        names returns records in the requested field order.
        """
        full_selection = selection is Ellipsis or (
            isinstance(selection, tuple)
            and (not selection or (len(selection) == 1 and selection[0] is Ellipsis))
        )
        axes = None
        if not full_selection:
            axes = _normalize_selection(selection, self.shape or ())
        names = None if fields is None else _encode_fields(fields)
        return self._node.read(axes, names, isinstance(fields, str))


class Group(_Object):
    """An HDF5 group containing named objects."""

    @property
    def storage_type(self):
        """HDF5 storage type for the group's links."""
        return self._node.storage_type

    @property
    def nlinks(self):
        """Number of direct links, including soft and external links."""
        return self._node.nlinks

    @property
    def tracks_link_creation_order(self):
        """Whether the group tracks link creation order."""
        return self._node.tracks_link_creation_order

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

    def create_group(self, path):
        """Create a group at a path whose parent group already exists."""
        encoded = str.encode(path, "utf-8", "surrogateescape")
        try:
            return Group(self._node.create_group(encoded))
        except RuntimeError as error:
            raise _hdf5_os_error(error, path) from None

    def create_dataset(self, path, data):
        """Create a fixed-size dataset from integer or floating-point data."""
        encoded = str.encode(path, "utf-8", "surrogateescape")
        if _has_masked_values(data):
            raise TypeError("Dataset data must not contain masked values")
        values = asarray(data, order="C")
        try:
            return Dataset(self._node.create_dataset(encoded, values))
        except RuntimeError as error:
            raise _hdf5_os_error(error, path) from None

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
    """An HDF5 file opened for reading, updating, or creation."""

    def __init__(self, path, mode="r"):
        if not isinstance(mode, str):
            raise ValueError("File mode must be 'r', 'r+', or 'w'")
        path = os.fspath(path)
        try:
            self._file = _native._File(os.fsencode(path), mode)
        except RuntimeError as error:
            raise _hdf5_os_error(error, path) from None
        self._path = os.fsdecode(path)
        self._mode = mode

    def __repr__(self):
        return f"<{type(self).__name__} path={self._path!r} mode={self._mode!r}>"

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
        """Root-group attributes, with assignment available on writable files."""
        return self.root.attrs

    def keys(self):
        """List the immediate hard-linked children of the root group."""
        return self.root.keys()

    def __getitem__(self, path):
        return self.root[path]

    def create_group(self, path):
        """Create a group using a path relative to the root group."""
        return self.root.create_group(path)

    def create_dataset(self, path, data):
        """Create a fixed-size dataset using a path relative to the root group."""
        return self.root.create_dataset(path, data)

    def walk(self):
        """Yield the root group and its descendants in depth-first order."""
        return self.root.walk()
