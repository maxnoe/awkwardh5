# awkwardh5

Python bindings to libhdf5 using pybind11 and Awkward Array.

## WARNING

This is an experiment to tackle a complex problem using agentic coding.
I review code, but most of it is written by OpenAI Codex models.
See `AGENTS.md` and config files in `.codex`.

If successful, this is intended to be used by ctapipe for reading / writing data.

Many CTAO data types would be best expressed using variable length arrays in compound
data types, this is however not supported by current python bindings to HDF5 (pytables, h5py).


## Explore an HDF5 file

```python
from awkwardh5 import Dataset, File

with File("example.h5") as file:
    print(file.keys())
    print(list(file.attrs))
    for node in file.walk():
        print(node.name)
        if isinstance(node, Dataset):
            print(node.shape, node.dtype)
```

`File` opens the file read-only by default. `file.root` is its root group. Use `file["/path/to/data"]`
or a path relative to a group to open a child. A group's or dataset's `name` gives its
absolute path. `keys()` lists the group's hard-linked groups and datasets in name order.
`walk()` starts with the group itself and visits its children depth-first in the same
order. It visits aliases by path and stops descending when a group links back to an
ancestor. Open group and dataset objects remain usable after `File.close()`.

`Dataset.dtype` is an HDF5 `Datatype` object. Inspect `kind`, `itemsize`, and
`byteorder`, plus metadata specific to the type, such as `signed` for integers or
`encoding` and `length` for strings. For compound types, `fields` maps each member
name to a `Field` with `name`, `dtype`, and a byte `offset`. For array types,
`dtype.shape` gives the dimensions of each element and `dtype.base` gives its element
type. For variable-length types, `itemsize` describes the HDF5 memory representation
and value lengths vary.

Files, groups, and datasets expose an `attrs` mapping. Read a value by name
with `node.attrs[name]`. Integer, 32- and 64-bit float, and fixed- or variable-length
string attributes return Python scalars or NumPy arrays shaped like their HDF5
dataspace. Null dataspaces return `None` for attribute values and dataset shapes.
Reading an attribute with an unsupported type raises `NotImplementedError`.

### Storage metadata

```python
with File("example.h5") as file:
    events = file["/events"]
    print(events.shape, events.maxshape, events.layout, events.chunks)
    for filt in events.filters:
        print(filt.id, filt.name, filt.flags, filt.options)
```

| Dataset property | Meaning |
| --- | --- |
| `layout` | `"compact"`, `"contiguous"`, `"chunked"`, or `"virtual"` |
| `chunks` | Chunk shape in dataspace elements, or `None` for other layouts |
| `maxshape` | Maximum extent of each dataspace axis. An unlimited axis is `None`. Scalar and null dataspaces return `()` and `None` respectively. |
| `ndim`, `size` | Dataspace rank and number of elements. Both scalar and null dataspaces have rank zero. Their sizes are `1` and `None` respectively. |
| `storage_size` | Bytes HDF5 reports allocated for the dataset's raw storage. Object metadata and separately stored VLEN payloads are excluded. |
| `filters` | Tuple of `Filter` records in write-pipeline order. Each exposes its numeric ID, HDF5 name, flags, and tuple of integer options. Inspecting the pipeline does not require decoding the data. |
| `compression`, `compression_opts` | First recognized compression codec (`"gzip"`, `"szip"`, or `"lzf"`), and the gzip level or SZIP (coding, pixels per block) options when applicable. Use `filters` for custom codecs. |
| `shuffle`, `fletcher32`, `scaleoffset` | Whether byte shuffling and Fletcher32 checksums are configured, and the scale-offset factor (`None` if absent). |

Groups expose `storage_type` (`"compact"`, `"dense"`, or `"symbol_table"`),
`filters` for group storage, and `nlinks`, which counts every immediate link,
including soft and external links. `tracks_link_creation_order` reports whether
HDF5 records link creation order. Groups and datasets both expose
`tracks_attribute_creation_order`.

## Read a dataset

```python
from awkwardh5 import File

with File("example.h5") as file:
    events = file["/events"].read()

print(events.type)
```

`Dataset.read()` reads the whole dataset into an Awkward Array. It preserves
the dimensions of a simple dataspace as regular axes, including empty dimensions.
A scalar dataspace returns a one-element array. A null dataspace returns `None`.

Use bracket indexing or pass a selection to `Dataset.read()` to read a subset
of the dataset's dataspace. Both accept integers, positive-step slices, and
tuples of indices. Use `...` to select the remaining axes. Negative indices
count from the end, and slice bounds follow Python slicing rules.
Integer indices remove axes. Selecting a single element by indexing every axis
returns a one-element array. Empty slices preserve the selected shape and element
type. An out-of-bounds integer raises `IndexError`. A zero or negative slice
step raises `ValueError`.

```python
rows = dataset[10:20:2]
column = matrix[::2, 3]
all_energy = events_dataset["energy"]
energy = events_dataset[10:20:2, "energy"]
records = events_dataset[10:20:2, "run", "energy"]
```

For compound datasets, field names inside brackets can appear alongside
dataspace indices. One name returns its values as an array, and multiple names
return records in the requested field order. The explicit form is
`read(selection, fields=...)`. Pass a sequence of names to `fields` to return
records even when selecting a single field. An unknown name raises `KeyError`.
Projection can read supported fields from a dataset that also contains
unsupported fields.

Supported element types are full-width signed and unsigned 8-, 16-, 32-, and
64-bit integers, 32- and 64-bit floats, and fixed- and variable-length ASCII
and UTF-8 strings. Numeric data is converted to native byte order. String values
use Awkward's UTF-8 string representation with surrogate escapes for invalid
bytes. Variable-length arrays of supported numeric types become ragged lists.
Compound datasets become Awkward records in HDF5 field order. Compound fields
become nested records, so a table can have type
`10 * {event_id: int32, pos: {x: float32, y: float32, z: float32}}`. Reading
`dataset["pos"]` returns the `pos` records. Fixed-size arrays of supported types,
including records, preserve each dimension as a regular Awkward axis. For
example, ten records with a `position` field containing three 32-bit floats have type
`10 * {position: 3 * float32}`. Selecting just `dataset["position"]` gives
`10 * 3 * float32`.

A compound field can also contain a variable-length sequence of numeric values
or fixed-size numeric arrays. For example, a waveform stored as an HDF5 array
of two variable-length sequences of 40-sample `uint16` arrays gives the record
type `{event_id: uint64, waveform: 2 * var * 40 * uint16}`. Each sequence has
its own length, which can be zero. Use `events_dataset[::2, "waveform"]` to
read just the waveforms from every other event.

The same waveform datatype can be the element type of a standalone dataset.
For a dataset with `N` entries, reading an array of two variable-length sequences
of 40-sample frames yields `N * 2 * var * 40 * uint16`. Storing one sequence of
frames per entry yields `N * var * 40 * uint16`. In both cases, a dataset slice
selects entries and preserves the waveform axes.

Full-width 8-, 16-, 32-, or 64-bit HDF5 bitfields in compound fields and array
elements are read as unsigned integers of the same width.
PyTables stores boolean columns as 8-bit bitfields. To interpret a known boolean
column, cast it explicitly with `ak.values_astype(dataset["mask"], bool)`.

Reading an unsupported element type raises `NotImplementedError`. This includes
enums and variable-length sequences of compound records.

## Create a file, group, or dataset

```python
import numpy as np

from awkwardh5 import File

with File("run.h5", mode="w") as file:
    events = file.create_group("events")
    events.create_dataset("event_id", np.arange(10, dtype=np.uint64))

with File("run.h5", mode="r+") as file:
    file.create_dataset("/events/run_id", np.int32(42))
```

Mode `"w"` creates a file or truncates an existing one. Mode `"r+"` opens an
existing file for updates. Creation methods accept paths relative to a group
or absolute paths. Parent groups must already exist, and the destination name
must be unused.

`create_dataset(path, data)` infers the datatype and fixed shape from the
array-like input. It supports signed and unsigned 8-, 16-, 32-, and 64-bit
integers and 32- and 64-bit floats, including scalars and arrays with empty
dimensions. NumPy inputs retain their byte order on disk.

### Write attributes

```python
with File("run.h5", mode="r+") as file:
    file.attrs["site"] = "La Palma"
    file["events"].attrs["columns"] = ["event_id", "run_id"]
    file["events/event_id"].attrs["offset"] = np.int64(0)
```

Assignment creates or replaces an attribute. File attributes are stored on the
root group. Values can be scalars or arrays of supported integers, floats, or
strings. By default, text uses variable-length UTF-8 and byte strings use
fixed-width ASCII storage. NumPy byte-string arrays keep their declared width.
Arrays created with `h5py.string_dtype()` keep the specified encoding and
fixed or variable length.

## Development

Building the extension requires C and C++17 compilers, CMake, Python development headers,
pybind11, and the HDF5 C development package discoverable by CMake.

```console
python -m pip install -e ".[test,dev]"
pytest
```

Editable installs use the extension built at install time. After changing C++
sources or CMake configuration, rebuild it with `uv sync --reinstall-package awkwardh5`
or rerun the editable pip install.

To run the Catch2 suite, configure with `BUILD_TESTING=ON`, build, and generate the test
files before invoking CTest.

```console
cmake -S . -B build/cpp-tests -DBUILD_TESTING=ON -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build/cpp-tests --parallel
python tests/create_test_files.py build/cpp-tests/test_files
ctest --test-dir build/cpp-tests --output-on-failure
```


## Status

Implementation plan:

- [X] Basic project structure for building a python extension using scikit-build-core, cmake, pybind11,
  libhdf5. cpp tests using catch, python tests using pytest.

- [X] High-level exploration of existing HDF5 files:
  
  - [X] Explore structure of groups and datasets
  - [X] Read attributes
  - [X] Read data types
  - [X] Add a walk method on groups that allows a depth-first walk through the hdf5 structure

- [X] Read simple datasets into Awkward Arrays, including basic compound records,
  standalone variable-length strings, and ragged numeric arrays.

- [X] Sliced reading, including selecting compound fields

- [X] Expand to cover reading in more complex h5 data types:

  - [X] Fixed-size array fields in compound types
  - [X] Standalone HDF5 array datatypes
  - [X] Nested compounds
  - [X] Variable length string and numeric array data types as members in compound types

- [ ] Add write support. See the [detailed implementation plan](AGENTS.md#write-support).

  - [X] Create files, groups, and fixed-size numeric datasets.
  - [X] Write attributes on files, groups, and datasets.
  - [ ] Create appendable tables and append batches, including concurrent writes to different datasets in the same file.
  - [ ] Buffer small appends per dataset and flush in chunk-aware batches.
  - [ ] Write nested records, fixed-size arrays, and variable-length fields.
