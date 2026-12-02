# awkwardh5

Python bindings to libhdf5 using pybind11 and Awkward Array.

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

`File` opens the file read-only. `file.root` is its root group. Use `file["/path/to/data"]`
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

Files, groups, and datasets expose a read-only `attrs` mapping. Read a value by name
with `node.attrs[name]`. Integer, 32- and 64-bit float, and fixed- or variable-length
string attributes return Python scalars or NumPy arrays shaped like their HDF5
dataspace. Null dataspaces return `None` for attribute values and dataset shapes.
Reading an attribute with an unsupported type raises `NotImplementedError`.

## Development

Building the extension requires C and C++17 compilers, CMake, Python development headers,
pybind11, and the HDF5 C and nlohmann-json development packages discoverable by CMake.

```console
python -m pip install -e ".[test,dev]"
pytest
```

To run the Catch2 suite, configure with `BUILD_TESTING=ON`, build, and generate the test
files before invoking CTest.

```console
cmake -S . -B build/cpp-tests -DBUILD_TESTING=ON -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build/cpp-tests --parallel
python tests/create_test_files.py build/cpp-tests/test_files
ctest --test-dir build/cpp-tests --output-on-failure
```
