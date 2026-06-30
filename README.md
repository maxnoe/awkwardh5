# awkwardh5

Python bindings to libhdf5 using pybind11 and Awkward Array.

WIP. Currently doing the baseline design and implementation.

## Development

Building the extension requires a C++17 compiler, CMake, Python development headers, pybind11,
and the HDF5 C development package discoverable by CMake.

```console
python -m pip install -e ".[test]"
pytest
```
