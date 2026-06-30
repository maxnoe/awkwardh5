#include <H5public.h>
#include <pybind11/pybind11.h>

#include "hdf5.h"

namespace py = pybind11;

using h5_version_t = std::tuple<unsigned int, unsigned int, unsigned int>;

namespace awkwardh5 {
    h5_version_t get_hd5_version() {
        h5_version_t version;
        H5get_libversion(&std::get<0>(version), &std::get<1>(version), &std::get<2>(version));
        return version;
    }
}

PYBIND11_MODULE(_core, module) {
  module.doc() = "Internal extension module for awkwardh5.";

  module.def("get_hdf5_version", &awkwardh5::get_hd5_version, py::doc("Get the versions of the HDF5 library")); 
}
