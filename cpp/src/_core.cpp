#include <H5Ipublic.h>
#include <hdf5.h>
#include <pybind11/pybind11.h>
#include <nlohmann/json.hpp>

namespace py = pybind11;
using json = nlohmann::json;

using h5_version_t = std::tuple<unsigned int, unsigned int, unsigned int>;


namespace awkwardh5 {

h5_version_t get_hd5_version() {
    h5_version_t version;
    H5get_libversion(&std::get<0>(version), &std::get<1>(version), &std::get<2>(version));
    return version;
}

json _get_awkward_form(hid_t hid) {
    json form = json::object();
    return form;
}

PYBIND11_MODULE(_core, module) {
  module.doc() = "Internal extension module for awkwardh5.";

  module.def("get_hdf5_version", &get_hd5_version, py::doc("Get HDF5 library version"));
}

} // namepsace awkwardh5
