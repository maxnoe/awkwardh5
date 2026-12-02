#include "awkwardh5/h5file.h"

#include <hdf5.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <nlohmann/json.hpp>

#include <climits>
#include <cstdint>
#include <string_view>

namespace py = pybind11;
using json = nlohmann::json;

using h5_version_t = std::tuple<unsigned int, unsigned int, unsigned int>;


namespace awkwardh5 {
namespace {

py::str decode_string(std::string_view value) {
    if (value.size() > static_cast<size_t>(PY_SSIZE_T_MAX)) {
        throw std::overflow_error("HDF5 string is too large");
    }
    auto* decoded =
        PyUnicode_DecodeUTF8(value.data(), static_cast<Py_ssize_t>(value.size()), "surrogateescape");
    if (!decoded) {
        throw py::error_already_set();
    }
    return py::reinterpret_steal<py::str>(decoded);
}

py::list decode_names(const std::vector<std::string>& names) {
    py::list result;
    for (const auto& name : names) {
        result.append(decode_string(name));
    }
    return result;
}

py::object shape_tuple(const std::optional<std::vector<hsize_t>>& shape) {
    if (!shape) {
        return py::none();
    }
    py::tuple result(shape->size());
    for (size_t i = 0; i < shape->size(); ++i) {
        result[i] = py::int_((*shape)[i]);
    }
    return result;
}

const char* datatype_kind(const H5Type& type) {
    switch (type.get_class()) {
        case H5T_INTEGER:
            return "integer";
        case H5T_FLOAT:
            return "float";
        case H5T_TIME:
            return "time";
        case H5T_STRING:
            return "string";
        case H5T_BITFIELD:
            return "bitfield";
        case H5T_OPAQUE:
            return "opaque";
        case H5T_COMPOUND:
            return "compound";
        case H5T_REFERENCE:
            return "reference";
        case H5T_ENUM:
            return "enum";
        case H5T_VLEN:
            return "vlen";
        case H5T_ARRAY:
            return "array";
#if H5_VERSION_GE(2, 0, 0)
        case H5T_COMPLEX:
            return "complex";
#endif
        default:
            return "unknown";
    }
}

std::string datatype_repr(const H5Type& type) {
    return std::string("<Datatype kind='") + datatype_kind(type) +
        "' itemsize=" + std::to_string(type.get_size()) + ">";
}

std::optional<const char*> datatype_byteorder(const H5Type& type) {
    switch (type.get_byteorder()) {
        case H5T_ORDER_LE:
            return "little";
        case H5T_ORDER_BE:
            return "big";
        case H5T_ORDER_VAX:
            return "vax";
        case H5T_ORDER_MIXED:
            return "mixed";
        case H5T_ORDER_NONE:
            return std::nullopt;
        default:
            throw std::runtime_error("Unrecognized HDF5 datatype byte order");
    }
}

std::optional<const char*> datatype_encoding(const H5Type& type) {
    const auto encoding = type.get_encoding();
    if (!encoding) {
        return std::nullopt;
    }
    switch (*encoding) {
        case H5T_CSET_ASCII:
            return "ascii";
        case H5T_CSET_UTF8:
            return "utf-8";
        default:
            throw std::runtime_error("Unrecognized HDF5 string encoding");
    }
}

py::object datatype_fields(const H5Type& type) {
    auto fields = type.get_fields();
    if (!fields) {
        return py::none();
    }
    py::dict result;
    for (auto& field : *fields) {
        const auto name = decode_string(field.name);
        result[name] = py::cast(std::move(field));
    }
    return result;
}

struct AttributeSpace {
    std::vector<py::ssize_t> dimensions;
    hssize_t size;

    void check_buffer_size(size_t element_size) const {
        constexpr auto max_size = static_cast<size_t>(PY_SSIZE_T_MAX);
        if (element_size > max_size || static_cast<hsize_t>(size) > max_size / element_size) {
            throw std::overflow_error("HDF5 attribute is too large");
        }
        // Check the strides as well, including arrays with a zero-length dimension.
        auto stride = element_size;
        for (auto extent = dimensions.rbegin(); extent != dimensions.rend(); ++extent) {
            const auto distance = static_cast<size_t>(*extent);
            if (distance > 0 && stride > max_size / distance) {
                throw std::overflow_error("HDF5 attribute is too large");
            }
            stride *= distance;
        }
    }
};

void read_attribute_buffer(hid_t attribute, hid_t type, void* buffer) {
    if (H5Aread(attribute, type, buffer) < 0) {
        throw std::runtime_error("Error reading HDF5 attribute");
    }
}

template <typename T>
py::object read_numeric_attribute(hid_t attribute, hid_t native_type, const AttributeSpace& space) {
    space.check_buffer_size(sizeof(T));
    if (space.dimensions.empty()) {
        T value;
        read_attribute_buffer(attribute, native_type, &value);
        return py::cast(value);
    }
    py::array_t<T> array(space.dimensions);
    if (space.size > 0) {
        read_attribute_buffer(attribute, native_type, array.mutable_data());
    }
    return array;
}

struct VariableStrings {
    std::vector<char*> values;
    ~VariableStrings() {
        for (auto* value : values) {
            if (value != nullptr) {
                H5free_memory(value);
            }
        }
    }
};

std::string_view unpad_string(std::string_view value, H5T_str_t padding) {
    if (padding == H5T_STR_NULLTERM) {
        return value.substr(0, value.find('\0'));
    }
    const auto last = value.find_last_not_of(padding == H5T_STR_SPACEPAD ? ' ' : '\0');
    return value.substr(0, last == value.npos ? 0 : last + 1);
}

py::object read_string_attribute(hid_t attribute, hid_t type, const AttributeSpace& space) {
    py::list values;
    const auto variable = H5Tis_variable_str(type);
    if (variable < 0) {
        throw std::runtime_error("Error identifying HDF5 string type");
    }
    if (variable) {
        space.check_buffer_size(sizeof(char*));
        VariableStrings buffer{std::vector<char*>(space.size, nullptr)};
        if (space.size > 0) {
            read_attribute_buffer(attribute, type, buffer.values.data());
        }
        for (const auto* value : buffer.values) {
            values.append(decode_string(value == nullptr ? "" : value));
        }
    } else {
        const auto width = H5Tget_size(type);
        const auto padding = H5Tget_strpad(type);
        if (width == 0 || padding == H5T_STR_ERROR) {
            throw std::runtime_error("Error identifying HDF5 fixed string type");
        }
        space.check_buffer_size(width);
        std::vector<char> buffer(static_cast<size_t>(space.size) * width);
        if (space.size > 0) {
            read_attribute_buffer(attribute, type, buffer.data());
        }
        for (size_t offset = 0; offset < buffer.size(); offset += width) {
            const std::string_view value(buffer.data() + offset, width);
            values.append(decode_string(unpad_string(value, padding)));
        }
    }
    if (space.dimensions.empty()) {
        return values[0];
    }
    return py::module_::import("numpy").attr("asarray")(values, py::arg("dtype") = "object")
        .attr("reshape")(space.dimensions);
}

py::object read_attribute(hid_t attribute) {
    const H5DataspaceHandle dataspace(H5Aget_space(attribute));
    const auto shape = detail::dataspace_shape(dataspace.get());
    if (!shape) {
        return py::none();
    }
    AttributeSpace space{{}, H5Sget_simple_extent_npoints(dataspace.get())};
    if (space.size < 0) {
        throw std::runtime_error("Error reading HDF5 attribute dataspace");
    }
    for (const auto extent : *shape) {
        if (extent > static_cast<hsize_t>(PY_SSIZE_T_MAX)) {
            throw std::overflow_error("HDF5 attribute dimension is too large");
        }
        space.dimensions.push_back(static_cast<py::ssize_t>(extent));
    }
    const H5DatatypeHandle type(H5Aget_type(attribute));
    const auto width = H5Tget_size(type.get());
    switch (H5Tget_class(type.get())) {
        case H5T_STRING:
            return read_string_attribute(attribute, type.get(), space);
        case H5T_FLOAT:
            if (width == 4 && H5Tget_precision(type.get()) == 32) {
                return read_numeric_attribute<float>(attribute, H5T_NATIVE_FLOAT, space);
            }
            if (width == 8 && H5Tget_precision(type.get()) == 64) {
                return read_numeric_attribute<double>(attribute, H5T_NATIVE_DOUBLE, space);
            }
            break;
        case H5T_INTEGER: {
            if (H5Tget_precision(type.get()) != width * CHAR_BIT || H5Tget_offset(type.get()) != 0) {
                break;
            }
            const auto sign = H5Tget_sign(type.get());
            if (sign != H5T_SGN_NONE && sign != H5T_SGN_2) {
                break;
            }
            const bool is_unsigned = sign == H5T_SGN_NONE;
            switch (width) {
                case 1:
                    return is_unsigned
                        ? read_numeric_attribute<uint8_t>(attribute, H5T_NATIVE_UINT8, space)
                        : read_numeric_attribute<int8_t>(attribute, H5T_NATIVE_INT8, space);
                case 2:
                    return is_unsigned
                        ? read_numeric_attribute<uint16_t>(attribute, H5T_NATIVE_UINT16, space)
                        : read_numeric_attribute<int16_t>(attribute, H5T_NATIVE_INT16, space);
                case 4:
                    return is_unsigned
                        ? read_numeric_attribute<uint32_t>(attribute, H5T_NATIVE_UINT32, space)
                        : read_numeric_attribute<int32_t>(attribute, H5T_NATIVE_INT32, space);
                case 8:
                    return is_unsigned
                        ? read_numeric_attribute<uint64_t>(attribute, H5T_NATIVE_UINT64, space)
                        : read_numeric_attribute<int64_t>(attribute, H5T_NATIVE_INT64, space);
            }
            break;
        }
        default:
            break;
    }
    PyErr_SetString(PyExc_NotImplementedError, "Unsupported HDF5 attribute datatype");
    throw py::error_already_set();
}

template <typename Object>
void bind_object_metadata(py::class_<Object>& binding) {
    binding.def_property_readonly("name", [](const Object& object) {
        return decode_string(object.name());
    });
    binding.def("attribute_names", [](const Object& object) {
        return decode_names(object.attribute_names());
    });
    binding.def("read_attribute", [](const Object& object, const py::bytes& name) {
        const auto key = static_cast<std::string>(name);
        try {
            return read_attribute(object.open_attribute(key).get());
        } catch (const std::out_of_range&) {
            PyErr_SetObject(PyExc_KeyError, decode_string(key).ptr());
            throw py::error_already_set();
        }
    });
}

} // namespace

h5_version_t get_hd5_version() {
    h5_version_t version;
    H5get_libversion(&std::get<0>(version), &std::get<1>(version), &std::get<2>(version));
    return version;
}

json _get_awkward_form(hid_t hid) {
    json form = json::object();
    return form;
}

PYBIND11_MODULE(_native, module) {
  module.doc() = "Internal extension module for awkwardh5.";

  module.def("get_hdf5_version", &get_hd5_version, py::doc("Get HDF5 library version"));

  auto datatype = py::class_<H5Type>(module, "Datatype", "Read-only HDF5 datatype metadata.");
  datatype.attr("__module__") = "awkwardh5";
  datatype.def_property_readonly("kind", datatype_kind)
      .def_property_readonly("itemsize", &H5Type::get_size)
      .def_property_readonly("byteorder", datatype_byteorder)
      .def_property_readonly("signed", &H5Type::is_signed)
      .def_property_readonly("encoding", datatype_encoding)
      .def_property_readonly("length", &H5Type::get_string_length)
      .def_property_readonly("is_variable_length", &H5Type::is_variable_length)
      .def_property_readonly("fields", datatype_fields)
      .def_property_readonly("base", &H5Type::get_base)
      .def_property_readonly("shape", [](const H5Type& type) {
          return shape_tuple(type.get_shape());
      })
      .def("__repr__", datatype_repr);

  auto field = py::class_<H5TypeField>(module, "Field", "Read-only HDF5 compound field metadata.");
  field.attr("__module__") = "awkwardh5";
  field.def_property_readonly("name", [](const H5TypeField& member) {
          return decode_string(member.name);
      })
      .def_property_readonly("dtype", [](const H5TypeField& member) -> const H5Type& {
          return member.type;
      }, py::return_value_policy::reference_internal)
      .def_readonly("offset", &H5TypeField::offset)
      .def("__repr__", [](const H5TypeField& member) {
          const auto name = py::repr(decode_string(member.name)).cast<std::string>();
          return "<Field name=" + name + " dtype=" + datatype_repr(member.type) +
              " offset=" + std::to_string(member.offset) + ">";
      });

  auto dataset = py::class_<H5Dataset>(module, "_Dataset");
  bind_object_metadata(dataset);
  dataset.def_property_readonly("shape", [](const H5Dataset& object) {
      return shape_tuple(object.shape());
  }).def_property_readonly("dtype", &H5Dataset::dtype);

  auto group = py::class_<H5Group>(module, "_Group");
  bind_object_metadata(group);
  group.def("keys", [](const H5Group& object) { return decode_names(object.keys()); });
  group.def("at", [](const H5Group& object, const py::bytes& path) {
      const auto key = static_cast<std::string>(path);
      try {
          return object.at(key);
      } catch (const std::out_of_range&) {
          PyErr_SetObject(PyExc_KeyError, decode_string(key).ptr());
          throw py::error_already_set();
      }
  });
  group.def("identity", [](const H5Group& object) { return py::bytes(object.identity()); });

  py::class_<H5File>(module, "_File")
      .def(py::init([](const py::bytes& path) {
          H5File file;
          file.open(static_cast<std::string>(path));
          return file;
      }))
      .def("close", &H5File::close)
      .def("__bool__", [](const H5File& file) { return static_cast<bool>(file); })
      .def_property_readonly("root", &H5File::root);
}

} // namepsace awkwardh5
