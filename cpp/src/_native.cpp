#include "awkwardh5/h5file.h"
#include "_conversion.h"
#include "_dataset.h"

#include <hdf5.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <limits>
#include <string_view>

namespace py = pybind11;

using h5_version_t = std::tuple<unsigned int, unsigned int, unsigned int>;


namespace awkwardh5 {

namespace {

using detail::decode_string;
using detail::h5_call;
using detail::h5_check;
using detail::h5_error;
using detail::unpad_string;

py::list decode_names(const std::vector<std::string>& names) {
    py::list result;
    for (const auto& name : names) {
        result.append(decode_string(name));
    }
    return result;
}

hid_t numeric_storage_type(const py::dtype& dtype) {
    struct StorageType {
        char kind;
        py::ssize_t size;
        hid_t little_endian;
        hid_t big_endian;
    };
    static const std::array<StorageType, 10> types{{
        {'i', 1, H5T_STD_I8LE, H5T_STD_I8BE},
        {'i', 2, H5T_STD_I16LE, H5T_STD_I16BE},
        {'i', 4, H5T_STD_I32LE, H5T_STD_I32BE},
        {'i', 8, H5T_STD_I64LE, H5T_STD_I64BE},
        {'u', 1, H5T_STD_U8LE, H5T_STD_U8BE},
        {'u', 2, H5T_STD_U16LE, H5T_STD_U16BE},
        {'u', 4, H5T_STD_U32LE, H5T_STD_U32BE},
        {'u', 8, H5T_STD_U64LE, H5T_STD_U64BE},
        {'f', 4, H5T_IEEE_F32LE, H5T_IEEE_F32BE},
        {'f', 8, H5T_IEEE_F64LE, H5T_IEEE_F64BE},
    }};
    for (const auto& type : types) {
        if (dtype.kind() == type.kind && dtype.itemsize() == type.size) {
            const auto order = dtype.byteorder();
            const bool big_endian = order == '>' ||
                (order == '=' && h5_check("Error reading HDF5 datatype byte order", H5Tget_order,
                                          H5T_NATIVE_UINT16) == H5T_ORDER_BE);
            return big_endian ? type.big_endian : type.little_endian;
        }
    }
    throw py::type_error("Data must have an integer or floating-point dtype supported by awkwardh5");
}

std::vector<hsize_t> array_shape(const py::array& data) {
    std::vector<hsize_t> shape;
    shape.reserve(data.ndim());
    for (py::ssize_t axis = 0; axis < data.ndim(); ++axis) {
        shape.push_back(static_cast<hsize_t>(data.shape(axis)));
    }
    return shape;
}

H5Dataset create_dataset(const H5Group& group, const py::bytes& path, const py::array& data) {
    const auto datatype = numeric_storage_type(data.dtype());
    if ((data.flags() & py::array::c_style) == 0) {
        throw py::value_error("Dataset data must be C-contiguous");
    }
    return group.create_dataset(static_cast<std::string>(path), datatype, array_shape(data),
                                data.data());
}

py::object shape_tuple(const std::optional<std::vector<hsize_t>>& shape, bool unlimited = false) {
    if (!shape) {
        return py::none();
    }
    py::tuple result(shape->size());
    for (size_t i = 0; i < shape->size(); ++i) {
        const auto extent = (*shape)[i];
        if (unlimited && extent == H5S_UNLIMITED) {
            result[i] = py::none();
        } else {
            result[i] = py::int_(extent);
        }
    }
    return result;
}

const char* dataset_layout(const H5Dataset& dataset) {
    switch (dataset.layout()) {
        case H5D_COMPACT:
            return "compact";
        case H5D_CONTIGUOUS:
            return "contiguous";
        case H5D_CHUNKED:
            return "chunked";
#if H5_VERSION_GE(1, 10, 0)
        case H5D_VIRTUAL:
            return "virtual";
#endif
        default:
            throw std::runtime_error("Unrecognized HDF5 dataset layout");
    }
}

const char* group_storage_type(const H5Group& group) {
    switch (group.storage_type()) {
        case H5G_STORAGE_TYPE_COMPACT:
            return "compact";
        case H5G_STORAGE_TYPE_DENSE:
            return "dense";
        case H5G_STORAGE_TYPE_SYMBOL_TABLE:
            return "symbol_table";
        default:
            throw std::runtime_error("Unrecognized HDF5 group storage type");
    }
}

py::tuple filter_options(const H5Filter& filter) {
    py::tuple options(filter.options.size());
    for (size_t i = 0; i < filter.options.size(); ++i) {
        options[i] = py::int_(filter.options[i]);
    }
    return options;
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
    auto result = std::string("<Datatype kind='") + datatype_kind(type) +
        "' itemsize=" + std::to_string(type.get_size());
    if (const auto count = type.get_field_count()) {
        result += " nfields=" + std::to_string(*count);
    }
    if (const auto shape = type.get_shape()) {
        result += " shape=" + py::repr(shape_tuple(shape)).cast<std::string>();
    }
    if (const auto base = type.get_base()) {
        result += " base=" + datatype_repr(*base);
    }
    return result + ">";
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
    h5_check("Error reading HDF5 attribute", H5Aread, attribute, type, buffer);
}

py::object read_numeric_attribute(hid_t attribute, const detail::NativeNumericType& type,
                                  const AttributeSpace& space) {
    const py::dtype dtype(type.numpy_name);
    space.check_buffer_size(dtype.itemsize());
    py::array array(dtype, space.dimensions);
    if (space.size > 0) {
        read_attribute_buffer(attribute, type.id, array.mutable_data());
    }
    if (space.dimensions.empty()) {
        return array.attr("item")();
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

py::object read_string_attribute(hid_t attribute, hid_t type, const AttributeSpace& space) {
    py::list values;
    const auto variable = h5_check("Error identifying HDF5 string type", H5Tis_variable_str, type);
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
        constexpr auto context = "Error identifying HDF5 fixed string type";
        const auto width = h5_call(H5Tget_size, type);
        if (width == 0) {
            throw h5_error(context);
        }
        const auto padding = h5_check(context, H5Tget_strpad, type);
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
    const H5DataspaceHandle dataspace(h5_check("Error opening HDF5 attribute dataspace", H5Aget_space,
                                               attribute));
    const auto shape = detail::dataspace_shape(dataspace.get());
    if (!shape) {
        return py::none();
    }
    AttributeSpace space{{}, h5_check("Error reading HDF5 attribute dataspace",
                                       H5Sget_simple_extent_npoints, dataspace.get())};
    for (const auto extent : *shape) {
        if (extent > static_cast<hsize_t>(PY_SSIZE_T_MAX)) {
            throw std::overflow_error("HDF5 attribute dimension is too large");
        }
        space.dimensions.push_back(static_cast<py::ssize_t>(extent));
    }
    const H5DatatypeHandle type(h5_check("Error opening HDF5 attribute datatype", H5Aget_type,
                                         attribute));
    if (h5_check("Error identifying HDF5 datatype class", H5Tget_class, type.get()) == H5T_STRING) {
        return read_string_attribute(attribute, type.get(), space);
    }
    if (const auto numeric = detail::native_numeric_type(type.get())) {
        return read_numeric_attribute(attribute, *numeric, space);
    }
    PyErr_SetString(PyExc_NotImplementedError, "Unsupported HDF5 attribute datatype");
    throw py::error_already_set();
}

H5DatatypeHandle attribute_string_type(size_t width, bool utf8) {
    constexpr auto context = "Error creating HDF5 attribute string datatype";
    H5DatatypeHandle type(h5_check(context, H5Tcopy, H5T_C_S1));
    const auto padding = width == H5T_VARIABLE ? H5T_STR_NULLTERM : H5T_STR_NULLPAD;
    h5_check(context, H5Tset_size, type.get(), width);
    h5_check(context, H5Tset_strpad, type.get(), padding);
    h5_check(context, H5Tset_cset, type.get(), utf8 ? H5T_CSET_UTF8 : H5T_CSET_ASCII);
    return type;
}

template <typename Object>
void write_array_attribute(const Object& object, const py::bytes& name, const py::array& data,
                           bool utf8) {
    if ((data.flags() & py::array::c_style) == 0) {
        throw py::value_error("Attribute data must be C-contiguous");
    }
    const auto key = static_cast<std::string>(name);
    const auto dtype = data.dtype();
    const auto shape = array_shape(data);
    if (dtype.kind() != 'S') {
        object.write_attribute(key, numeric_storage_type(dtype), shape, data.data());
        return;
    }

    const auto width = data.itemsize();
    if (width <= 0) {
        throw py::value_error("Fixed-width attribute strings require a positive width");
    }
    const auto* buffer = static_cast<const char*>(data.data());
    for (py::ssize_t index = 0; index < data.size(); ++index) {
        const std::string_view value(buffer + index * width, static_cast<size_t>(width));
        const auto first_nul = value.find('\0');
        const auto last_byte = value.find_last_not_of('\0');
        if (last_byte != value.npos && first_nul < last_byte) {
            throw py::value_error("Attribute strings cannot contain NUL");
        }
    }
    const auto type = attribute_string_type(static_cast<size_t>(width), utf8);
    object.write_attribute(key, type.get(), shape, buffer);
}

template <typename Object>
void write_vlen_attribute(const Object& object, const py::bytes& name, const std::vector<hsize_t>& shape,
                          const std::vector<std::string>& values, bool utf8) {
    size_t size = 1;
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
        size = 0;
    } else {
        for (const auto extent : shape) {
            if (extent > std::numeric_limits<size_t>::max() / size) {
                throw std::overflow_error("HDF5 attribute is too large");
            }
            size *= extent;
        }
    }
    if (size != values.size()) {
        throw py::value_error("Attribute string count does not match its shape");
    }
    std::vector<const char*> buffer;
    buffer.reserve(values.size());
    for (const auto& value : values) {
        if (value.find('\0') != value.npos) {
            throw py::value_error("Attribute strings cannot contain NUL");
        }
        buffer.push_back(value.c_str());
    }
    const auto type = attribute_string_type(H5T_VARIABLE, utf8);
    object.write_attribute(static_cast<std::string>(name), type.get(), shape, buffer.data());
}

template <typename Object>
void bind_object_metadata(py::class_<Object>& binding) {
    binding.def_property_readonly("name", [](const Object& object) {
        return decode_string(object.name());
    });
    binding.def_property_readonly("filters", [](const Object& object) {
        auto filters = object.filters();
        py::tuple result(filters.size());
        for (size_t i = 0; i < filters.size(); ++i) {
            result[i] = py::cast(std::move(filters[i]));
        }
        return result;
    });
    binding.def_property_readonly("tracks_attribute_creation_order",
        &Object::tracks_attribute_creation_order);
    binding.def("attribute_names", [](const Object& object) {
        return decode_names(object.attribute_names());
    });
    binding.def("attribute_count", &Object::attribute_count);
    binding.def("attribute_exists", [](const Object& object, const py::bytes& name) {
        return object.attribute_exists(static_cast<std::string>(name));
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
    binding.def("write_array_attribute", &write_array_attribute<Object>);
    binding.def("write_vlen_attribute", &write_vlen_attribute<Object>);
}

} // namespace

h5_version_t get_hd5_version() {
    h5_version_t version;
    h5_check("Error reading HDF5 library version", H5get_libversion, &std::get<0>(version),
             &std::get<1>(version), &std::get<2>(version));
    return version;
}

PYBIND11_MODULE(_native, module) {
  module.doc() = "Internal extension module for awkwardh5.";

  py::register_local_exception_translator([](std::exception_ptr error) {
      try {
          std::rethrow_exception(error);
      } catch (const detail::H5Error& native_error) {
          // HDF5 error descriptions can include filenames containing arbitrary bytes.
          PyErr_SetObject(PyExc_RuntimeError, decode_string(native_error.what()).ptr());
      }
  });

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

  auto filter = py::class_<H5Filter>(module, "Filter", "Read-only HDF5 filter metadata.");
  filter.attr("__module__") = "awkwardh5";
  filter.def_readonly("id", &H5Filter::id)
      .def_property_readonly("name", [](const H5Filter& filter) { return decode_string(filter.name); })
      .def_readonly("flags", &H5Filter::flags)
      .def_property_readonly("options", filter_options)
      .def("__repr__", [](const H5Filter& filter) {
          return py::str("Filter(id={}, name={!r}, flags={}, options={!r})").format(
              filter.id, decode_string(filter.name), filter.flags, filter_options(filter));
      });

  auto dataset = py::class_<H5Dataset>(module, "_Dataset");
  bind_object_metadata(dataset);
  dataset.def_property_readonly("shape", [](const H5Dataset& object) {
      return shape_tuple(object.shape());
  })
    .def_property_readonly("maxshape", [](const H5Dataset& object) {
        return shape_tuple(object.maxshape(), true);
    })
    .def_property_readonly("layout", dataset_layout)
    .def_property_readonly("chunks", [](const H5Dataset& object) {
        return shape_tuple(object.chunks());
    })
    .def_property_readonly("storage_size", &H5Dataset::storage_size)
    .def_property_readonly("dtype", &H5Dataset::dtype)
    .def("read", &read_dataset, py::arg("selection") = py::none(),
         py::arg("fields") = py::none(), py::arg("single_field") = false);

  auto group = py::class_<H5Group>(module, "_Group");
  bind_object_metadata(group);
  group.def_property_readonly("storage_type", group_storage_type)
      .def_property_readonly("nlinks", &H5Group::nlinks)
      .def_property_readonly("tracks_link_creation_order", &H5Group::tracks_link_creation_order);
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
  group.def("create_group", [](const H5Group& object, const py::bytes& path) {
      return object.create_group(static_cast<std::string>(path));
  });
  group.def("create_dataset", create_dataset);
  group.def("identity", [](const H5Group& object) { return py::bytes(object.identity()); });

  py::class_<H5File>(module, "_File")
      .def(py::init([](const py::bytes& path, const std::string& mode) {
          H5File file;
          const auto filename = static_cast<std::string>(path);
          if (mode == "w") {
              file.create(filename);
          } else if (mode == "r" || mode == "r+") {
              file.open(filename, mode == "r" ? H5F_ACC_RDONLY : H5F_ACC_RDWR);
          } else {
              throw py::value_error("File mode must be 'r', 'r+', or 'w'");
          }
          return file;
      }), py::arg("path"), py::arg("mode") = "r")
      .def("close", &H5File::close)
      .def("__bool__", [](const H5File& file) { return static_cast<bool>(file); })
      .def_property_readonly("root", &H5File::root);
}

} // namepsace awkwardh5
