#ifndef AWKWARDH5_CONVERSION_H
#define AWKWARDH5_CONVERSION_H

#include "awkwardh5/h5error.h"

#include <hdf5.h>
#include <pybind11/pybind11.h>

#include <climits>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace awkwardh5::detail {

inline pybind11::str decode_string(std::string_view value) {
    if (value.size() > static_cast<size_t>(PY_SSIZE_T_MAX)) {
        throw std::overflow_error("HDF5 string is too large");
    }
    auto* decoded = PyUnicode_DecodeUTF8(value.data(), static_cast<Py_ssize_t>(value.size()),
                                        "surrogateescape");
    if (!decoded) {
        throw pybind11::error_already_set();
    }
    return pybind11::reinterpret_steal<pybind11::str>(decoded);
}

inline std::string_view unpad_string(std::string_view value, H5T_str_t padding) {
    if (padding == H5T_STR_NULLTERM) {
        return value.substr(0, value.find('\0'));
    }
    const auto last = value.find_last_not_of(padding == H5T_STR_SPACEPAD ? ' ' : '\0');
    return value.substr(0, last == value.npos ? 0 : last + 1);
}

struct NativeNumericType {
    hid_t id;
    const char* numpy_name;
};

inline size_t h5_type_size(hid_t type) {
    const auto size = h5_call(H5Tget_size, type);
    if (size == 0) {
        throw h5_error("Error reading HDF5 datatype size");
    }
    return size;
}

inline size_t h5_type_precision(hid_t type) {
    const auto precision = h5_call(H5Tget_precision, type);
    if (precision == 0) {
        throw h5_error("Error reading HDF5 datatype precision");
    }
    return precision;
}

inline std::optional<NativeNumericType> native_numeric_type(hid_t type) {
    const auto kind = h5_check("Error identifying HDF5 datatype class", H5Tget_class, type);
    if (kind != H5T_FLOAT && kind != H5T_INTEGER) {
        return std::nullopt;
    }
    const auto width = h5_type_size(type);
    const auto precision = h5_type_precision(type);
    switch (kind) {
        case H5T_FLOAT:
            if (width == 4 && precision == 32) {
                return NativeNumericType{H5T_NATIVE_FLOAT, "float32"};
            }
            if (width == 8 && precision == 64) {
                return NativeNumericType{H5T_NATIVE_DOUBLE, "float64"};
            }
            break;
        case H5T_INTEGER: {
            if (precision != width * CHAR_BIT ||
                h5_check("Error reading HDF5 datatype bit offset", H5Tget_offset, type) != 0) {
                break;
            }
            const auto sign = h5_check("Error reading HDF5 datatype signedness", H5Tget_sign, type);
            if (sign != H5T_SGN_NONE && sign != H5T_SGN_2) {
                break;
            }
            const bool is_unsigned = sign == H5T_SGN_NONE;
            switch (width) {
                case 1:
                    return is_unsigned ? NativeNumericType{H5T_NATIVE_UINT8, "uint8"}
                                       : NativeNumericType{H5T_NATIVE_INT8, "int8"};
                case 2:
                    return is_unsigned ? NativeNumericType{H5T_NATIVE_UINT16, "uint16"}
                                       : NativeNumericType{H5T_NATIVE_INT16, "int16"};
                case 4:
                    return is_unsigned ? NativeNumericType{H5T_NATIVE_UINT32, "uint32"}
                                       : NativeNumericType{H5T_NATIVE_INT32, "int32"};
                case 8:
                    return is_unsigned ? NativeNumericType{H5T_NATIVE_UINT64, "uint64"}
                                       : NativeNumericType{H5T_NATIVE_INT64, "int64"};
            }
            break;
        }
        default:
            break;
    }
    return std::nullopt;
}

} // namespace awkwardh5::detail

#endif // !AWKWARDH5_CONVERSION_H
