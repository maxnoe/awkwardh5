#include "awkwardh5/h5type.h"

#include <memory>
#include <stdexcept>

namespace awkwardh5 {

bool is_hdf5_data_type_id(hid_t id) {
    if (id < 0) {
        return false;
    }
    H5I_type_t type = H5Iget_type(id);
    return type == H5I_DATATYPE;
}

H5Type::H5Type(hid_t id) : handle_(id) {}

H5T_class_t H5Type::get_class() const {
    return detail::h5_check("Error identifying HDF5 datatype class", H5Tget_class, handle_.get());
}

size_t H5Type::get_size() const {
    const auto size = detail::h5_call(H5Tget_size, handle_.get());
    if (size == 0) {
        throw detail::h5_error("Error reading HDF5 datatype size");
    }
    return size;
}

H5T_order_t H5Type::get_byteorder() const {
    return detail::h5_check("Error reading HDF5 datatype byte order", H5Tget_order, handle_.get());
}

std::optional<bool> H5Type::is_signed() const {
    if (get_class() != H5T_INTEGER) {
        return std::nullopt;
    }
    switch (detail::h5_call(H5Tget_sign, handle_.get())) {
        case H5T_SGN_NONE:
            return false;
        case H5T_SGN_2:
            return true;
        default:
            throw detail::h5_error("Error reading HDF5 datatype signedness");
    }
}

std::optional<H5T_cset_t> H5Type::get_encoding() const {
    if (get_class() != H5T_STRING) {
        return std::nullopt;
    }
    return detail::h5_check("Error reading HDF5 string encoding", H5Tget_cset, handle_.get());
}

std::optional<size_t> H5Type::get_string_length() const {
    if (get_class() != H5T_STRING || is_variable_length()) {
        return std::nullopt;
    }
    return get_size();
}

bool H5Type::is_variable_length() const {
    switch (get_class()) {
        case H5T_VLEN:
            return true;
        case H5T_STRING:
            return detail::h5_check("Error identifying HDF5 string length", H5Tis_variable_str,
                                     handle_.get()) > 0;
        default:
            return false;
    }
}

std::optional<unsigned> H5Type::get_field_count() const {
    if (get_class() != H5T_COMPOUND) {
        return std::nullopt;
    }
    const auto count = detail::h5_check("Error reading HDF5 compound datatype fields", H5Tget_nmembers,
                                        handle_.get());
    return static_cast<unsigned>(count);
}

std::optional<std::vector<H5TypeField>> H5Type::get_fields() const {
    const auto count = get_field_count();
    if (!count) {
        return std::nullopt;
    }
    const auto id = handle_.get();
    std::vector<H5TypeField> fields;
    fields.reserve(*count);
    for (unsigned index = 0; index < *count; ++index) {
        const std::unique_ptr<char, decltype(&H5free_memory)> name(
            detail::h5_check("Error reading HDF5 compound field name", H5Tget_member_name, id, index),
            H5free_memory);
        // The type query validates the field before reading its offset, where zero is valid.
        H5Type field_type(detail::h5_check("Error opening HDF5 compound field datatype",
                                           H5Tget_member_type, id, index));
        fields.push_back({name.get(), std::move(field_type), H5Tget_member_offset(id, index)});
    }
    return fields;
}

std::optional<H5Type> H5Type::get_base() const {
    switch (get_class()) {
        case H5T_ARRAY:
        case H5T_VLEN:
        case H5T_ENUM:
#if H5_VERSION_GE(2, 0, 0)
        case H5T_COMPLEX:
#endif
            return H5Type(detail::h5_check("Error opening HDF5 base datatype", H5Tget_super,
                                           handle_.get()));
        default:
            return std::nullopt;
    }
}

std::optional<std::vector<hsize_t>> H5Type::get_shape() const {
    if (get_class() != H5T_ARRAY) {
        return std::nullopt;
    }
    return detail::array_shape(handle_.get());
}

std::vector<hsize_t> detail::array_shape(hid_t type) {
    const auto rank = h5_check("Error reading HDF5 array datatype rank", H5Tget_array_ndims, type);
    std::vector<hsize_t> dimensions(rank);
    h5_check("Error reading HDF5 array datatype dimensions", H5Tget_array_dims2, type,
             dimensions.data());
    return dimensions;
}

} // namespace awkwardh5
