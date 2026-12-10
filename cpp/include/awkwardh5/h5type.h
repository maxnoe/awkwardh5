#ifndef AWKWARDH5_H5TYPE_H
#define AWKWARDH5_H5TYPE_H

#include "awkwardh5/h5handle.h"

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace awkwardh5 {

bool is_hdf5_data_type_id(hid_t id);

namespace detail {

std::vector<hsize_t> array_shape(hid_t type);

} // namespace detail

struct H5TypeField;

class H5Type {
public:
    H5Type(hid_t id);
    ~H5Type() = default;

    H5Type(const H5Type& other) = delete;
    H5Type& operator=(const H5Type& other) = delete;

    H5Type(H5Type&& other) noexcept : handle_(std::exchange(other.handle_, H5DatatypeHandle())) {}

    H5Type& operator=(H5Type&& other) noexcept {
        if (this != &other) {
            handle_ = std::exchange(other.handle_, H5DatatypeHandle());
        }
        return *this;
    }

    H5T_class_t get_class() const;
    size_t get_size() const;
    H5T_order_t get_byteorder() const;
    std::optional<bool> is_signed() const;
    std::optional<H5T_cset_t> get_encoding() const;
    std::optional<size_t> get_string_length() const;
    bool is_variable_length() const;
    std::optional<unsigned> get_field_count() const;
    std::optional<std::vector<H5TypeField>> get_fields() const;
    std::optional<H5Type> get_base() const;
    std::optional<std::vector<hsize_t>> get_shape() const;

private:
    H5DatatypeHandle handle_;
};

struct H5TypeField {
    std::string name;
    H5Type type;
    size_t offset;
};

} // namespace awkwardh5

#endif // !AWKWARDH5_H5TYPE_H
