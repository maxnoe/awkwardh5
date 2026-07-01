#ifndef AWKWARDH5_H5TYPE_H
#define AWKWARDH5_H5TYPE_H

#include "h5handle.h"

#include <hdf5.h>
#include <utility>

namespace awkwardh5 {

bool is_hdf5_data_type_id(hid_t id);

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

    size_t get_size() const;
private:
    H5DatatypeHandle handle_;
};

} // namespace awkwardh5

#endif // !AWKWARDH5_H5TYPE_H
