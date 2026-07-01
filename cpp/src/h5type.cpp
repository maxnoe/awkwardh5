#include <hdf5.h>
#include <stdexcept>
#include "awkwardh5/h5type.h"

namespace awkwardh5 {

bool is_hdf5_data_type_id(hid_t id) {
    if (id < 0) {
        return false;
    }
    H5I_type_t type = H5Iget_type(id);
    return type == H5I_DATATYPE;
}

H5Type::H5Type(hid_t id) : handle_(id) {}

size_t H5Type::get_size() const {
    return H5Tget_size(handle_.get());
}

} // namespace awkwardh5
