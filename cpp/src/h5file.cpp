#include "awkwardh5/h5file.h"
#include <H5Fpublic.h>
#include <H5Ipublic.h>
#include <H5Ppublic.h>
#include <stdexcept>

namespace awkwardh5 {

void H5File::open(const std::string& path, unsigned int flags) {
    hid_t file = H5Fopen(path.c_str(), flags, H5P_DEFAULT);
    if (file <= 0) {
        throw std::runtime_error("Error opening file");
    }
    handle_.reset(file);
}

void H5File::close() {
    handle_.close();
}

}
