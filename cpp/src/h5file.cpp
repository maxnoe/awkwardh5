#include "awkwardh5/h5file.h"
#include <H5Fpublic.h>
#include <H5Ipublic.h>
#include <H5Ppublic.h>
#include <stdexcept>
#include <utility>

namespace awkwardh5 {
namespace {

void validate_path(const std::string& path) {
    if (path.find('\0') != path.npos) {
        throw std::invalid_argument("HDF5 file path contains a null byte");
    }
}

}

void H5File::open(const std::string& path, unsigned int flags) {
    validate_path(path);
    hid_t file;
    H5E_BEGIN_TRY {
        file = H5Fopen(path.c_str(), flags, H5P_DEFAULT);
    } H5E_END_TRY;
    if (file < 0) {
        throw std::runtime_error("Error opening file");
    }
    H5FileHandle opened(file);
    handle_.close();
    handle_ = std::move(opened);
    writable_ = (flags & H5F_ACC_RDWR) != 0;
}

void H5File::create(const std::string& path) {
    validate_path(path);
    hid_t file;
    H5E_BEGIN_TRY {
        file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    } H5E_END_TRY;
    if (file < 0) {
        throw std::runtime_error("Error creating file");
    }
    H5FileHandle created(file);
    handle_.close();
    handle_ = std::move(created);
    writable_ = true;
}

void H5File::close() {
    handle_.close();
}

H5Group H5File::root() const {
    if (!handle_) {
        throw std::invalid_argument("HDF5 file is closed");
    }
    H5GroupHandle root(H5Gopen2(handle_.get(), "/", H5P_DEFAULT));
    return H5Group(std::move(root), "/", writable_);
}

}
