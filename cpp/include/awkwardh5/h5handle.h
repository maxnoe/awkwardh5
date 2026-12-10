#ifndef AWKWARDH5_H5HANDLE_H
#define AWKWARDH5_H5HANDLE_H
#include "awkwardh5/h5error.h"
#include <H5Ipublic.h>
#include <hdf5.h>

#include <stdexcept>
#include <utility>

namespace awkwardh5 {

template <H5I_type_t ExpectedType, herr_t (*CloseFn)(hid_t)>
class H5Handle {
public:
    H5Handle() = default;

    explicit H5Handle(hid_t id) {
        validate(id);
        id_ = id;
    }

    ~H5Handle() {
        close_noexcept();
    }

    H5Handle(const H5Handle&) = delete;
    H5Handle& operator=(const H5Handle&) = delete;

    H5Handle(H5Handle&& other) noexcept : id_(other.release()) {}

    H5Handle& operator=(H5Handle&& other) noexcept {
        if (this != &other) {
            close_noexcept();
            id_ = other.release();
        }
        return *this;
    }

    hid_t get() const {
        return id_;
    }

    explicit operator bool() const {
        return id_ >= 0;
    }

    hid_t release() {
        return std::exchange(id_, H5I_INVALID_HID);
    }

    void reset(hid_t new_id = H5I_INVALID_HID) {
        if (new_id == id_) {
            return;
        }
        if (new_id != H5I_INVALID_HID) {
            validate(new_id);
        }
        close();
        id_ = new_id;
    }

    void close() {
        if (id_ >= 0) {
            if (detail::h5_call(CloseFn, id_) < 0) {
                // Some HDF5 close functions can invalidate the ID even on error.
                const auto errors = H5Eget_current_stack();
                const auto valid = H5Iis_valid(id_);
                if (errors >= 0) {
                    H5Eset_current_stack(errors);
                }
                if (valid == 0) {
                    id_ = H5I_INVALID_HID;
                }
                throw detail::h5_error("Error closing file");
            }
            id_ = H5I_INVALID_HID;
        }
    }

private:
    static void validate(hid_t id) {
        if (id < 0) {
            throw std::runtime_error("invalid HDF5 handle");
        }
        if (H5Iget_type(id) != ExpectedType) {
            throw std::runtime_error("HDF5 handle has unexpected object type");
        }
    }

    void close_noexcept() noexcept {
        if (id_ >= 0) {
            CloseFn(id_);
            id_ = H5I_INVALID_HID;
        }
    }

    hid_t id_ = H5I_INVALID_HID;
};

using H5FileHandle = H5Handle<H5I_FILE, H5Fclose>;
using H5GroupHandle = H5Handle<H5I_GROUP, H5Gclose>;
using H5DatatypeHandle = H5Handle<H5I_DATATYPE, H5Tclose>;
using H5DataspaceHandle = H5Handle<H5I_DATASPACE, H5Sclose>;
using H5DatasetHandle = H5Handle<H5I_DATASET, H5Dclose>;
using H5AttributeHandle = H5Handle<H5I_ATTR, H5Aclose>;
using H5PropertyClassHandle = H5Handle<H5I_GENPROP_CLS, H5Pclose_class>;
using H5PropertyListHandle = H5Handle<H5I_GENPROP_LST, H5Pclose>;
using H5ErrorStackHandle = H5Handle<H5I_ERROR_STACK, H5Eclose_stack>;

}
#endif // !AWKWARDH5_H5HANDLE_H
