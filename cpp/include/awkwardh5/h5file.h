#ifndef AWKWARDH5_H5FILE_H
#define AWKWARDH5_H5FILE_H

#include "awkwardh5/h5object.h"
#include <utility>
#include <string>

#include <H5Fpublic.h>
#include <H5Ipublic.h>

namespace awkwardh5 {

class H5File {
public:
    H5File() = default;
    ~H5File() = default;

    H5File(const H5File& other) = delete;
    H5File& operator=(const H5File& other) = delete;

    H5File(H5File&& other) noexcept : handle_(std::exchange(other.handle_, H5FileHandle())) {}

    H5File& operator=(H5File&& other) noexcept {
        if (this != &other) {
            handle_ = std::exchange(other.handle_, H5FileHandle());
        }
        return *this;
    }

    void open(const std::string& path, unsigned int flags = H5F_ACC_RDONLY);
    void close();
    H5Group root() const;

    explicit operator bool() const {
        return static_cast<bool>(handle_);
    }

private:
    H5FileHandle handle_;
};

} // namespace awkwardh5

#endif // !AWKWARDH5_H5FILE_H
