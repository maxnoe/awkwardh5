#ifndef AWKWARDH5_H5FILE_H
#define AWKWARDH5_H5FILE_H

#include "awkwardh5/h5object.h"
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

    H5File(H5File&&) noexcept = default;
    H5File& operator=(H5File&&) noexcept = default;

    void open(const std::string& path, unsigned int flags = H5F_ACC_RDONLY);
    void create(const std::string& path);
    void close();
    H5Group root() const;

    explicit operator bool() const {
        return static_cast<bool>(handle_);
    }

private:
    H5FileHandle handle_;
    bool writable_ = false;
};

} // namespace awkwardh5

#endif // !AWKWARDH5_H5FILE_H
