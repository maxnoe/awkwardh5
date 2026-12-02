#ifndef AWKWARDH5_H5OBJECT_H
#define AWKWARDH5_H5OBJECT_H

#include "awkwardh5/h5type.h"
#include "awkwardh5/h5handle.h"

#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace awkwardh5 {

namespace detail {

std::vector<std::string> attribute_names(hid_t object);
H5AttributeHandle open_attribute(hid_t object, const std::string& name);
std::optional<std::vector<hsize_t>> dataspace_shape(hid_t space);

} // namespace detail

template <typename Handle>
class H5Object {
public:
    const std::string& name() const { return name_; }

    std::vector<std::string> attribute_names() const {
        return detail::attribute_names(id());
    }

    H5AttributeHandle open_attribute(const std::string& name) const {
        return detail::open_attribute(id(), name);
    }

protected:
    H5Object(Handle handle, std::string name)
        : handle_(std::move(handle)), name_(std::move(name)) {}

    hid_t id() const { return handle_.get(); }

private:
    Handle handle_;
    std::string name_;
};

class H5Dataset : public H5Object<H5DatasetHandle> {
public:
    std::optional<std::vector<hsize_t>> shape() const;
    H5Type dtype() const;
    H5DatatypeHandle open_datatype() const;
    H5DataspaceHandle open_dataspace() const;

    // The caller supplies space for the whole dataset in the given memory datatype.
    void read(hid_t memory_type, void* buffer, hid_t transfer = H5P_DEFAULT) const;
    // The buffer follows the supplied memory dataspace and datatype.
    void read(hid_t memory_type, void* buffer, hid_t memory_space,
              hid_t file_space, hid_t transfer = H5P_DEFAULT) const;

private:
    using H5Object::H5Object;
    friend class H5Group;
};

class H5Group : public H5Object<H5GroupHandle> {
public:
    std::vector<std::string> keys() const;
    std::variant<H5Group, H5Dataset> at(const std::string& path) const;
    std::string identity() const;

private:
    using H5Object::H5Object;
    friend class H5File;
};

} // namespace awkwardh5

#endif // !AWKWARDH5_H5OBJECT_H
