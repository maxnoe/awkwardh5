#ifndef AWKWARDH5_H5OBJECT_H
#define AWKWARDH5_H5OBJECT_H

#include "awkwardh5/h5type.h"
#include "awkwardh5/h5handle.h"

#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace awkwardh5 {

struct H5Filter {
    H5Z_filter_t id;
    std::string name;
    unsigned flags;
    std::vector<unsigned> options;
};

namespace detail {

std::vector<std::string> attribute_names(hid_t object);
hsize_t attribute_count(hid_t object);
bool attribute_exists(hid_t object, const std::string& name);
H5AttributeHandle open_attribute(hid_t object, const std::string& name);
void write_attribute(hid_t object, const std::string& name, hid_t datatype,
                     const std::vector<hsize_t>& shape, const void* buffer);
std::optional<std::vector<hsize_t>> dataspace_shape(hid_t space, bool maximum = false);
std::vector<H5Filter> filters(hid_t plist);
bool tracks_attribute_creation_order(hid_t plist);

} // namespace detail

template <typename Handle, hid_t (*GetCreatePlist)(hid_t)>
class H5Object {
public:
    const std::string& name() const { return name_; }

    std::vector<std::string> attribute_names() const {
        return detail::attribute_names(id());
    }

    hsize_t attribute_count() const {
        return detail::attribute_count(id());
    }

    bool attribute_exists(const std::string& name) const {
        return detail::attribute_exists(id(), name);
    }

    H5AttributeHandle open_attribute(const std::string& name) const {
        return detail::open_attribute(id(), name);
    }

    // The buffer holds the full attribute in row-major order and in the given datatype.
    void write_attribute(const std::string& name, hid_t datatype,
                         const std::vector<hsize_t>& shape, const void* buffer) const {
        require_writable();
        detail::write_attribute(id(), name, datatype, shape, buffer);
    }

    std::vector<H5Filter> filters() const {
        return detail::filters(creation_plist().get());
    }

    bool tracks_attribute_creation_order() const {
        return detail::tracks_attribute_creation_order(creation_plist().get());
    }

protected:
    H5Object(Handle handle, std::string name, bool writable)
        : handle_(std::move(handle)), name_(std::move(name)), writable_(writable) {}

    bool writable() const { return writable_; }

    void require_writable() const {
        if (!writable()) {
            throw std::runtime_error("HDF5 file is read-only");
        }
    }

    hid_t id() const { return handle_.get(); }

    H5PropertyListHandle creation_plist() const {
        return H5PropertyListHandle(
            detail::h5_check("Error opening HDF5 creation properties", GetCreatePlist, id()));
    }

private:
    Handle handle_;
    std::string name_;
    bool writable_;
};

class H5Dataset : public H5Object<H5DatasetHandle, H5Dget_create_plist> {
public:
    std::optional<std::vector<hsize_t>> shape() const;
    std::optional<std::vector<hsize_t>> maxshape() const;
    H5D_layout_t layout() const;
    std::optional<std::vector<hsize_t>> chunks() const;
    hsize_t storage_size() const;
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

class H5Group : public H5Object<H5GroupHandle, H5Gget_create_plist> {
public:
    std::vector<std::string> keys() const;
    std::variant<H5Group, H5Dataset> at(const std::string& path) const;
    H5Group create_group(const std::string& path) const;
    // The buffer holds the full dataset, in row-major order and in the given datatype.
    H5Dataset create_dataset(const std::string& path, hid_t datatype,
                             const std::vector<hsize_t>& shape, const void* buffer) const;
    std::string identity() const;
    H5G_storage_type_t storage_type() const;
    hsize_t nlinks() const;
    bool tracks_link_creation_order() const;

private:
    using H5Object::H5Object;
    friend class H5File;
};

} // namespace awkwardh5

#endif // !AWKWARDH5_H5OBJECT_H
