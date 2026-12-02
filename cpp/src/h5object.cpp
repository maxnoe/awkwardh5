#include "awkwardh5/h5object.h"

#include <exception>
#include <memory>
#include <string_view>

namespace awkwardh5 {
namespace {

#if H5_VERSION_GE(1, 12, 0)
using LinkInfo = H5L_info2_t;
constexpr auto iterate_links = H5Literate2;
constexpr auto get_link_info = H5Lget_info2;
#else
using LinkInfo = H5L_info_t;
constexpr auto iterate_links = H5Literate;
constexpr auto get_link_info = H5Lget_info;
#endif

H5O_type_t object_type(hid_t group, const char* name) {
#if H5_VERSION_GE(1, 12, 0)
    H5O_info2_t info;
    const auto status = H5Oget_info_by_name3(group, name, &info, H5O_INFO_BASIC, H5P_DEFAULT);
#elif H5_VERSION_GE(1, 10, 3)
    H5O_info_t info;
    const auto status = H5Oget_info_by_name2(group, name, &info, H5O_INFO_BASIC, H5P_DEFAULT);
#else
    H5O_info_t info;
    const auto status = H5Oget_info_by_name(group, name, &info, H5P_DEFAULT);
#endif
    if (status < 0) {
        throw std::runtime_error("Error identifying HDF5 object");
    }
    return info.type;
}

struct Names {
    std::vector<std::string> names;
    std::exception_ptr error;

    std::vector<std::string> result(herr_t status) {
        if (error) {
            std::rethrow_exception(error);
        }
        if (status < 0) {
            throw std::runtime_error("Error listing HDF5 names");
        }
        return std::move(names);
    }
};

herr_t collect_link(hid_t group, const char* name, const LinkInfo* link, void* data) noexcept {
    auto& output = *static_cast<Names*>(data);
    try {
        if (link->type == H5L_TYPE_HARD) {
            const auto type = object_type(group, name);
            if (type == H5O_TYPE_GROUP || type == H5O_TYPE_DATASET) {
                output.names.emplace_back(name);
            }
        }
        return 0;
    } catch (...) {
        output.error = std::current_exception();
        return -1;
    }
}

herr_t collect_attribute(hid_t, const char* name, const H5A_info_t*, void* data) noexcept {
    auto& output = *static_cast<Names*>(data);
    try {
        output.names.emplace_back(name);
        return 0;
    } catch (...) {
        output.error = std::current_exception();
        return -1;
    }
}

std::vector<std::string> path_components(std::string_view path) {
    std::vector<std::string> parts;
    while (!path.empty()) {
        const auto separator = path.find('/');
        const auto part = path.substr(0, separator);
        if (!part.empty() && part != ".") {
            parts.emplace_back(part);
        }
        if (separator == path.npos) {
            break;
        }
        path.remove_prefix(separator + 1);
    }
    return parts;
}

} // namespace

namespace detail {

std::vector<std::string> attribute_names(hid_t object) {
    Names output;
    const auto status =
        H5Aiterate2(object, H5_INDEX_NAME, H5_ITER_INC, nullptr, collect_attribute, &output);
    return output.result(status);
}

H5AttributeHandle open_attribute(hid_t object, const std::string& name) {
    if (name.empty() || name.find('\0') != name.npos) {
        throw std::out_of_range("No such HDF5 attribute");
    }
    const auto exists = H5Aexists(object, name.c_str());
    if (exists == 0) {
        throw std::out_of_range("No such HDF5 attribute");
    }
    if (exists < 0) {
        throw std::runtime_error("Error checking HDF5 attribute");
    }
    return H5AttributeHandle(H5Aopen(object, name.c_str(), H5P_DEFAULT));
}

std::optional<std::vector<hsize_t>> dataspace_shape(hid_t space) {
    switch (H5Sget_simple_extent_type(space)) {
        case H5S_NULL:
            return std::nullopt;
        case H5S_SCALAR:
            return std::vector<hsize_t>();
        case H5S_SIMPLE: {
            const auto rank = H5Sget_simple_extent_ndims(space);
            if (rank < 0) {
                throw std::runtime_error("Error reading HDF5 dataspace rank");
            }
            std::vector<hsize_t> dimensions(rank);
            if (H5Sget_simple_extent_dims(space, dimensions.data(), nullptr) < 0) {
                throw std::runtime_error("Error reading HDF5 dataspace dimensions");
            }
            return dimensions;
        }
        default:
            throw std::runtime_error("Error identifying HDF5 dataspace");
    }
}

} // namespace detail

std::vector<std::string> H5Group::keys() const {
    Names output;
    const auto status =
        iterate_links(id(), H5_INDEX_NAME, H5_ITER_INC, nullptr, collect_link, &output);
    return output.result(status);
}

std::variant<H5Group, H5Dataset> H5Group::at(const std::string& path) const {
    if (path.empty() || path.find('\0') != path.npos) {
        throw std::out_of_range("No such HDF5 object");
    }

    const bool absolute = path.front() == '/';
    std::string current_name = absolute ? "/" : name();
    H5GroupHandle parent(H5Gopen2(id(), absolute ? "/" : ".", H5P_DEFAULT));
    const auto parts = path_components(path);
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto& part = parts[i];
        const auto exists = H5Lexists(parent.get(), part.c_str(), H5P_DEFAULT);
        if (exists < 0) {
            throw std::runtime_error("Error checking HDF5 link");
        }
        if (exists == 0) {
            throw std::out_of_range("No such HDF5 object");
        }
        LinkInfo link;
        if (get_link_info(parent.get(), part.c_str(), &link, H5P_DEFAULT) < 0) {
            throw std::runtime_error("Error identifying HDF5 link");
        }
        if (link.type != H5L_TYPE_HARD) {
            throw std::out_of_range("No such HDF5 object");
        }

        if (current_name.size() > 1) {
            current_name += '/';
        }
        current_name += part;
        const auto type = object_type(parent.get(), part.c_str());
        if (type == H5O_TYPE_GROUP) {
            parent = H5GroupHandle(H5Gopen2(parent.get(), part.c_str(), H5P_DEFAULT));
        } else if (type == H5O_TYPE_DATASET && i + 1 == parts.size()) {
            H5DatasetHandle dataset(H5Dopen2(parent.get(), part.c_str(), H5P_DEFAULT));
            return H5Dataset(std::move(dataset), std::move(current_name));
        } else {
            throw std::out_of_range("No such HDF5 object");
        }
    }
    return H5Group(std::move(parent), std::move(current_name));
}

std::string H5Group::identity() const {
#if H5_VERSION_GE(1, 12, 0)
    H5O_info2_t info;
    if (H5Oget_info3(id(), &info, H5O_INFO_BASIC) < 0) {
        throw std::runtime_error("Error identifying HDF5 group");
    }
    char* value = nullptr;
    const auto status = H5Otoken_to_str(id(), &info.token, &value);
    const std::unique_ptr<char, decltype(&H5free_memory)> token(value, H5free_memory);
    if (status < 0 || !token) {
        throw std::runtime_error("Error identifying HDF5 group token");
    }
    return token.get();
#else
    H5O_info_t info;
#if H5_VERSION_GE(1, 10, 3)
    const auto status = H5Oget_info2(id(), &info, H5O_INFO_BASIC);
#else
    const auto status = H5Oget_info(id(), &info);
#endif
    if (status < 0) {
        throw std::runtime_error("Error identifying HDF5 group");
    }
    return std::to_string(info.addr);
#endif
}

std::optional<std::vector<hsize_t>> H5Dataset::shape() const {
    const auto space = open_dataspace();
    return detail::dataspace_shape(space.get());
}

H5Type H5Dataset::dtype() const {
    auto type = open_datatype();
    const auto committed = H5Tcommitted(type.get());
    if (committed < 0) {
        throw std::runtime_error("Error identifying HDF5 dataset datatype");
    }
    if (committed) {
        // A transient copy allows the file to close while the datatype is still in use.
        return H5Type(H5Tcopy(type.get()));
    }
    return H5Type(type.release());
}

H5DatatypeHandle H5Dataset::open_datatype() const {
    return H5DatatypeHandle(H5Dget_type(id()));
}

H5DataspaceHandle H5Dataset::open_dataspace() const {
    return H5DataspaceHandle(H5Dget_space(id()));
}

void H5Dataset::read(hid_t memory_type, void* buffer, hid_t transfer) const {
    read(memory_type, buffer, H5S_ALL, H5S_ALL, transfer);
}

void H5Dataset::read(hid_t memory_type, void* buffer, hid_t memory_space,
                     hid_t file_space, hid_t transfer) const {
    if (H5Dread(id(), memory_type, memory_space, file_space, transfer, buffer) < 0) {
        throw std::runtime_error("Error reading HDF5 dataset " + name());
    }
}

} // namespace awkwardh5
