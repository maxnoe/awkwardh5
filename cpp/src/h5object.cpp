#include "awkwardh5/h5object.h"

#include <algorithm>
#include <exception>
#include <limits>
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

std::pair<H5Group, std::string> creation_parent(const H5Group& group, const std::string& path) {
    const auto end = path.find_last_not_of('/');
    if (end == path.npos || path.find('\0') != path.npos) {
        throw std::invalid_argument("Invalid HDF5 creation path");
    }
    const auto separator = path.rfind('/', end);
    const auto start = separator == path.npos ? 0 : separator + 1;
    auto name = path.substr(start, end - start + 1);
    if (name == ".") {
        throw std::invalid_argument("Invalid HDF5 creation path");
    }
    auto parent = [&] {
        try {
            return group.at(start == 0 ? "." : path.substr(0, start));
        } catch (const std::out_of_range&) {
            throw std::runtime_error("No such HDF5 parent group");
        }
    }();
    if (!std::holds_alternative<H5Group>(parent)) {
        throw std::runtime_error("HDF5 creation parent is not a group");
    }
    return {std::get<H5Group>(std::move(parent)), std::move(name)};
}

std::string child_path(const std::string& parent, const std::string& name) {
    return parent == "/" ? parent + name : parent + '/' + name;
}

H5PropertyListHandle utf8_link_properties(const std::string& name) {
    if (std::none_of(name.begin(), name.end(), [](unsigned char byte) { return byte >= 0x80; })) {
        return {};
    }
    H5PropertyListHandle properties(H5Pcreate(H5P_LINK_CREATE));
    if (H5Pset_char_encoding(properties.get(), H5T_CSET_UTF8) < 0) {
        throw std::runtime_error("Error setting HDF5 link encoding");
    }
    return properties;
}

hsize_t fixed_dataset_elements(const std::vector<hsize_t>& shape) {
    if (shape.size() > H5S_MAX_RANK ||
        std::find(shape.begin(), shape.end(), H5S_UNLIMITED) != shape.end()) {
        throw std::invalid_argument("Invalid fixed HDF5 dataset shape");
    }
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
        return 0;
    }
    constexpr auto max_elements = static_cast<hsize_t>(std::numeric_limits<hssize_t>::max());
    hsize_t count = 1;
    for (const auto extent : shape) {
        if (count > max_elements / extent) {
            throw std::invalid_argument("Fixed HDF5 dataset shape has too many elements");
        }
        count *= extent;
    }
    return count;
}

H5G_info_t group_info(hid_t group) {
    H5G_info_t info;
    if (H5Gget_info(group, &info) < 0) {
        throw std::runtime_error("Error reading HDF5 group storage information");
    }
    return info;
}

H5D_layout_t dataset_layout(hid_t plist) {
    const auto layout = H5Pget_layout(plist);
    if (layout == H5D_LAYOUT_ERROR) {
        throw std::runtime_error("Error reading HDF5 dataset layout");
    }
    return layout;
}

H5Filter filter_at(hid_t plist, unsigned index) {
    H5Filter filter{};
    size_t option_count;
    filter.name.resize(64);
    while (true) {
        option_count = 0;
        // A null filter_config lets HDF5 return the stored metadata without a codec.
        filter.id = H5Pget_filter2(plist, index, &filter.flags, &option_count, nullptr,
                                  filter.name.size(), filter.name.data(), nullptr);
        if (filter.id < 0) {
            throw std::runtime_error("Error reading HDF5 filter metadata");
        }
        const auto end = filter.name.find('\0');
        if (end < filter.name.size() - 1) {
            filter.name.resize(end);
            break;
        }
        filter.name.resize(filter.name.size() * 2);
    }
    if (option_count != 0) {
        filter.options.resize(option_count);
        if (H5Pget_filter2(plist, index, nullptr, &option_count, filter.options.data(),
                           0, nullptr, nullptr) < 0) {
            throw std::runtime_error("Error reading HDF5 filter options");
        }
    }
    return filter;
}

} // namespace

namespace detail {

std::vector<std::string> attribute_names(hid_t object) {
    Names output;
    const auto status =
        H5Aiterate2(object, H5_INDEX_NAME, H5_ITER_INC, nullptr, collect_attribute, &output);
    return output.result(status);
}

hsize_t attribute_count(hid_t object) {
#if H5_VERSION_GE(1, 12, 0)
    H5O_info2_t info;
    const auto status = H5Oget_info3(object, &info, H5O_INFO_NUM_ATTRS);
#elif H5_VERSION_GE(1, 10, 3)
    H5O_info_t info;
    const auto status = H5Oget_info2(object, &info, H5O_INFO_NUM_ATTRS);
#else
    H5O_info_t info;
    const auto status = H5Oget_info(object, &info);
#endif
    if (status < 0) {
        throw std::runtime_error("Error reading HDF5 attribute count");
    }
    return info.num_attrs;
}

bool attribute_exists(hid_t object, const std::string& name) {
    if (name.empty() || name.find('\0') != name.npos) {
        return false;
    }
    const auto exists = H5Aexists(object, name.c_str());
    if (exists < 0) {
        throw std::runtime_error("Error checking HDF5 attribute");
    }
    return exists > 0;
}

H5AttributeHandle open_attribute(hid_t object, const std::string& name) {
    if (!attribute_exists(object, name)) {
        throw std::out_of_range("No such HDF5 attribute");
    }
    return H5AttributeHandle(H5Aopen(object, name.c_str(), H5P_DEFAULT));
}

std::optional<std::vector<hsize_t>> dataspace_shape(hid_t space, bool maximum) {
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
            if (H5Sget_simple_extent_dims(space, maximum ? nullptr : dimensions.data(),
                                         maximum ? dimensions.data() : nullptr) < 0) {
                throw std::runtime_error("Error reading HDF5 dataspace dimensions");
            }
            return dimensions;
        }
        default:
            throw std::runtime_error("Error identifying HDF5 dataspace");
    }
}

std::vector<H5Filter> filters(hid_t plist) {
    const auto count = H5Pget_nfilters(plist);
    if (count < 0) {
        throw std::runtime_error("Error reading HDF5 filter pipeline");
    }
    std::vector<H5Filter> result;
    result.reserve(count);
    for (int i = 0; i < count; ++i) {
        result.push_back(filter_at(plist, i));
    }
    return result;
}

bool tracks_attribute_creation_order(hid_t plist) {
    unsigned flags;
    if (H5Pget_attr_creation_order(plist, &flags) < 0) {
        throw std::runtime_error("Error reading HDF5 attribute creation order flags");
    }
    return (flags & H5P_CRT_ORDER_TRACKED) != 0;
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
    return H5Group(std::move(parent), std::move(current_name), writable_);
}

H5Group H5Group::create_group(const std::string& path) const {
    if (!writable_) {
        throw std::runtime_error("HDF5 file is read-only");
    }
    const auto [parent, child] = creation_parent(*this, path);
    auto full_path = child_path(parent.name(), child);
    const auto properties = utf8_link_properties(child);
    hid_t group;
    H5E_BEGIN_TRY {
        group = H5Gcreate2(parent.id(), child.c_str(), properties ? properties.get() : H5P_DEFAULT,
                           H5P_DEFAULT, H5P_DEFAULT);
    } H5E_END_TRY;
    if (group < 0) {
        throw std::runtime_error("Error creating HDF5 group");
    }
    return H5Group(H5GroupHandle(group), std::move(full_path), writable_);
}

H5Dataset H5Group::create_dataset(const std::string& path, hid_t datatype,
                                  const std::vector<hsize_t>& shape, const void* buffer) const {
    if (!writable_) {
        throw std::runtime_error("HDF5 file is read-only");
    }
    const auto count = fixed_dataset_elements(shape);
    size_t width;
    H5E_BEGIN_TRY {
        width = H5Tget_size(datatype);
    } H5E_END_TRY;
    if (width == 0) {
        throw std::invalid_argument("Invalid HDF5 dataset datatype");
    }
    if (count > std::numeric_limits<size_t>::max() / width) {
        throw std::invalid_argument("Fixed HDF5 dataset shape is too large for the datatype");
    }
    if (count != 0 && buffer == nullptr) {
        throw std::invalid_argument("Missing HDF5 dataset data");
    }
    const auto [parent, child] = creation_parent(*this, path);
    auto full_path = child_path(parent.name(), child);
    const auto exists = H5Lexists(parent.id(), child.c_str(), H5P_DEFAULT);
    if (exists < 0) {
        throw std::runtime_error("Error checking HDF5 link");
    }
    if (exists > 0) {
        throw std::runtime_error("HDF5 link already exists");
    }
    const H5DataspaceHandle space(shape.empty() ? H5Screate(H5S_SCALAR) :
        H5Screate_simple(static_cast<int>(shape.size()), shape.data(), nullptr));
    const auto properties = utf8_link_properties(child);

    hid_t dataset;
    H5E_BEGIN_TRY {
        dataset = H5Dcreate_anon(parent.id(), datatype, space.get(), H5P_DEFAULT, H5P_DEFAULT);
    } H5E_END_TRY;
    if (dataset < 0) {
        throw std::runtime_error("Error creating HDF5 dataset");
    }
    H5DatasetHandle created(dataset);

    // Link only after the initial write succeeds, so failures leave no partial dataset.
    if (count != 0) {
        herr_t status;
        H5E_BEGIN_TRY {
            status = H5Dwrite(created.get(), datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer);
        } H5E_END_TRY;
        if (status < 0) {
            throw std::runtime_error("Error writing HDF5 dataset");
        }
    }
    herr_t status;
    H5E_BEGIN_TRY {
        status = H5Olink(created.get(), parent.id(), child.c_str(),
                         properties ? properties.get() : H5P_DEFAULT, H5P_DEFAULT);
    } H5E_END_TRY;
    if (status < 0) {
        throw std::runtime_error("Error linking HDF5 dataset");
    }
    return H5Dataset(std::move(created), std::move(full_path));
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

H5G_storage_type_t H5Group::storage_type() const {
    return group_info(id()).storage_type;
}

hsize_t H5Group::nlinks() const {
    return group_info(id()).nlinks;
}

bool H5Group::tracks_link_creation_order() const {
    unsigned flags;
    if (H5Pget_link_creation_order(creation_plist().get(), &flags) < 0) {
        throw std::runtime_error("Error reading HDF5 link creation order flags");
    }
    return (flags & H5P_CRT_ORDER_TRACKED) != 0;
}

std::optional<std::vector<hsize_t>> H5Dataset::shape() const {
    const auto space = open_dataspace();
    return detail::dataspace_shape(space.get());
}

std::optional<std::vector<hsize_t>> H5Dataset::maxshape() const {
    return detail::dataspace_shape(open_dataspace().get(), true);
}

H5D_layout_t H5Dataset::layout() const {
    return dataset_layout(creation_plist().get());
}

std::optional<std::vector<hsize_t>> H5Dataset::chunks() const {
    const auto plist = creation_plist();
    if (dataset_layout(plist.get()) != H5D_CHUNKED) {
        return std::nullopt;
    }
    std::vector<hsize_t> dimensions(H5S_MAX_RANK);
    const auto rank = H5Pget_chunk(plist.get(), H5S_MAX_RANK, dimensions.data());
    if (rank < 0 || rank > H5S_MAX_RANK) {
        throw std::runtime_error("Error reading HDF5 chunk dimensions");
    }
    dimensions.resize(rank);
    return dimensions;
}

hsize_t H5Dataset::storage_size() const {
    const auto size = H5Dget_storage_size(id());
    if (size == 0 && H5Eget_num(H5E_DEFAULT) > 0) {
        throw std::runtime_error("Error reading HDF5 dataset storage size");
    }
    return size;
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
