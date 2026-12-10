#include "awkwardh5/h5object.h"

#include <algorithm>
#include <exception>
#include <limits>
#include <memory>
#include <string_view>

namespace awkwardh5 {
using detail::h5_call;
using detail::h5_check;
using detail::h5_error;
using detail::h5_error_stack;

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
    h5_check("Error identifying HDF5 object", H5Oget_info_by_name3, group, name,
             &info, H5O_INFO_BASIC, H5P_DEFAULT);
#elif H5_VERSION_GE(1, 10, 3)
    H5O_info_t info;
    h5_check("Error identifying HDF5 object", H5Oget_info_by_name2, group, name,
             &info, H5O_INFO_BASIC, H5P_DEFAULT);
#else
    H5O_info_t info;
    h5_check("Error identifying HDF5 object", H5Oget_info_by_name, group, name,
             &info, H5P_DEFAULT);
#endif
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
            throw h5_error("Error listing HDF5 names");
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

H5PropertyListHandle utf8_properties(const std::string& name, hid_t property_class) {
    if (std::none_of(name.begin(), name.end(), [](unsigned char byte) { return byte >= 0x80; })) {
        return {};
    }
    H5PropertyListHandle properties(h5_check("Error creating HDF5 name properties", H5Pcreate,
                                             property_class));
    h5_check("Error setting HDF5 name encoding", H5Pset_char_encoding, properties.get(), H5T_CSET_UTF8);
    return properties;
}

hsize_t fixed_dataspace_elements(const std::vector<hsize_t>& shape) {
    if (shape.size() > H5S_MAX_RANK ||
        std::find(shape.begin(), shape.end(), H5S_UNLIMITED) != shape.end()) {
        throw std::invalid_argument("Invalid fixed HDF5 shape");
    }
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
        return 0;
    }
    constexpr auto max_elements = static_cast<hsize_t>(std::numeric_limits<hssize_t>::max());
    hsize_t count = 1;
    for (const auto extent : shape) {
        if (count > max_elements / extent) {
            throw std::invalid_argument("Fixed HDF5 shape has too many elements");
        }
        count *= extent;
    }
    return count;
}

hsize_t validate_write_buffer(hid_t datatype, const std::vector<hsize_t>& shape,
                             const void* buffer) {
    const auto count = fixed_dataspace_elements(shape);
    const auto width = h5_call(H5Tget_size, datatype);
    if (width == 0) {
        throw std::invalid_argument("Invalid HDF5 datatype" + h5_error_stack());
    }
    if (count > std::numeric_limits<size_t>::max() / width) {
        throw std::invalid_argument("Fixed HDF5 shape is too large for the datatype");
    }
    if (count != 0 && buffer == nullptr) {
        throw std::invalid_argument("Missing HDF5 data");
    }
    return count;
}

H5DataspaceHandle fixed_dataspace(const std::vector<hsize_t>& shape) {
    constexpr auto context = "Error creating HDF5 dataspace";
    return H5DataspaceHandle(shape.empty() ? h5_check(context, H5Screate, H5S_SCALAR)
        : h5_check(context, H5Screate_simple, static_cast<int>(shape.size()), shape.data(), nullptr));
}

herr_t delete_attribute(hid_t object, const std::string& name) {
    return h5_call(H5Adelete, object, name.c_str());
}

herr_t rename_attribute(hid_t object, const std::string& from, const std::string& to) {
    return h5_call(H5Arename, object, from.c_str(), to.c_str());
}

herr_t write_attribute_buffer(hid_t attribute, hid_t datatype, hsize_t count, const void* buffer) {
    return count == 0 ? 0 : h5_call(H5Awrite, attribute, datatype, buffer);
}

void initialize_attribute(hid_t object, const std::string& name, hid_t datatype, hid_t space,
                          hid_t properties, hsize_t count, const void* buffer) {
    const auto id = h5_check("Error creating HDF5 attribute", H5Acreate2, object, name.c_str(),
                             datatype, space, properties, H5P_DEFAULT);
    herr_t status;
    H5ErrorStackHandle write_error;
    {
        const H5AttributeHandle attribute(id);
        status = write_attribute_buffer(attribute.get(), datatype, count, buffer);
        if (status < 0) {
            write_error.reset(H5Eget_current_stack());
        }
    }
    if (status < 0) {
        if (delete_attribute(object, name) < 0) {
            const auto cleanup_error = h5_error_stack();
            throw detail::H5Error("Error writing HDF5 attribute" + h5_error_stack(write_error.get())
                + "\nError removing incomplete HDF5 attribute" + cleanup_error);
        }
        throw detail::H5Error("Error writing HDF5 attribute" + h5_error_stack(write_error.get()));
    }
}

std::pair<std::string, std::string> unused_attribute_names(hid_t object) {
    for (size_t index = 0; ; ++index) {
        const auto prefix = ".awkwardh5-attribute-" + std::to_string(index);
        auto staged = prefix + "-new";
        auto backup = prefix + "-old";
        if (!detail::attribute_exists(object, staged) && !detail::attribute_exists(object, backup)) {
            return {std::move(staged), std::move(backup)};
        }
    }
}

void install_replacement_attribute(hid_t object, const std::string& name,
                                   const std::string& staged, const std::string& backup) {
    if (rename_attribute(object, name, backup) < 0) {
        H5ErrorStackHandle error;
        error.reset(H5Eget_current_stack());
        const auto removed = delete_attribute(object, staged);
        const auto cleanup_error = removed < 0 ? h5_error_stack() : std::string{};
        auto message = "Error staging HDF5 attribute replacement" + h5_error_stack(error.get());
        if (removed < 0) {
            message += "\nError removing staged HDF5 attribute" + cleanup_error;
        }
        throw detail::H5Error(message);
    }
    if (rename_attribute(object, staged, name) < 0) {
        H5ErrorStackHandle error;
        error.reset(H5Eget_current_stack());
        const auto restored = rename_attribute(object, backup, name);
        H5ErrorStackHandle restore_error;
        if (restored < 0) {
            restore_error.reset(H5Eget_current_stack());
        }
        const auto removed = delete_attribute(object, staged);
        const auto cleanup_error = removed < 0 ? h5_error_stack() : std::string{};
        auto message = "Error replacing HDF5 attribute" + h5_error_stack(error.get());
        if (restored < 0) {
            message += "\nError restoring original HDF5 attribute" + h5_error_stack(restore_error.get());
        }
        if (removed < 0) {
            message += "\nError removing staged HDF5 attribute" + cleanup_error;
        }
        throw detail::H5Error(message);
    }
    if (delete_attribute(object, backup) < 0) {
        H5ErrorStackHandle error;
        error.reset(H5Eget_current_stack());
        if (rename_attribute(object, name, staged) < 0 ||
            rename_attribute(object, backup, name) < 0 || delete_attribute(object, staged) < 0) {
            const auto rollback_error = h5_error_stack();
            throw detail::H5Error("Error removing HDF5 attribute backup" + h5_error_stack(error.get())
                + "\nError rolling back HDF5 attribute replacement" + rollback_error);
        }
        throw detail::H5Error("Error removing HDF5 attribute backup" + h5_error_stack(error.get()));
    }
}

H5G_info_t group_info(hid_t group) {
    H5G_info_t info;
    h5_check("Error reading HDF5 group storage information", H5Gget_info, group, &info);
    return info;
}

H5D_layout_t dataset_layout(hid_t plist) {
    return h5_check("Error reading HDF5 dataset layout", H5Pget_layout, plist);
}

H5Filter filter_at(hid_t plist, unsigned index) {
    H5Filter filter{};
    size_t option_count;
    filter.name.resize(64);
    while (true) {
        option_count = 0;
        // A null filter_config lets HDF5 return the stored metadata without a codec.
        filter.id = h5_check("Error reading HDF5 filter metadata", H5Pget_filter2, plist, index,
                             &filter.flags, &option_count, nullptr, filter.name.size(),
                             filter.name.data(), nullptr);
        const auto end = filter.name.find('\0');
        if (end < filter.name.size() - 1) {
            filter.name.resize(end);
            break;
        }
        filter.name.resize(filter.name.size() * 2);
    }
    if (option_count != 0) {
        filter.options.resize(option_count);
        h5_check("Error reading HDF5 filter options", H5Pget_filter2, plist, index, nullptr,
                 &option_count, filter.options.data(), 0, nullptr, nullptr);
    }
    return filter;
}

} // namespace

namespace detail {

std::vector<std::string> attribute_names(hid_t object) {
    Names output;
    const auto status =
        h5_call(H5Aiterate2, object, H5_INDEX_NAME, H5_ITER_INC, nullptr, collect_attribute, &output);
    return output.result(status);
}

hsize_t attribute_count(hid_t object) {
#if H5_VERSION_GE(1, 12, 0)
    H5O_info2_t info;
    h5_check("Error reading HDF5 attribute count", H5Oget_info3, object, &info, H5O_INFO_NUM_ATTRS);
#elif H5_VERSION_GE(1, 10, 3)
    H5O_info_t info;
    h5_check("Error reading HDF5 attribute count", H5Oget_info2, object, &info, H5O_INFO_NUM_ATTRS);
#else
    H5O_info_t info;
    h5_check("Error reading HDF5 attribute count", H5Oget_info, object, &info);
#endif
    return info.num_attrs;
}

bool attribute_exists(hid_t object, const std::string& name) {
    if (name.empty() || name.find('\0') != name.npos) {
        return false;
    }
    return h5_check("Error checking HDF5 attribute", H5Aexists, object, name.c_str()) > 0;
}

H5AttributeHandle open_attribute(hid_t object, const std::string& name) {
    if (!attribute_exists(object, name)) {
        throw std::out_of_range("No such HDF5 attribute");
    }
    return H5AttributeHandle(h5_check("Error opening HDF5 attribute", H5Aopen, object,
                                     name.c_str(), H5P_DEFAULT));
}

void write_attribute(hid_t object, const std::string& name, hid_t datatype,
                     const std::vector<hsize_t>& shape, const void* buffer) {
    if (name.empty() || name.find('\0') != name.npos) {
        throw std::invalid_argument("Attribute names must be nonempty and cannot contain NUL");
    }
    const auto count = validate_write_buffer(datatype, shape, buffer);
    const auto space = fixed_dataspace(shape);
    const auto properties = utf8_properties(name, H5P_ATTRIBUTE_CREATE);
    const auto creation = properties ? properties.get() : H5P_DEFAULT;
    if (!attribute_exists(object, name)) {
        initialize_attribute(object, name, datatype, space.get(), creation, count, buffer);
        return;
    }

    {
        const auto current = open_attribute(object, name);
        const H5DatatypeHandle current_type(h5_check("Error opening HDF5 attribute datatype",
                                                     H5Aget_type, current.get()));
        const H5DataspaceHandle current_space(h5_check("Error opening HDF5 attribute dataspace",
                                                       H5Aget_space, current.get()));
        constexpr auto compare_error = "Error comparing HDF5 attribute metadata";
        const auto same_type = h5_check(compare_error, H5Tequal, current_type.get(), datatype);
        const auto same_space = h5_check(compare_error, H5Sextent_equal, current_space.get(), space.get());
        if (same_type && same_space) {
            if (write_attribute_buffer(current.get(), datatype, count, buffer) < 0) {
                throw h5_error("Error updating HDF5 attribute");
            }
            return;
        }
    }

    // Prepare the replacement while the existing attribute remains accessible.
    const auto [staged, backup] = unused_attribute_names(object);
    initialize_attribute(object, staged, datatype, space.get(), creation, count, buffer);
    install_replacement_attribute(object, name, staged, backup);
}

std::optional<std::vector<hsize_t>> dataspace_shape(hid_t space, bool maximum) {
    switch (h5_call(H5Sget_simple_extent_type, space)) {
        case H5S_NULL:
            return std::nullopt;
        case H5S_SCALAR:
            return std::vector<hsize_t>();
        case H5S_SIMPLE: {
            const auto rank = h5_check("Error reading HDF5 dataspace rank", H5Sget_simple_extent_ndims,
                                       space);
            std::vector<hsize_t> dimensions(rank);
            h5_check("Error reading HDF5 dataspace dimensions", H5Sget_simple_extent_dims, space,
                     maximum ? nullptr : dimensions.data(), maximum ? dimensions.data() : nullptr);
            return dimensions;
        }
        default:
            throw h5_error("Error identifying HDF5 dataspace");
    }
}

std::vector<H5Filter> filters(hid_t plist) {
    const auto count = h5_check("Error reading HDF5 filter pipeline", H5Pget_nfilters, plist);
    std::vector<H5Filter> result;
    result.reserve(count);
    for (int i = 0; i < count; ++i) {
        result.push_back(filter_at(plist, i));
    }
    return result;
}

bool tracks_attribute_creation_order(hid_t plist) {
    unsigned flags;
    h5_check("Error reading HDF5 attribute creation order flags", H5Pget_attr_creation_order, plist,
             &flags);
    return (flags & H5P_CRT_ORDER_TRACKED) != 0;
}

} // namespace detail

std::vector<std::string> H5Group::keys() const {
    Names output;
    const auto status =
        h5_call(iterate_links, id(), H5_INDEX_NAME, H5_ITER_INC, nullptr, collect_link, &output);
    return output.result(status);
}

std::variant<H5Group, H5Dataset> H5Group::at(const std::string& path) const {
    if (path.empty() || path.find('\0') != path.npos) {
        throw std::out_of_range("No such HDF5 object");
    }

    const bool absolute = path.front() == '/';
    std::string current_name = absolute ? "/" : name();
    constexpr auto group_error = "Error opening HDF5 group";
    H5GroupHandle parent(h5_check(group_error, H5Gopen2, id(), absolute ? "/" : ".", H5P_DEFAULT));
    const auto parts = path_components(path);
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto& part = parts[i];
        const auto exists = h5_check("Error checking HDF5 link", H5Lexists, parent.get(),
                                     part.c_str(), H5P_DEFAULT);
        if (exists == 0) {
            throw std::out_of_range("No such HDF5 object");
        }
        LinkInfo link;
        h5_check("Error identifying HDF5 link", get_link_info, parent.get(), part.c_str(), &link,
                 H5P_DEFAULT);
        if (link.type != H5L_TYPE_HARD) {
            throw std::out_of_range("No such HDF5 object");
        }

        if (current_name.size() > 1) {
            current_name += '/';
        }
        current_name += part;
        const auto type = object_type(parent.get(), part.c_str());
        if (type == H5O_TYPE_GROUP) {
            parent = H5GroupHandle(h5_check(group_error, H5Gopen2, parent.get(), part.c_str(),
                                           H5P_DEFAULT));
        } else if (type == H5O_TYPE_DATASET && i + 1 == parts.size()) {
            H5DatasetHandle dataset(h5_check("Error opening HDF5 dataset", H5Dopen2, parent.get(),
                                             part.c_str(), H5P_DEFAULT));
            return H5Dataset(std::move(dataset), std::move(current_name), writable());
        } else {
            throw std::out_of_range("No such HDF5 object");
        }
    }
    return H5Group(std::move(parent), std::move(current_name), writable());
}

H5Group H5Group::create_group(const std::string& path) const {
    require_writable();
    const auto [parent, child] = creation_parent(*this, path);
    auto full_path = child_path(parent.name(), child);
    const auto properties = utf8_properties(child, H5P_LINK_CREATE);
    const auto group = h5_check("Error creating HDF5 group", H5Gcreate2, parent.id(), child.c_str(),
                                properties ? properties.get() : H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    return H5Group(H5GroupHandle(group), std::move(full_path), writable());
}

H5Dataset H5Group::create_dataset(const std::string& path, hid_t datatype,
                                  const std::vector<hsize_t>& shape, const void* buffer) const {
    require_writable();
    const auto count = validate_write_buffer(datatype, shape, buffer);
    const auto [parent, child] = creation_parent(*this, path);
    auto full_path = child_path(parent.name(), child);
    const auto exists = h5_check("Error checking HDF5 link", H5Lexists, parent.id(), child.c_str(),
                                 H5P_DEFAULT);
    if (exists > 0) {
        throw std::runtime_error("HDF5 link already exists");
    }
    const auto space = fixed_dataspace(shape);
    const auto properties = utf8_properties(child, H5P_LINK_CREATE);

    const auto dataset = h5_check("Error creating HDF5 dataset", H5Dcreate_anon, parent.id(),
                                  datatype, space.get(), H5P_DEFAULT, H5P_DEFAULT);
    H5DatasetHandle created(dataset);

    // Link only after the initial write succeeds, so failures leave no partial dataset.
    if (count != 0) {
        h5_check("Error writing HDF5 dataset", H5Dwrite, created.get(), datatype, H5S_ALL, H5S_ALL,
                 H5P_DEFAULT, buffer);
    }
    h5_check("Error linking HDF5 dataset", H5Olink, created.get(), parent.id(), child.c_str(),
             properties ? properties.get() : H5P_DEFAULT, H5P_DEFAULT);
    return H5Dataset(std::move(created), std::move(full_path), writable());
}

std::string H5Group::identity() const {
#if H5_VERSION_GE(1, 12, 0)
    H5O_info2_t info;
    h5_check("Error identifying HDF5 group", H5Oget_info3, id(), &info, H5O_INFO_BASIC);
    char* value = nullptr;
    const auto status = h5_call(H5Otoken_to_str, id(), &info.token, &value);
    const std::unique_ptr<char, decltype(&H5free_memory)> token(value, H5free_memory);
    if (status < 0 || !token) {
        throw h5_error("Error identifying HDF5 group token");
    }
    return token.get();
#else
    H5O_info_t info;
#if H5_VERSION_GE(1, 10, 3)
    h5_check("Error identifying HDF5 group", H5Oget_info2, id(), &info, H5O_INFO_BASIC);
#else
    h5_check("Error identifying HDF5 group", H5Oget_info, id(), &info);
#endif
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
    h5_check("Error reading HDF5 link creation order flags", H5Pget_link_creation_order,
             creation_plist().get(), &flags);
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
    const auto rank = h5_check("Error reading HDF5 chunk dimensions", H5Pget_chunk, plist.get(),
                                H5S_MAX_RANK, dimensions.data());
    if (rank > H5S_MAX_RANK) {
        throw std::runtime_error("Error reading HDF5 chunk dimensions");
    }
    dimensions.resize(rank);
    return dimensions;
}

hsize_t H5Dataset::storage_size() const {
    const auto size = h5_call(H5Dget_storage_size, id());
    if (size == 0 && H5Eget_num(H5E_DEFAULT) > 0) {
        throw h5_error("Error reading HDF5 dataset storage size");
    }
    return size;
}

H5Type H5Dataset::dtype() const {
    auto type = open_datatype();
    const auto committed = h5_check("Error identifying HDF5 dataset datatype", H5Tcommitted,
                                     type.get());
    if (committed) {
        // A transient copy allows the file to close while the datatype is still in use.
        return H5Type(h5_check("Error copying HDF5 dataset datatype", H5Tcopy, type.get()));
    }
    return H5Type(type.release());
}

H5DatatypeHandle H5Dataset::open_datatype() const {
    return H5DatatypeHandle(h5_check("Error opening HDF5 dataset datatype", H5Dget_type, id()));
}

H5DataspaceHandle H5Dataset::open_dataspace() const {
    return H5DataspaceHandle(h5_check("Error opening HDF5 dataset dataspace", H5Dget_space, id()));
}

void H5Dataset::read(hid_t memory_type, void* buffer, hid_t transfer) const {
    read(memory_type, buffer, H5S_ALL, H5S_ALL, transfer);
}

void H5Dataset::read(hid_t memory_type, void* buffer, hid_t memory_space,
                     hid_t file_space, hid_t transfer) const {
    if (h5_call(H5Dread, id(), memory_type, memory_space, file_space, transfer, buffer) < 0) {
        throw h5_error("Error reading HDF5 dataset " + name());
    }
}

} // namespace awkwardh5
