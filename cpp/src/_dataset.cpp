#include "_dataset.h"
#include "_conversion.h"

#include <pybind11/numpy.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <unordered_set>

namespace py = pybind11;

namespace awkwardh5 {
namespace {

using detail::h5_call;
using detail::h5_check;

constexpr auto max_buffer_size = static_cast<size_t>(PY_SSIZE_T_MAX);

size_t checked_product(size_t count, size_t width) {
    if (width != 0 && count > max_buffer_size / width) {
        throw std::overflow_error("HDF5 dataset is too large");
    }
    return count * width;
}

size_t aligned_offset(size_t offset, size_t alignment) {
    const auto remainder = offset % alignment;
    const auto padding = remainder == 0 ? 0 : alignment - remainder;
    if (padding > max_buffer_size - offset) {
        throw std::overflow_error("HDF5 dataset is too large");
    }
    return offset + padding;
}

[[noreturn]] void unsupported_datatype() {
    PyErr_SetString(PyExc_NotImplementedError, "Unsupported HDF5 dataset datatype");
    throw py::error_already_set();
}

py::array numeric_buffer(const detail::NativeNumericType& type, size_t count) {
    const py::dtype dtype(type.numpy_name);
    checked_product(count, dtype.itemsize());
    return py::array(dtype, py::array::ShapeContainer{static_cast<py::ssize_t>(count)});
}

// HDF5 can allocate variable-length data before a read fails. Track allocations
// separately from the result buffer, which may only have been partly populated.
class VariableLengthMemory {
public:
    explicit VariableLengthMemory(bool enabled) {
        if (!enabled) {
            return;
        }
        transfer_ = H5PropertyListHandle(h5_check("Error creating HDF5 dataset transfer properties",
                                                  H5Pcreate, H5P_DATASET_XFER));
        h5_check("Error setting HDF5 variable-length memory manager", H5Pset_vlen_mem_manager,
                 transfer_.get(), allocate, this, release, this);
    }

    ~VariableLengthMemory() {
        for (auto* ptr : allocations_) {
            std::free(ptr);
        }
    }

    VariableLengthMemory(const VariableLengthMemory&) = delete;
    VariableLengthMemory& operator=(const VariableLengthMemory&) = delete;

    hid_t transfer() const { return transfer_ ? transfer_.get() : H5P_DEFAULT; }

private:
    static void* allocate(size_t size, void* context) noexcept {
        auto* ptr = std::malloc(size == 0 ? 1 : size);
        if (ptr != nullptr) {
            try {
                static_cast<VariableLengthMemory*>(context)->allocations_.insert(ptr);
            } catch (...) {
                std::free(ptr);
                return nullptr;
            }
        }
        return ptr;
    }

    static void release(void* ptr, void* context) noexcept {
        auto& allocations = static_cast<VariableLengthMemory*>(context)->allocations_;
        if (allocations.erase(ptr) != 0) {
            std::free(ptr);
        }
    }

    std::unordered_set<void*> allocations_;
    H5PropertyListHandle transfer_;
};

struct DatasetReader {
    const H5Dataset& dataset;
    H5DataspaceHandle file_space;
    H5DataspaceHandle memory_space;

    void read(hid_t type, void* buffer, hid_t transfer = H5P_DEFAULT) const {
        if (memory_space) {
            dataset.read(type, buffer, memory_space.get(), file_space.get(), transfer);
        } else {
            dataset.read(type, buffer, transfer);
        }
    }
};

struct Layouts {
    py::module_ awkward = py::module_::import("awkward");
    py::object contents = awkward.attr("contents");

    py::object numeric(const py::array& values) const {
        return contents.attr("NumpyArray")(values);
    }

    py::object regular(py::object content, const std::vector<hsize_t>& shape) const {
        for (auto extent = shape.rbegin(); extent != shape.rend(); ++extent) {
            content = contents.attr("RegularArray")(content, *extent);
        }
        return content;
    }

    py::object lists(const py::array_t<int64_t>& offsets, const py::object& content,
                     const py::object& parameters = py::none()) const {
        return contents.attr("ListOffsetArray")(awkward.attr("index").attr("Index64")(offsets),
                                                content, py::arg("parameters") = parameters);
    }
};

template <typename SizeAt>
py::array_t<int64_t> list_offsets(size_t count, SizeAt size_at) {
    checked_product(count + 1, sizeof(int64_t));
    py::array_t<int64_t> offsets(static_cast<py::ssize_t>(count + 1));
    auto* data = offsets.mutable_data();
    data[0] = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto size = size_at(i);
        if (size > max_buffer_size - static_cast<size_t>(data[i])) {
            throw std::overflow_error("HDF5 dataset is too large");
        }
        data[i + 1] = data[i] + static_cast<int64_t>(size);
    }
    return offsets;
}

template <typename DataAt, typename SizeOf>
py::object string_layout(const Layouts& layouts, size_t count, DataAt data_at, SizeOf size_of) {
    const auto offsets = list_offsets(count, [&](size_t i) { return size_of(data_at(i)); });
    const auto* positions = offsets.data();
    py::array_t<uint8_t> bytes(static_cast<py::ssize_t>(positions[count]));
    auto* data = bytes.mutable_data();
    for (size_t i = 0; i < count; ++i) {
        const auto size = positions[i + 1] - positions[i];
        if (size != 0) {
            std::memcpy(data + positions[i], data_at(i), size);
        }
    }
    const auto characters = layouts.contents.attr("NumpyArray")(
        bytes, py::arg("parameters") = py::dict(py::arg("__array__") = "char"));
    return layouts.lists(offsets, characters, py::dict(py::arg("__array__") = "string"));
}

bool variable_string(hid_t type) {
    constexpr auto context = "Error identifying HDF5 string datatype";
    const auto encoding = h5_check(context, H5Tget_cset, type);
    const auto variable = h5_check(context, H5Tis_variable_str, type);
    if (encoding != H5T_CSET_ASCII && encoding != H5T_CSET_UTF8) {
        unsupported_datatype();
    }
    return variable > 0;
}

H5T_str_t string_padding(hid_t type) {
    const auto padding = h5_check("Error identifying HDF5 fixed string padding", H5Tget_strpad, type);
    if (padding != H5T_STR_NULLTERM && padding != H5T_STR_NULLPAD && padding != H5T_STR_SPACEPAD) {
        unsupported_datatype();
    }
    return padding;
}

struct NumericListType {
    detail::NativeNumericType numeric;
    std::vector<hsize_t> item_shape;
    size_t elements_per_item = 1;
};

template <typename ValueAt>
py::object numeric_list_layout(const Layouts& layouts, const NumericListType& type,
                               size_t count, ValueAt value_at) {
    const auto offsets = list_offsets(count, [&](size_t i) { return value_at(i).len; });
    const auto* positions = offsets.data();
    const auto items = static_cast<size_t>(positions[count]);
    auto data = numeric_buffer(type.numeric, checked_product(items, type.elements_per_item));
    auto* output = static_cast<char*>(data.mutable_data());
    const auto width = checked_product(type.elements_per_item, data.itemsize());
    for (size_t i = 0; i < count; ++i) {
        const auto value = value_at(i);
        if (value.len != 0) {
            std::memcpy(output + positions[i] * width, value.p, value.len * width);
        }
    }
    return layouts.lists(offsets, layouts.regular(layouts.numeric(data), type.item_shape));
}

std::vector<int> compound_member_indices(hid_t type,
                                         const std::optional<std::vector<std::string>>& fields) {
    if (fields) {
        std::vector<int> indices;
        indices.reserve(fields->size());
        for (const auto& name : *fields) {
            int index = -1;
            if (name.find('\0') == std::string::npos) {
                index = h5_call(H5Tget_member_index, type, name.c_str());
            }
            if (index < 0) {
                PyErr_SetObject(PyExc_KeyError, detail::decode_string(name).ptr());
                throw py::error_already_set();
            }
            indices.push_back(index);
        }
        return indices;
    }
    const auto nfields = h5_check("Error reading HDF5 compound datatype", H5Tget_nmembers, type);
    std::vector<int> indices(nfields);
    std::iota(indices.begin(), indices.end(), 0);
    return indices;
}

struct ElementType {
    struct Field;

    H5DatatypeHandle owned_type;
    std::optional<detail::NativeNumericType> numeric;
    std::optional<NumericListType> list;
    std::vector<Field> fields;
    size_t element_width = 0;
    size_t alignment = 1;
    H5T_str_t padding = H5T_STR_ERROR;
    bool variable_string = false;
    bool contains_vlen = false;
    std::vector<hsize_t> shape;
    size_t elements_per_value = 1;

    hid_t id() const { return owned_type ? owned_type.get() : numeric->id; }
    size_t width() const {
        const auto width = checked_product(elements_per_value, element_width);
        if (width == 0 || detail::h5_type_size(id()) != width) {
            throw std::runtime_error("Invalid HDF5 memory datatype size");
        }
        return width;
    }
};

struct ElementType::Field {
    std::string name;
    size_t offset;
    ElementType type;
};

std::optional<detail::NativeNumericType> element_numeric_type(hid_t type, H5T_class_t kind) {
    if (kind != H5T_BITFIELD) {
        return detail::native_numeric_type(type);
    }

    // Keep the HDF5 bitfield class for conversion and expose its bits as an unsigned value.
    const auto width = detail::h5_type_size(type);
    if (detail::h5_type_precision(type) != width * CHAR_BIT ||
        h5_check("Error reading HDF5 datatype bit offset", H5Tget_offset, type) != 0) {
        return std::nullopt;
    }
    switch (width) {
        case 1: return detail::NativeNumericType{H5T_NATIVE_B8, "uint8"};
        case 2: return detail::NativeNumericType{H5T_NATIVE_B16, "uint16"};
        case 4: return detail::NativeNumericType{H5T_NATIVE_B32, "uint32"};
        case 8: return detail::NativeNumericType{H5T_NATIVE_B64, "uint64"};
        default: return std::nullopt;
    }
}

ElementType compound_type(hid_t type, const std::optional<std::vector<std::string>>& fields);

ElementType element_type(H5DatatypeHandle type) {
    const auto kind = h5_check("Error identifying HDF5 datatype class", H5Tget_class, type.get());
    if (kind == H5T_COMPOUND) {
        return compound_type(type.get(), std::nullopt);
    }
    if (kind == H5T_ARRAY) {
        const auto shape = detail::array_shape(type.get());
        auto base = element_type(H5DatatypeHandle(
            h5_check("Error opening HDF5 base datatype", H5Tget_super, type.get())));
        for (const auto extent : shape) {
            if (extent > max_buffer_size) {
                throw std::overflow_error("HDF5 array datatype dimension is too large");
            }
            base.elements_per_value = checked_product(base.elements_per_value, extent);
        }
        // HDF5 can wrap the byte size of an array even when its element count fits.
        checked_product(base.elements_per_value, base.element_width);
        // Keep the nesting of the HDF5 memory type for conversion, even though
        // the Awkward layout uses one regular axis for each dimension.
        base.owned_type = H5DatatypeHandle(h5_check("Error creating HDF5 array memory datatype",
            H5Tarray_create2, base.id(), static_cast<unsigned>(shape.size()), shape.data()));
        base.shape.insert(base.shape.begin(), shape.begin(), shape.end());
        return base;
    }
    ElementType member;
    if (kind == H5T_VLEN) {
        auto base = element_type(H5DatatypeHandle(
            h5_check("Error opening HDF5 base datatype", H5Tget_super, type.get())));
        if (!base.numeric) {
            unsupported_datatype();
        }
        member.owned_type = H5DatatypeHandle(h5_check("Error creating HDF5 variable-length memory datatype",
                                                      H5Tvlen_create, base.id()));
        member.list = NumericListType{*base.numeric, std::move(base.shape), base.elements_per_value};
        member.element_width = sizeof(hvl_t);
        member.alignment = alignof(hvl_t);
        member.contains_vlen = true;
        return member;
    }
    if (const auto numeric = element_numeric_type(type.get(), kind)) {
        member.numeric = numeric;
        member.element_width = detail::h5_type_size(numeric->id);
        member.alignment = member.element_width;
        return member;
    }
    if (kind != H5T_STRING) {
        unsupported_datatype();
    }
    member.variable_string = variable_string(type.get());
    if (member.variable_string) {
        member.element_width = sizeof(char*);
        member.alignment = alignof(const char*);
        member.contains_vlen = true;
    } else {
        member.element_width = detail::h5_type_size(type.get());
        member.padding = string_padding(type.get());
    }
    member.owned_type = std::move(type);
    return member;
}

ElementType compound_type(hid_t type, const std::optional<std::vector<std::string>>& fields) {
    const auto indices = compound_member_indices(type, fields);
    ElementType record;
    record.fields.reserve(indices.size());
    for (const auto i : indices) {
        auto member = element_type(H5DatatypeHandle(
            h5_check("Error opening HDF5 compound field datatype", H5Tget_member_type, type, i)));
        const std::unique_ptr<char, decltype(&H5free_memory)> name(
            h5_check("Error reading HDF5 compound field name", H5Tget_member_name, type, i),
            H5free_memory);
        const auto offset = aligned_offset(record.element_width, member.alignment);
        const auto width = member.width();
        if (width > max_buffer_size - offset) {
            throw std::overflow_error("HDF5 dataset is too large");
        }
        record.element_width = offset + width;
        record.alignment = std::max(record.alignment, member.alignment);
        record.contains_vlen = record.contains_vlen || member.contains_vlen;
        record.fields.push_back({name.get(), offset, std::move(member)});
    }
    // Use aligned positions and stride for nested fields and consecutive records.
    record.element_width = aligned_offset(record.element_width, record.alignment);
    constexpr auto context = "Error creating HDF5 compound memory datatype";
    record.owned_type = H5DatatypeHandle(h5_check(context, H5Tcreate, H5T_COMPOUND, record.element_width));
    for (const auto& member : record.fields) {
        h5_check(context, H5Tinsert, record.id(), member.name.c_str(), member.offset, member.type.id());
    }
    return record;
}

// Values within each fixed-size array are contiguous, while arrays can be
// separated by other fields in the enclosing record.
struct BufferedValues {
    const char* data;
    size_t stride;
    size_t offset = 0;
    const BufferedValues* parent = nullptr;
    size_t elements_per_value = 1;

    const char* operator()(size_t i) const {
        if (parent) {
            return (*parent)(i / elements_per_value) + (i % elements_per_value) * stride + offset;
        }
        return data + i * stride + offset;
    }
};

py::object buffered_element_layout(const Layouts& layouts, const ElementType& type,
                                   size_t count, const BufferedValues& values) {
    const auto elements = checked_product(count, type.elements_per_value);
    const auto element_at = type.elements_per_value == 1
        ? values
        : BufferedValues{nullptr, type.element_width, 0, &values, type.elements_per_value};
    py::object content;
    if (!type.fields.empty()) {
        py::list columns;
        py::list names;
        for (const auto& member : type.fields) {
            auto member_values = element_at;
            member_values.offset += member.offset;
            columns.append(buffered_element_layout(layouts, member.type, elements, member_values));
            names.append(detail::decode_string(member.name));
        }
        content = layouts.contents.attr("RecordArray")(columns, names, elements);
    } else if (type.numeric) {
        auto data = numeric_buffer(*type.numeric, elements);
        auto* output = static_cast<char*>(data.mutable_data());
        const auto width = type.elements_per_value * type.element_width;
        for (size_t i = 0; i < count; ++i) {
            std::memcpy(output + i * width, values(i), width);
        }
        content = layouts.numeric(data);
    } else if (type.list) {
        content = numeric_list_layout(layouts, *type.list, elements, [&](size_t i) {
            hvl_t value;
            std::memcpy(&value, element_at(i), sizeof(value));
            return value;
        });
    } else if (type.variable_string) {
        const auto data_at = [&](size_t i) {
            const char* value;
            std::memcpy(&value, element_at(i), sizeof(value));
            return value;
        };
        content = string_layout(layouts, elements, data_at, [](const char* value) {
            return value == nullptr ? 0 : std::strlen(value);
        });
    } else {
        content = string_layout(layouts, elements, element_at, [&](const char* value) {
            return detail::unpad_string({value, type.element_width}, type.padding).size();
        });
    }
    return layouts.regular(std::move(content), type.shape);
}

py::object read_numeric_elements(const Layouts& layouts, const DatasetReader& reader,
                                 const ElementType& type, const ElementType& memory_type,
                                 size_t count) {
    const auto width = memory_type.width();
    auto data = numeric_buffer(*type.numeric, checked_product(count, type.elements_per_value));
    if (width != checked_product(type.elements_per_value, data.itemsize())) {
        throw std::runtime_error("Invalid HDF5 memory datatype size");
    }
    if (count != 0) {
        reader.read(memory_type.id(), data.mutable_data());
    }
    return layouts.regular(layouts.numeric(data), type.shape);
}

py::object read_elements(const Layouts& layouts, const DatasetReader& reader,
                         const ElementType& type, size_t count) {
    if (type.numeric) {
        return read_numeric_elements(layouts, reader, type, type, count);
    }
    const auto width = type.width();
    std::vector<char> values(checked_product(count, width));
    VariableLengthMemory memory(count != 0 && type.contains_vlen);
    if (count != 0) {
        reader.read(type.id(), values.data(), memory.transfer());
    }
    return buffered_element_layout(layouts, type, count, {values.data(), width});
}

py::object read_flat_layout(const Layouts& layouts, const DatasetReader& reader, H5DatatypeHandle type,
                            size_t count, const std::optional<std::vector<std::string>>& fields,
                            bool single_field) {
    const auto type_class = h5_check("Error identifying HDF5 datatype class", H5Tget_class, type.get());
    if (fields && type_class != H5T_COMPOUND) {
        throw py::type_error("fields can only be selected from a compound dataset");
    }
    switch (type_class) {
        case H5T_INTEGER:
        case H5T_FLOAT:
        case H5T_STRING:
        case H5T_ARRAY:
        case H5T_VLEN:
            return read_elements(layouts, reader, element_type(std::move(type)), count);
        case H5T_COMPOUND: {
            const auto record = compound_type(type.get(), fields);
            if (fields && record.fields.size() == 1) {
                const auto& member = record.fields.front();
                if (member.type.numeric && member.offset == 0) {
                    // The one-member memory compound writes consecutive numeric values.
                    auto column = read_numeric_elements(layouts, reader, member.type, record, count);
                    if (single_field) {
                        return column;
                    }
                    return layouts.contents.attr("RecordArray")(
                        py::make_tuple(column), py::make_tuple(detail::decode_string(member.name)), count);
                }
            }
            auto result = read_elements(layouts, reader, record, count);
            if (single_field) {
                return result.attr("content")(0);
            }
            return result;
        }
        default:
            unsupported_datatype();
    }
}

} // namespace

py::object read_dataset(const H5Dataset& dataset,
                        const std::optional<DatasetSelection>& selection,
                        const std::optional<std::vector<std::string>>& fields,
                        bool single_field) {
    DatasetReader reader{dataset, dataset.open_dataspace(), {}};
    const auto shape = detail::dataspace_shape(reader.file_space.get());
    if (!shape && !selection && !fields) {
        return py::none();
    }
    if ((fields && fields->empty()) || (single_field && (!fields || fields->size() != 1))) {
        throw py::value_error("invalid compound field selection");
    }

    std::vector<hsize_t> result_shape;
    std::vector<hsize_t> starts, strides, counts;
    if (selection) {
        if (!shape || selection->size() != shape->size()) {
            throw py::index_error("dataset selection rank does not match the dataspace");
        }
        for (size_t i = 0; i < selection->size(); ++i) {
            const auto [start, stride, count, keep] = (*selection)[i];
            const auto extent = (*shape)[i];
            if (stride == 0 || (!keep && count != 1) || start > extent ||
                (count != 0 && (start == extent || count - 1 > (extent - 1 - start) / stride))) {
                throw py::index_error("dataset selection is outside the dataspace");
            }
            starts.push_back(start);
            strides.push_back(stride);
            counts.push_back(count);
            if (keep) {
                result_shape.push_back(count);
            }
        }
    } else if (shape) {
        result_shape = *shape;
    }

    // The prefix length determines the number of empty lists along a zero axis.
    std::vector<size_t> prefix_lengths{1};
    for (const auto extent : result_shape) {
        if (extent > max_buffer_size) {
            throw std::overflow_error("HDF5 dataset dimension is too large");
        }
        prefix_lengths.push_back(checked_product(prefix_lengths.back(), extent));
    }
    const auto count = shape ? prefix_lengths.back() : 0;
    if (selection && !selection->empty() && count != 0) {
        h5_check("Error selecting HDF5 dataset hyperslab", H5Sselect_hyperslab, reader.file_space.get(),
                 H5S_SELECT_SET, starts.data(), strides.data(), counts.data(), nullptr);
        const auto memory_extent = static_cast<hsize_t>(count);
        reader.memory_space = H5DataspaceHandle(h5_check("Error creating HDF5 dataset memory dataspace",
                                                         H5Screate_simple, 1, &memory_extent, nullptr));
    }

    const Layouts layouts;
    auto layout = read_flat_layout(layouts, reader, dataset.open_datatype(), count, fields, single_field);
    if (!shape) {
        return py::none();
    }
    for (size_t i = result_shape.size(); i > 1; --i) {
        layout = layouts.contents.attr("RegularArray")(layout, result_shape[i - 1], prefix_lengths[i - 1]);
    }
    return layouts.awkward.attr("Array")(layout);
}

} // namespace awkwardh5
