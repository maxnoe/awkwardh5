#include "_dataset.h"
#include "_conversion.h"

#include <pybind11/numpy.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <unordered_set>

namespace py = pybind11;

namespace awkwardh5 {
namespace {

constexpr auto max_buffer_size = static_cast<size_t>(PY_SSIZE_T_MAX);

size_t checked_product(size_t count, size_t width) {
    if (width != 0 && count > max_buffer_size / width) {
        throw std::overflow_error("HDF5 dataset is too large");
    }
    return count * width;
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
    VariableLengthMemory() : transfer_(H5Pcreate(H5P_DATASET_XFER)) {
        if (H5Pset_vlen_mem_manager(transfer_.get(), allocate, this, release, this) < 0) {
            throw std::runtime_error("Error setting HDF5 variable-length memory manager");
        }
    }

    ~VariableLengthMemory() {
        for (auto* ptr : allocations_) {
            std::free(ptr);
        }
    }

    VariableLengthMemory(const VariableLengthMemory&) = delete;
    VariableLengthMemory& operator=(const VariableLengthMemory&) = delete;

    hid_t transfer() const { return transfer_.get(); }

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

template <typename StringAt>
py::object string_layout(const Layouts& layouts, size_t count, StringAt string_at) {
    const auto offsets = list_offsets(count, [&](size_t i) { return string_at(i).size(); });
    const auto* positions = offsets.data();
    py::array_t<uint8_t> bytes(static_cast<py::ssize_t>(positions[count]));
    auto* data = bytes.mutable_data();
    for (size_t i = 0; i < count; ++i) {
        const auto value = string_at(i);
        if (!value.empty()) {
            std::memcpy(data + positions[i], value.data(), value.size());
        }
    }
    const auto characters = layouts.contents.attr("NumpyArray")(
        bytes, py::arg("parameters") = py::dict(py::arg("__array__") = "char"));
    return layouts.lists(offsets, characters, py::dict(py::arg("__array__") = "string"));
}

bool variable_string(hid_t type) {
    const auto encoding = H5Tget_cset(type);
    const auto variable = H5Tis_variable_str(type);
    if (encoding == H5T_CSET_ERROR || variable < 0) {
        throw std::runtime_error("Error identifying HDF5 string datatype");
    }
    if (encoding != H5T_CSET_ASCII && encoding != H5T_CSET_UTF8) {
        unsupported_datatype();
    }
    return variable > 0;
}

H5T_str_t string_padding(hid_t type) {
    const auto padding = H5Tget_strpad(type);
    if (padding == H5T_STR_ERROR) {
        throw std::runtime_error("Error identifying HDF5 fixed string padding");
    }
    if (padding != H5T_STR_NULLTERM && padding != H5T_STR_NULLPAD && padding != H5T_STR_SPACEPAD) {
        unsupported_datatype();
    }
    return padding;
}

py::object read_strings(const Layouts& layouts, const DatasetReader& reader, hid_t type, size_t count) {
    if (variable_string(type)) {
        checked_product(count, sizeof(char*));
        std::vector<char*> values(count, nullptr);
        VariableLengthMemory memory;
        if (count != 0) {
            reader.read(type, values.data(), memory.transfer());
        }
        return string_layout(layouts, count, [&](size_t i) -> std::string_view {
            return values[i] == nullptr ? "" : values[i];
        });
    }
    const auto width = H5Tget_size(type);
    const auto padding = string_padding(type);
    std::vector<char> values(checked_product(count, width));
    if (count != 0) {
        reader.read(type, values.data());
    }
    return string_layout(layouts, count, [&](size_t i) {
        return detail::unpad_string({values.data() + i * width, width}, padding);
    });
}

py::object read_variable_lists(const Layouts& layouts, const DatasetReader& reader, hid_t type,
                               size_t count) {
    const H5DatatypeHandle base(H5Tget_super(type));
    const auto numeric = detail::native_numeric_type(base.get());
    if (!numeric) {
        unsupported_datatype();
    }
    const H5DatatypeHandle memory_type(H5Tvlen_create(numeric->id));
    VariableLengthMemory memory;
    checked_product(count, sizeof(hvl_t));
    std::vector<hvl_t> values(count);
    if (count != 0) {
        reader.read(memory_type.get(), values.data(), memory.transfer());
    }
    const auto offsets = list_offsets(count, [&](size_t i) { return values[i].len; });
    const auto* positions = offsets.data();
    auto data = numeric_buffer(*numeric, static_cast<size_t>(positions[count]));
    auto* output = static_cast<char*>(data.mutable_data());
    const auto width = static_cast<size_t>(data.itemsize());
    for (size_t i = 0; i < count; ++i) {
        if (values[i].len != 0) {
            std::memcpy(output + positions[i] * width, values[i].p, values[i].len * width);
        }
    }
    return layouts.lists(offsets, layouts.numeric(data));
}

std::vector<int> compound_member_indices(hid_t type,
                                         const std::optional<std::vector<std::string>>& fields) {
    if (fields) {
        std::vector<int> indices;
        indices.reserve(fields->size());
        for (const auto& name : *fields) {
            int index = -1;
            if (name.find('\0') == std::string::npos) {
                H5E_BEGIN_TRY {
                    index = H5Tget_member_index(type, name.c_str());
                } H5E_END_TRY;
            }
            if (index < 0) {
                PyErr_SetObject(PyExc_KeyError, detail::decode_string(name).ptr());
                throw py::error_already_set();
            }
            indices.push_back(index);
        }
        return indices;
    }
    const auto nfields = H5Tget_nmembers(type);
    if (nfields < 0) {
        throw std::runtime_error("Error reading HDF5 compound datatype");
    }
    std::vector<int> indices(nfields);
    std::iota(indices.begin(), indices.end(), 0);
    return indices;
}

struct CompoundMemberType {
    H5DatatypeHandle owned_type;
    std::optional<detail::NativeNumericType> numeric;
    size_t element_width;
    H5T_str_t padding;
    std::vector<hsize_t> shape;
    size_t elements_per_record = 1;

    hid_t id() const { return owned_type ? owned_type.get() : numeric->id; }
};

std::optional<detail::NativeNumericType> compound_numeric_type(hid_t type, H5T_class_t kind) {
    if (kind != H5T_BITFIELD) {
        return detail::native_numeric_type(type);
    }

    // Keep the HDF5 bitfield class for conversion and expose its bits as an unsigned value.
    const auto width = H5Tget_size(type);
    if (H5Tget_precision(type) != width * CHAR_BIT || H5Tget_offset(type) != 0) {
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

CompoundMemberType compound_member_type(H5DatatypeHandle type) {
    const auto kind = H5Tget_class(type.get());
    if (kind == H5T_ARRAY) {
        const auto rank = H5Tget_array_ndims(type.get());
        if (rank < 0) {
            throw std::runtime_error("Error reading HDF5 array datatype rank");
        }
        std::vector<hsize_t> shape(rank);
        if (H5Tget_array_dims2(type.get(), shape.data()) < 0) {
            throw std::runtime_error("Error reading HDF5 array datatype dimensions");
        }
        auto base = compound_member_type(H5DatatypeHandle(H5Tget_super(type.get())));
        for (const auto extent : shape) {
            if (extent > max_buffer_size) {
                throw std::overflow_error("HDF5 array datatype dimension is too large");
            }
            base.elements_per_record = checked_product(base.elements_per_record, extent);
        }
        // Keep the nesting of the HDF5 memory type for conversion, even though
        // the Awkward layout uses one regular axis for each dimension.
        if (base.numeric) {
            base.owned_type = H5DatatypeHandle(H5Tarray_create2(base.id(), rank, shape.data()));
        } else {
            base.owned_type = std::move(type);
        }
        base.shape.insert(base.shape.begin(), shape.begin(), shape.end());
        return base;
    }
    if (const auto numeric = compound_numeric_type(type.get(), kind)) {
        return {{}, numeric, H5Tget_size(numeric->id), H5T_STR_ERROR, {}};
    }
    if (kind != H5T_STRING || variable_string(type.get())) {
        unsupported_datatype();
    }
    const auto width = H5Tget_size(type.get());
    const auto padding = string_padding(type.get());
    return {std::move(type), {}, width, padding, {}};
}

py::object read_compound(const Layouts& layouts, const DatasetReader& reader, hid_t type,
                         size_t count, const std::optional<std::vector<std::string>>& fields,
                         bool single_field) {
    const auto indices = compound_member_indices(type, fields);
    auto record_width = H5Tget_size(type);
    const H5DatatypeHandle memory_type(H5Tcreate(H5T_COMPOUND, record_width));
    size_t projected_width = 0;
    struct Field {
        size_t offset;
        size_t width;
        CompoundMemberType type;
    };
    std::vector<Field> members;
    py::list names;
    for (const auto i : indices) {
        auto member = compound_member_type(H5DatatypeHandle(H5Tget_member_type(type, i)));
        const std::unique_ptr<char, decltype(&H5free_memory)> name(
            H5Tget_member_name(type, i), H5free_memory);
        if (!name) {
            throw std::runtime_error("Error reading HDF5 compound field name");
        }
        const auto offset = fields ? projected_width : H5Tget_member_offset(type, i);
        const auto width = checked_product(member.elements_per_record, member.element_width);
        if (width == 0 || H5Tget_size(member.id()) != width) {
            throw std::runtime_error("Invalid HDF5 compound field size");
        }
        if (H5Tinsert(memory_type.get(), name.get(), offset, member.id()) < 0) {
            throw std::runtime_error("Error creating HDF5 compound memory datatype");
        }
        names.append(detail::decode_string(name.get()));
        members.push_back({offset, width, std::move(member)});
        projected_width += width;
    }
    if (fields) {
        record_width = projected_width;
        if (H5Tset_size(memory_type.get(), record_width) < 0) {
            throw std::runtime_error("Error sizing HDF5 compound memory datatype");
        }
    }

    std::vector<char> records(checked_product(count, record_width));
    if (count != 0) {
        reader.read(memory_type.get(), records.data());
    }
    py::list columns;
    for (const auto& member : members) {
        const auto input = [&](size_t i) { return records.data() + i * record_width + member.offset; };
        const auto& member_type = member.type;
        const auto elements_per_record = member_type.elements_per_record;
        const auto elements = checked_product(count, elements_per_record);
        py::object column;
        if (member_type.numeric) {
            auto data = numeric_buffer(*member_type.numeric, elements);
            auto* output = static_cast<char*>(data.mutable_data());
            for (size_t i = 0; i < count; ++i) {
                std::memcpy(output + i * member.width, input(i), member.width);
            }
            column = layouts.numeric(data);
        } else {
            column = string_layout(layouts, elements, [&](size_t i) {
                const auto* element = input(i / elements_per_record)
                                      + (i % elements_per_record) * member_type.element_width;
                return detail::unpad_string({element, member_type.element_width}, member_type.padding);
            });
        }
        for (auto extent = member_type.shape.rbegin(); extent != member_type.shape.rend(); ++extent) {
            column = layouts.contents.attr("RegularArray")(column, *extent);
        }
        columns.append(column);
    }
    if (single_field) {
        return columns[0];
    }
    return layouts.contents.attr("RecordArray")(columns, names, count);
}

py::object read_flat_layout(const Layouts& layouts, const DatasetReader& reader, hid_t type,
                            size_t count, const std::optional<std::vector<std::string>>& fields,
                            bool single_field) {
    const auto type_class = H5Tget_class(type);
    if (fields && type_class != H5T_COMPOUND) {
        throw py::type_error("fields can only be selected from a compound dataset");
    }
    if (const auto numeric = detail::native_numeric_type(type)) {
        auto data = numeric_buffer(*numeric, count);
        if (count != 0) {
            reader.read(numeric->id, data.mutable_data());
        }
        return layouts.numeric(data);
    }
    switch (type_class) {
        case H5T_STRING:
            return read_strings(layouts, reader, type, count);
        case H5T_VLEN:
            return read_variable_lists(layouts, reader, type, count);
        case H5T_COMPOUND:
            return read_compound(layouts, reader, type, count, fields, single_field);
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
        if (H5Sselect_hyperslab(reader.file_space.get(), H5S_SELECT_SET, starts.data(),
                               strides.data(), counts.data(), nullptr) < 0) {
            throw std::runtime_error("Error selecting HDF5 dataset hyperslab");
        }
        const auto memory_extent = static_cast<hsize_t>(count);
        reader.memory_space = H5DataspaceHandle(H5Screate_simple(1, &memory_extent, nullptr));
    }

    const auto type = dataset.open_datatype();
    const Layouts layouts;
    auto layout = read_flat_layout(layouts, reader, type.get(), count, fields, single_field);
    if (!shape) {
        return py::none();
    }
    for (size_t i = result_shape.size(); i > 1; --i) {
        layout = layouts.contents.attr("RegularArray")(layout, result_shape[i - 1], prefix_lengths[i - 1]);
    }
    return layouts.awkward.attr("Array")(layout);
}

} // namespace awkwardh5
