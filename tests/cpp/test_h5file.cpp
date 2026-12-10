#include <catch2/catch_test_macros.hpp>
#include "awkwardh5/h5file.h"
#include "test_utils.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

using awkwardh5::H5Dataset;
using awkwardh5::H5File;

namespace {

struct TemporaryDirectory {
    std::filesystem::path path = std::filesystem::temp_directory_path()
        / ("awkwardh5-create-" + std::to_string(std::random_device{}()));

    TemporaryDirectory() {
        REQUIRE(std::filesystem::create_directory(path));
    }

    ~TemporaryDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

} // namespace

TEST_CASE("H5File_open") {
    std::string dir = test_data();
    std::string path = dir + "/simple.h5";

    H5File file;
    CHECK(static_cast<bool>(file) == false);

    file.open(path);
    CHECK(static_cast<bool>(file) == true);

    file.close();
    CHECK(static_cast<bool>(file) == false);
}

TEST_CASE("H5File explores the root and a dataset") {
    H5File file;
    file.open(test_data() + "/simple.h5");
    const auto root = file.root();
    CHECK(root.name() == "/");
    CHECK(root.keys() == std::vector<std::string>{"data"});
    CHECK_THROWS_AS(root.at("missing"), std::out_of_range);

    const auto child = root.at("/data");
    REQUIRE(std::holds_alternative<H5Dataset>(child));
    const auto& dataset = std::get<H5Dataset>(child);
    CHECK(dataset.name() == "/data");
    const auto shape = dataset.shape();
    REQUIRE(shape.has_value());
    CHECK(*shape == std::vector<hsize_t>{10});

    const auto names = dataset.attribute_names();
    CHECK(std::find(names.begin(), names.end(), "offset") != names.end());
    CHECK_THROWS_AS(dataset.open_attribute("missing"), std::out_of_range);

    file.close();
    const auto attribute = dataset.open_attribute("offset");
    std::int32_t offset = 0;
    REQUIRE(H5Aread(attribute.get(), H5T_NATIVE_INT32, &offset) >= 0);
    CHECK(offset == -5);
}

TEST_CASE("H5Dataset reads all values into the requested memory type") {
    H5File file;
    file.open(test_data() + "/simple.h5");
    const auto child = file.root().at("/data");
    const auto& dataset = std::get<H5Dataset>(child);
    file.close();

    std::array<std::int32_t, 10> values{};
    dataset.read(H5T_NATIVE_INT32, values.data());
    CHECK(values == std::array<std::int32_t, 10>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
}

TEST_CASE("H5File exposes group and dataset creation metadata") {
    H5File file;
    file.open(test_data() + "/simple.h5");
    const auto root = file.root();
    const auto child = root.at("/data");
    const auto& dataset = std::get<H5Dataset>(child);
    file.close();

    CHECK(root.nlinks() == 1);
    CHECK_FALSE(root.tracks_link_creation_order());
    CHECK_FALSE(root.tracks_attribute_creation_order());
    CHECK(root.filters().empty());

    CHECK(dataset.layout() == H5D_CONTIGUOUS);
    CHECK_FALSE(dataset.chunks().has_value());
    const auto maxshape = dataset.maxshape();
    REQUIRE(maxshape.has_value());
    CHECK(*maxshape == std::vector<hsize_t>{10});
    CHECK(dataset.storage_size() == 10 * sizeof(std::int64_t));
    CHECK_FALSE(dataset.tracks_attribute_creation_order());
    CHECK(dataset.filters().empty());
}

TEST_CASE("H5Dataset reads a strided file selection into compact memory") {
    H5File file;
    file.open(test_data() + "/simple.h5");
    const auto child = file.root().at("/data");
    const auto& dataset = std::get<H5Dataset>(child);
    file.close();

    const auto file_space = dataset.open_dataspace();
    const hsize_t start = 2;
    const hsize_t stride = 3;
    const hsize_t count = 3;
    REQUIRE(H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, &start, &stride, &count,
                                nullptr) >= 0);
    const awkwardh5::H5DataspaceHandle memory_space(H5Screate_simple(1, &count, nullptr));
    std::array<std::int32_t, 10> values;
    values.fill(-1);
    dataset.read(H5T_NATIVE_INT32, values.data(), memory_space.get(), file_space.get());
    CHECK(values == std::array<std::int32_t, 10>{2, 5, 8, -1, -1, -1, -1, -1, -1, -1});
}

TEST_CASE("H5File creates and reopens fixed-size numeric datasets") {
    const TemporaryDirectory directory;
    const auto path = (directory.path / "new.h5").string();
    const std::array<std::int16_t, 6> values{-3, 5, 7, 11, -13, 17};
    const std::vector<hsize_t> shape{2, 3};
    H5File file;

    file.create(path);
    {
        const auto group = file.root().create_group("run");
        const hsize_t large_extent = hsize_t{1} << 32;
        CHECK_THROWS(group.create_dataset("invalid", H5T_NATIVE_INT16,
                                          {large_extent, large_extent}, nullptr));
        CHECK(group.keys().empty());
        const auto dataset = group.create_dataset("samples", H5T_NATIVE_INT16, shape,
                                                  values.data());
        CHECK(group.name() == "/run");
        CHECK(dataset.name() == "/run/samples");
        CHECK(dataset.shape() == shape);
        CHECK(dataset.maxshape() == shape);

        file.close();
        std::array<std::int16_t, 6> actual{};
        dataset.read(H5T_NATIVE_INT16, actual.data());
        CHECK(actual == values);
    }

    file.open(path, H5F_ACC_RDWR);
    CHECK(file.root().create_group("additional").name() == "/additional");
    file.close();

    file.open(path);
    {
        const auto root = file.root();
        CHECK(root.keys() == std::vector<std::string>{"additional", "run"});
        const auto child = root.at("run/samples");
        const auto& dataset = std::get<H5Dataset>(child);
        std::array<std::int16_t, 6> actual{};
        dataset.read(H5T_NATIVE_INT16, actual.data());
        CHECK(actual == values);
    }
    file.close();

    file.create(path);
    CHECK(file.root().keys().empty());
}
