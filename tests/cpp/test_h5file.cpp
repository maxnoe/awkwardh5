#include <catch2/catch_test_macros.hpp>
#include "awkwardh5/h5file.h"
#include "test_utils.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

using awkwardh5::H5Dataset;
using awkwardh5::H5File;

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
