#include <catch2/catch_test_macros.hpp>
#include <hdf5.h>
#include <variant>

#include "awkwardh5/h5file.h"
#include "awkwardh5/h5type.h"
#include "test_utils.h"

TEST_CASE("H5Type outlives its dataset and file") {
    const awkwardh5::H5Type type = [] {
        awkwardh5::H5File file;
        file.open(test_data() + "/simple.h5");
        const auto child = file.root().at("data");
        REQUIRE(std::holds_alternative<awkwardh5::H5Dataset>(child));
        return std::get<awkwardh5::H5Dataset>(child).dtype();
    }();

    CHECK(type.get_class() == H5T_INTEGER);
    CHECK(type.get_size() == 8);
}
