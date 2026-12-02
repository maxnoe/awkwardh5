#include <catch2/catch_test_macros.hpp>
#include <hdf5.h>

#include "awkwardh5/h5handle.h"

TEST_CASE("H5Handle constructor does not close handle on type mismatch") {
    hid_t dataspace = H5Screate(H5S_SCALAR);
    REQUIRE(dataspace >= 0);

    CHECK_THROWS_AS(awkwardh5::H5DatasetHandle(dataspace), std::runtime_error);

    CHECK(H5Iis_valid(dataspace) > 0);
    CHECK(H5Sclose(dataspace) >= 0);
}
