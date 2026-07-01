#include <catch2/catch_test_macros.hpp>
#include <hdf5.h>
#include "awkwardh5/h5type.h"

#include "test_utils.h"

TEST_CASE("H5Type_simple") {
    std::string dir = test_data(); 
    std::string path = dir + "/simple.h5";

    auto file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    CHECK(file != H5I_INVALID_HID);

    auto dataset = H5Dopen(file, "/data", H5P_DEFAULT);
    CHECK(dataset != H5I_INVALID_HID);

    auto dtype = H5Dget_type(dataset);
    CHECK(dtype != H5I_INVALID_HID);

    awkwardh5::H5Type type{dtype};
    // dataset should be int64 = 8 bytes
    CHECK(type.get_size() == 8);
}
