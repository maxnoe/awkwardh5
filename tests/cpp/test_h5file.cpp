#include <catch2/catch_test_macros.hpp>
#include "awkwardh5/h5file.h"


using awkwardh5::H5File;


#include "test_utils.h"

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
