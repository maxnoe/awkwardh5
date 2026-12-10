#include <catch2/catch_test_macros.hpp>
#include <hdf5.h>

#include "awkwardh5/h5handle.h"

namespace {

herr_t close_selected_dataspace(hid_t id) {
    if (H5Sget_select_type(id) == H5S_SEL_NONE) {
        return -1;
    }
    return H5Sclose(id);
}

herr_t close_dataspace_then_report_error(hid_t id) {
    H5Sclose(id);
    return -1;
}

} // namespace

TEST_CASE("H5Handle can retry a failed explicit close") {
    const auto id = H5Screate(H5S_SCALAR);
    REQUIRE(id >= 0);
    awkwardh5::H5Handle<H5I_DATASPACE, close_selected_dataspace> handle(id);
    REQUIRE(H5Sselect_none(id) >= 0);

    CHECK_THROWS_AS(handle.close(), std::runtime_error);
    CHECK(handle.get() == id);
    REQUIRE(H5Sselect_all(id) >= 0);
    CHECK_NOTHROW(handle.close());
    CHECK_FALSE(handle);
    CHECK(H5Iis_valid(id) == 0);
    if (H5Iis_valid(id) > 0) {
        H5Sclose(id);
    }
}

TEST_CASE("H5Handle clears an ID invalidated by a failed close") {
    const auto id = H5Screate(H5S_SCALAR);
    REQUIRE(id >= 0);
    awkwardh5::H5Handle<H5I_DATASPACE, close_dataspace_then_report_error> handle(id);

    CHECK_THROWS_AS(handle.close(), std::runtime_error);
    CHECK_FALSE(handle);
    CHECK(H5Iis_valid(id) == 0);
    if (handle) {
        handle.release();
    }
}

TEST_CASE("H5Handle constructor does not close handle on type mismatch") {
    hid_t dataspace = H5Screate(H5S_SCALAR);
    REQUIRE(dataspace >= 0);

    CHECK_THROWS_AS(awkwardh5::H5DatasetHandle(dataspace), std::runtime_error);

    CHECK(H5Iis_valid(dataspace) > 0);
    CHECK(H5Sclose(dataspace) >= 0);
}

TEST_CASE("H5Handle reset preserves ownership for the same ID and rejects a wrong type") {
    const auto id = H5Screate(H5S_SCALAR);
    REQUIRE(id >= 0);
    awkwardh5::H5DataspaceHandle handle(id);

    SECTION("reset to the owned ID") {
        CHECK_NOTHROW(handle.reset(id));
        CHECK(handle.get() == id);
        CHECK(H5Iis_valid(id) > 0);
        if (H5Iis_valid(id) == 0) {
            handle.release();
        }
    }

    SECTION("reset to an ID of the wrong type") {
        const auto plist = H5Pcreate(H5P_FILE_ACCESS);
        REQUIRE(plist >= 0);
        awkwardh5::H5PropertyListHandle other(plist);

        CHECK_THROWS_AS(handle.reset(plist), std::runtime_error);
        CHECK(handle.get() == id);
        CHECK(H5Iis_valid(id) > 0);
        CHECK(H5Iis_valid(plist) > 0);
        if (handle.get() == plist) {
            handle.release();
        }
    }
}
