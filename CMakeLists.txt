cmake_minimum_required(VERSION 3.26)

if(NOT DEFINED SKBUILD_PROJECT_VERSION)
  set(SKBUILD_PROJECT_VERSION "0.0.0")
endif()

project(
  awkwardh5
  VERSION "${SKBUILD_PROJECT_VERSION}"
  DESCRIPTION "Python bindings to libhdf5 using pybind11 and Awkward Array"
  LANGUAGES C CXX
)
set(AWKWARD_VERSION "v2.4.3")
set(CATCH2_VERSION "v3.15.1")

include(CTest)
include(FetchContent)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(HDF5 REQUIRED COMPONENTS C)
find_package(nlohmann_json CONFIG REQUIRED)

add_library(awkwardh5 STATIC)
add_subdirectory(cpp/src)
set_target_properties(awkwardh5 PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(awkwardh5 PUBLIC cxx_std_17)
target_link_libraries(awkwardh5 PUBLIC HDF5::HDF5 nlohmann_json::nlohmann_json)
target_include_directories(awkwardh5 PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>)

pybind11_add_module(_native MODULE cpp/src/_native.cpp cpp/src/_dataset.cpp)
target_compile_features(_native PRIVATE cxx_std_17)
target_link_libraries(_native PRIVATE awkwardh5)

set_target_properties(
  _native
  PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

install(TARGETS _native LIBRARY DESTINATION awkwardh5)

if(BUILD_TESTING)
  add_subdirectory(tests/cpp)
endif()
