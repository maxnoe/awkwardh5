cmake_minimum_required(VERSION 3.26)

if(NOT DEFINED SKBUILD_PROJECT_VERSION)
  set(SKBUILD_PROJECT_VERSION "0.0.0")
endif()

project(
  awkwardh5
  VERSION "${SKBUILD_PROJECT_VERSION}"
  DESCRIPTION "Python bindings to libhdf5 using pybind11 and Awkward Array"
  LANGUAGES CXX
)

include(CTest)
include(FetchContent)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(HDF5 REQUIRED COMPONENTS C)

pybind11_add_module(_core MODULE cpp/awkwardh5/_core.cpp)
target_compile_features(_core PRIVATE cxx_std_17)
target_link_libraries(_core PRIVATE HDF5::HDF5)
set_target_properties(
  _core
  PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

install(TARGETS _core LIBRARY DESTINATION awkwardh5)

if(BUILD_TESTING)
  FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.15.1
    GIT_SHALLOW TRUE
    EXCLUDE_FROM_ALL
  )
  FetchContent_MakeAvailable(Catch2)

  add_executable(awkwardh5_cpp_tests tests/cpp/test_basic.cpp)
  target_compile_features(awkwardh5_cpp_tests PRIVATE cxx_std_17)
  target_link_libraries(awkwardh5_cpp_tests PRIVATE Catch2::Catch2WithMain)

  if(DEFINED catch2_SOURCE_DIR)
    list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/extras")
  endif()

  include(Catch)
  catch_discover_tests(awkwardh5_cpp_tests)
endif()
