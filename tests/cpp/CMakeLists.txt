FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG ${CATCH2_VERSION}
  GIT_SHALLOW TRUE
  EXCLUDE_FROM_ALL
)
FetchContent_MakeAvailable(Catch2)

add_executable(awkwardh5_cpp_tests
  test_h5handle.cpp
  test_h5type.cpp
  test_h5file.cpp
)

target_compile_features(awkwardh5_cpp_tests PRIVATE cxx_std_17)
target_link_libraries(awkwardh5_cpp_tests PRIVATE Catch2::Catch2WithMain awkwardh5)

if(DEFINED catch2_SOURCE_DIR)
  list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/extras")
endif()

include(Catch)
catch_discover_tests(awkwardh5_cpp_tests PROPERTIES ENVIRONMENT "TEST_DATA=${PROJECT_BINARY_DIR}/test_files")
