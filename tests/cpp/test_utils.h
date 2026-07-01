#include <cstdlib>
#include <string>

inline std::string test_data() {
    const char* dir = std::getenv("TEST_DATA");
    if (!dir) {
        return "test_files";
    }
    return dir;
}

