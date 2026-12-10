#ifndef AWKWARDH5_H5ERROR_H
#define AWKWARDH5_H5ERROR_H

#include <hdf5.h>

#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace awkwardh5::detail {

// Keep the caller's automatic HDF5 error handler and report failures through
// our exceptions. HDF5 leaves the error stack available after H5E_END_TRY.
template <typename Function, typename... Args>
auto h5_call(Function function, Args... args) {
    decltype(function(args...)) result;
    H5E_BEGIN_TRY {
        result = function(args...);
    } H5E_END_TRY;
    return result;
}

std::string h5_error_stack(hid_t stack = H5E_DEFAULT);

class H5Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

inline H5Error h5_error(std::string_view context) {
    return H5Error(std::string(context) + h5_error_stack());
}

template <typename Function, typename... Args>
auto h5_check(std::string_view context, Function function, Args... args) {
    const auto result = h5_call(function, args...);
    if constexpr (std::is_pointer_v<decltype(result)>) {
        if (result == nullptr) {
            throw h5_error(context);
        }
    } else {
        if (result < 0) {
            throw h5_error(context);
        }
    }
    return result;
}

} // namespace awkwardh5::detail

#endif // !AWKWARDH5_H5ERROR_H
