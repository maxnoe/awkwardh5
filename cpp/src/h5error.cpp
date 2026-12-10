#include "awkwardh5/h5error.h"

#include <exception>
#include <sstream>

namespace awkwardh5::detail {
namespace {

struct ErrorTrace {
    std::ostringstream message;
    std::exception_ptr error;
};

herr_t append_frame(unsigned index, const H5E_error2_t* frame, void* data) noexcept {
    auto& trace = *static_cast<ErrorTrace*>(data);
    try {
        if (index == 0) {
            trace.message << "\nHDF5 error stack:";
        }
        trace.message << "\n  #" << index << ' ' << frame->func_name << " ("
                      << frame->file_name << ':' << frame->line << ')';
        if (frame->desc) {
            trace.message << ": " << frame->desc;
        }
        return 0;
    } catch (...) {
        trace.error = std::current_exception();
        return -1;
    }
}

} // namespace

std::string h5_error_stack(hid_t stack) {
    if (stack < 0) {
        return {};
    }
    ErrorTrace trace;
    H5Ewalk2(stack, H5E_WALK_DOWNWARD, append_frame, &trace);
    if (trace.error) {
        std::rethrow_exception(trace.error);
    }
    return trace.message.str();
}

} // namespace awkwardh5::detail
