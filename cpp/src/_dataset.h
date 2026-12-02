#ifndef AWKWARDH5_DATASET_H
#define AWKWARDH5_DATASET_H

#include "awkwardh5/h5object.h"

#include <pybind11/pybind11.h>
#include <tuple>

namespace awkwardh5 {

// The Python layer supplies a start, stride, count, and keep-dimension flag per axis.
using DatasetSelection = std::vector<std::tuple<hsize_t, hsize_t, hsize_t, bool>>;

pybind11::object read_dataset(const H5Dataset& dataset,
                              const std::optional<DatasetSelection>& selection,
                              const std::optional<std::vector<std::string>>& fields,
                              bool single_field);

} // namespace awkwardh5

#endif // !AWKWARDH5_DATASET_H
