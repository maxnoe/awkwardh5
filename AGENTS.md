awkwardh5


Python bindings to libhdf5, using pybind11 and awkwardarray.

Implementation plan:

- Basic project structure for building a python extension using scikit-build-core, cmake, pybind11,
  libhdf5. cpp tests using catch, python tests using pytest.

- High-level exploration of existing HDF5 files:
  
  - Explore structure of groups and datasets
  - Read attributes
  - Add a walk method on groups that allows a depth-first walk through the hdf5 structure

- Minimal example reading simple array data structures into awkward arrays.

- Expand to cover writing of these simple structures

- Expand to cover reading in more complex h5 data types:

  - Compound data types (similar to pytables tables)
  - Variable length string and array data types in arrays
  - Variable length string and array data types as members in compound types

- Expand to cover writing of these more complex features

## Subagent workflow

For substantial features and cross-layer changes, use the project subagents
defined in `.codex/agents/`. Handle small, localized changes in the main thread.

1. The main agent defines the public behavior and acceptance criteria, including
   supported HDF5 types, expected Awkward layouts, and relevant error behavior.
2. Delegate tests and fixtures to `test_writer`. Where practical, confirm that
   the new tests fail for the expected reason before implementation.
3. Delegate production changes to `implementer` and have it run the relevant
   tests. Steps 2 and 3 may run in parallel when the contract is settled,
   file ownership is disjoint, and a pre-implementation failure check is unnecessary.
4. Once both changes are ready, delegate review of the combined diff to
   `reviewer`. The main agent resolves actionable findings, runs the relevant
   pytest and Catch2 checks, and reports the results.
