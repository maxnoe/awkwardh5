# awkwardh5

Python bindings to libhdf5, using pybind11 and awkwardarray.

## Subagent workflow

For substantial features and cross-layer changes, use the project subagents
defined in `.codex/agents/`. Handle small, localized changes in the main thread.

1. The main agent defines the public behavior and acceptance criteria, including
   supported HDF5 types, expected Awkward layouts, and relevant error behavior.
2. Delegate tests and fixtures to `test_writer`. Where practical, confirm that
   the new tests fail for the expected reason before implementation.
3. Once test changes are ready, delegate review of the tests and API design to
   `reviewer`. The main agent resolves actionable findings.
4. Delegate production changes to `implementer` and have it run the relevant
   tests. Steps 2 and 3 may run in parallel when the contract is settled,
   file ownership is disjoint, and a pre-implementation failure check is unnecessary.
5. Once both changes are ready, delegate review of the combined diff to
   `reviewer`. The main agent resolves actionable findings, runs the relevant
   pytest and Catch2 checks, and reports the results.

## Write support

### 1. Create files, groups, and fixed-size datasets

- Keep `File(path, mode="r")` as the read-only default. Add `"r+"` to open an
  existing file for updates and `"w"` to create or truncate a file. Use the
  existing native file-open path for `"r"` and `"r+"` and add file creation for
  `"w"`.
- Add `Group.create_group()` and `Group.create_dataset()` with root-level
  convenience methods on `File`. Return the usual `Group` and `Dataset`
  wrappers. Start with non-resizable datasets initialized from integer and
  floating-point arrays. Validate the data before creating the dataset.
- Verify with pytest that awkwardh5 and h5py can reopen the file and read the
  same hierarchy, shapes, datatypes, and values. Cover mode behavior, existing
  names, and read-only errors. Preserve the existing behavior of retained group
  and dataset handles for reads after `File.close()`.

### 2. Write attributes

- Add `obj.attrs[name] = value` on files, groups, and datasets. Support creating
  and replacing scalar and array attributes using the integer, floating-point,
  and string types already supported by attribute reads. File attributes belong
  to the root group.
- Validate and encode the entire value before modifying an existing attribute.
  Verify on reopen with awkwardh5 and h5py that values, shapes, and datatypes are
  preserved, including when replacing an attribute with a different shape or
  type. Check that invalid assignments leave existing attributes intact.

### 3. Create appendable tables and append batches

- Add explicit creation of empty tables with a one-dimensional, chunked compound
  datatype, an unlimited row axis, and configurable chunk size and compression.
  Add `Dataset.append(rows)` for these tables and existing tables with the same
  storage layout, including datasets with a finite maximum extent and room to
  grow. A successful append updates the dataset shape immediately.
- Accept Awkward record arrays and NumPy structured arrays. Start with flat
  integer, floating-point, bitfield (including PyTables booleans), and fixed-width
  string fields. Match fields by name and validate the full batch before extending
  the dataset. Reject missing or extra fields, integer overflow, and string
  truncation. Pack columns into a native compound memory buffer in bulk.
- In C++, check write access, storage layout, extent limits, and filter support
  before mutation. Extend with `H5Dset_extent`, reacquire the dataspace, select the
  appended rows, and call `H5Dwrite` once per batch. Let HDF5 handle datatype
  conversion and the existing filter pipeline. If a write fails after extension,
  attempt to restore the previous extent and report any recovery failure.
- Support separate producer threads appending to different datasets in the same
  file. Allow one active writer per dataset, including through aliases. Let
  producers prepare batches independently and coordinate native HDF5 access
  according to the linked library's thread-safety guarantees. Protect the entire
  sequence from reading the current extent through writing the batch and updating
  any row-count metadata.
- For PyTables tables, keep an existing `NROWS` attribute synchronized and reject
  indexed tables before extending them. Account for hard links when detecting
  indexed tables so opening a table through an alias cannot bypass the check.
- Use Catch2 to verify extent limits, hyperslab writes, and recovery after a failed
  write. Use pytest to append from separate threads to two datasets in one file
  and verify the original and appended rows in order after reopening. Cover empty
  batches, invalid inputs, byte order, compression, and actual PyTables files.

### 4. Buffer small appends

- Add an explicit `Dataset.writer()` context with `append_row()`, `append()`, and
  `flush()`. Each writer owns its pending rows and byte budget. Reuse the batch
  append path when draining the buffer. Require writers to finish before closing
  the file.
- Use the current extent and chunk size to fill an existing partial chunk first.
  Then write groups of whole chunks when they fit the byte budget. Drain queued
  rows in order before sending a large batch directly through the append path.
  Explicit flush and normal context exit drain partial batches. Exceptional exit
  discards pending rows and preserves completed batches. Report failed flushes so
  callers can avoid duplicating rows on retry.
- Test that one writer can flush while another writer in the same file still has
  pending rows. Cover partially full starting chunks and final partial batches.
  Benchmark one-row writes, buffered writes, and bulk appends on uncompressed and
  gzip tables. Measure write calls, throughput, and peak buffer memory.

### 5. Write complex datatypes

- Extend dataset creation and table append to nested compounds and fixed-size
  arrays, then variable-length strings and ragged numeric fields. Keep VLEN
  payloads alive through `H5Dwrite` and count their bytes in the writer's buffer
  budget.
- Use the existing ctapipe-style waveform fixture as an acceptance case. Create,
  append, and reopen a compound dataset with a `2 * var * 40 * uint16` field and
  verify empty sequences, mixed lengths, and the fixed-size sample dimensions.
