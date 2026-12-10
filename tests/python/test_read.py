import awkward as ak
import h5py
import numpy as np
import pytest
import tables

from awkwardh5 import File


def test_read_missing_external_storage_reports_hdf5_stack(tmp_path, capfd):
    path = tmp_path / "dataset.h5"
    external = tmp_path / "missing.raw"
    with h5py.File(path, "w") as file:
        file.create_dataset("data", (1,), dtype="i8", external=[(str(external), 0, 8)])

    with File(path) as file:
        with pytest.raises(RuntimeError, match="Error reading HDF5 dataset /data") as error:
            file["data"].read()

    message = str(error.value)
    assert "H5Dread" in message
    assert "external raw data file" in message
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize("code", ["i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f4", "f8"])
def test_read_numeric_preserves_shape_and_dtype(tmp_path, code):
    path = tmp_path / "numeric.h5"
    dtype = np.dtype(code)
    if dtype.kind == "f":
        values = [0.25, -100.5, 1.5, np.inf, -np.inf, np.nan]
    else:
        limits = np.iinfo(dtype)
        values = [limits.min, limits.max, 1, 0, limits.max // 2, 2]
    expected = np.array(values, dtype=dtype).reshape(2, 3)
    with h5py.File(path, "w") as file:
        file["data"] = expected.astype(dtype.newbyteorder("S"))

    with File(path) as file:
        result = file["data"].read()

    assert isinstance(result, ak.Array)
    assert str(ak.type(result)) == f"2 * 3 * {dtype.name}"
    actual = ak.to_numpy(result)
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, expected)


def test_read_scalar_null_and_empty(tmp_path):
    path = tmp_path / "dataspaces.h5"
    with h5py.File(path, "w") as file:
        file["scalar"] = np.int32(-42)
        file["null"] = h5py.Empty("i2")
        file.create_dataset("empty_outer", (0, 3), dtype="u2")
        file.create_dataset("empty_middle", (2, 0, 3), dtype="f4")
        file.create_dataset("empty_inner", (2, 3, 0), dtype="i1")

    with File(path) as file:
        scalar = file["scalar"].read()
        assert isinstance(scalar, ak.Array)
        assert ak.to_list(scalar) == [-42]
        assert str(ak.type(scalar)) == "1 * int32"
        assert file["null"].read() is None
        for name, array_type, values in [
            ("empty_outer", "0 * 3 * uint16", []),
            ("empty_middle", "2 * 0 * 3 * float32", [[], []]),
            ("empty_inner", "2 * 3 * 0 * int8", [[[], [], []], [[], [], []]]),
        ]:
            empty = file[name].read()
            assert str(ak.type(empty)) == array_type
            assert ak.to_list(empty) == values


@pytest.mark.parametrize(
    ("padding", "raw", "expected"),
    [
        (h5py.h5t.STR_NULLTERM, b"a\0rest", "a"),
        (h5py.h5t.STR_NULLPAD, b"a\0b\0\0\0", "a\0b"),
        (h5py.h5t.STR_SPACEPAD, b"a\0b   ", "a\0b"),
    ],
)
def test_read_fixed_string_padding(tmp_path, padding, raw, expected):
    path = tmp_path / "fixed.h5"
    with h5py.File(path, "w") as file:
        dtype = h5py.h5t.C_S1.copy()
        dtype.set_size(6)
        dtype.set_strpad(padding)
        space = h5py.h5s.create_simple((1,))
        dataset = h5py.h5d.create(file.id, b"text", dtype, space)
        dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array([raw], dtype="S6"), mtype=dtype)

    with File(path) as file:
        result = file["text"].read()

    assert str(ak.type(result)) == "1 * string"
    assert ak.to_list(result) == [expected]


def test_read_strings(tmp_path):
    path = tmp_path / "strings.h5"
    utf8 = h5py.string_dtype("utf-8")
    ascii_type = h5py.string_dtype("ascii")
    with h5py.File(path, "w") as file:
        file.create_dataset("matrix", data=[["café", ""], ["茶", " hi "]], dtype=utf8)
        file.create_dataset("scalar", data="茶".encode(), dtype=h5py.string_dtype("utf-8", 5))
        file.create_dataset("ascii", data=[b"plain", b"\xff"], dtype=ascii_type)
        file.create_dataset("empty", (0,), dtype=utf8)

    with File(path) as file:
        for name, array_type, expected in [
            ("matrix", "2 * 2 * string", [["café", ""], ["茶", " hi "]]),
            ("scalar", "1 * string", ["茶"]),
            ("ascii", "2 * string", ["plain", "\udcff"]),
            ("empty", "0 * string", []),
        ]:
            result = file[name].read()
            assert str(ak.type(result)) == array_type
            assert ak.to_list(result) == expected


def test_read_vlen_numeric(tmp_path):
    path = tmp_path / "ragged.h5"
    base = np.dtype("u2")
    dtype = h5py.vlen_dtype(base)
    expected = [[[65535, 256], []], [[17], [2, 3, 4]]]
    with h5py.File(path, "w") as file:
        data = file.create_dataset("data", (2, 2), dtype=dtype)
        for row, col in np.ndindex(data.shape):
            data[row, col] = np.asarray(expected[row][col], dtype=base)
        scalar = file.create_dataset("scalar", (), dtype=dtype)
        scalar[()] = np.array([8, 9], dtype=base)
        file.create_dataset("empty", (0,), dtype=dtype)
        file.create_dataset("empty_lists", (2,), dtype=dtype)

    with File(path) as file:
        data = file["data"]
        scalar = file["scalar"].read()
        empty = file["empty"].read()
        empty_lists = file["empty_lists"].read()

    result = data.read()
    del data
    assert str(ak.type(result)) == "2 * 2 * var * uint16"
    assert ak.to_list(result) == expected
    assert str(ak.type(scalar)) == "1 * var * uint16"
    assert ak.to_list(scalar) == [[8, 9]]
    assert str(ak.type(empty)) == "0 * var * uint16"
    assert ak.to_list(empty) == []
    assert str(ak.type(empty_lists)) == "2 * var * uint16"
    assert ak.to_list(empty_lists) == [[], []]


def test_read_padded_compound(tmp_path):
    path = tmp_path / "compound.h5"
    dtype = np.dtype(
        {
            "names": ["name", "count", "weight"],
            "formats": ["S5", ">u4", "<f4"],
            "offsets": [12, 4, 20],
            "itemsize": 28,
        }
    )
    expected = [
        [{"name": "a", "count": 4294967295, "weight": -0.5}],
        [{"name": "beta", "count": 256, "weight": 3.25}],
    ]
    with h5py.File(path, "w") as file:
        data = np.array([(b"a", 4294967295, -0.5), (b"beta", 256, 3.25)], dtype=dtype)
        file["records"] = data.reshape(2, 1)
        file["scalar"] = data[0]
        file.create_dataset("empty", (0,), dtype=dtype)

    with File(path) as file:
        records = file["records"].read()
        scalar = file["scalar"].read()
        empty = file["empty"].read()

    assert ak.fields(records) == list(dtype.names)
    assert ak.to_list(records) == expected
    assert ak.to_numpy(records.count).dtype == np.dtype("u4")
    assert ak.to_numpy(records.weight).dtype == np.dtype("f4")
    record_type = "{name: string, count: uint32, weight: float32}"
    assert str(ak.type(records)) == f"2 * 1 * {record_type}"
    assert str(ak.type(scalar)) == f"1 * {record_type}"
    assert ak.to_list(scalar) == expected[0]
    assert str(ak.type(empty)) == f"0 * {record_type}"
    assert ak.to_list(empty) == []


def test_read_nested_compound(tmp_path):
    path = tmp_path / "nested_compound.h5"
    other_endian = np.dtype("f4").newbyteorder("S")
    vec3 = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [other_endian, "f4", other_endian],
            "offsets": [0, 8, 16],
            "itemsize": 24,
        }
    )
    dtype = np.dtype(
        {
            "names": ["event_id", "pos"],
            "formats": [np.dtype("i4").newbyteorder("S"), vec3],
            "offsets": [0, 12],
            "itemsize": 40,
        }
    )
    data = np.array([(13, (1.5, -2, 3)), (21, (-4, 0.25, 6)), (34, (7, 8, -9.5))], dtype=dtype)
    with h5py.File(path, "w") as file:
        file["events"] = data

    with File(path) as file:
        events = file["events"]
        result = events.read()
        positions = events[::2, "pos"]
        projected = events.read(slice(1, None), fields=["pos", "event_id"])
        empty = events.read(slice(0, 0))

    expected = [
        {"event_id": 13, "pos": {"x": 1.5, "y": -2, "z": 3}},
        {"event_id": 21, "pos": {"x": -4, "y": 0.25, "z": 6}},
        {"event_id": 34, "pos": {"x": 7, "y": 8, "z": -9.5}},
    ]
    assert isinstance(result.layout, ak.contents.RecordArray)
    assert isinstance(result.layout.content("pos"), ak.contents.RecordArray)
    assert ak.fields(result) == ["event_id", "pos"]
    assert ak.fields(result.pos) == ["x", "y", "z"]
    assert ak.to_list(result) == expected
    assert ak.to_numpy(result.event_id).dtype == np.dtype("i4")
    for axis in ["x", "y", "z"]:
        assert ak.to_numpy(result.pos[axis]).dtype == np.dtype("f4")

    assert isinstance(positions.layout, ak.contents.RecordArray)
    assert ak.to_list(positions) == [event["pos"] for event in expected[::2]]
    assert ak.fields(projected) == ["pos", "event_id"]
    assert ak.to_list(projected) == expected[1:]
    assert ak.to_list(empty) == []
    assert empty.layout.form == result.layout.form


def test_read_fixed_size_array_of_compound_records(tmp_path):
    path = tmp_path / "compound_record_array.h5"
    position = np.dtype([("x", ">f4")])
    hit = np.dtype([("id", "u1"), ("pos", position)])
    dtype = np.dtype([("event_id", "i4"), ("hits", hit, (2,))])
    data = np.array(
        [(11, [(1, (1.5,)), (2, (2.5,))]), (22, [(3, (-3.5,)), (4, (4.5,))])],
        dtype=dtype,
    )
    with h5py.File(path, "w") as file:
        file["events"] = data
        array = file.create_dataset("array", shape=(len(data),), dtype=dtype["hits"])
        array[:] = data["hits"]
        file["scalar"] = data[1]

    with File(path) as file:
        events = file["events"].read()
        hits = file["array"].read()
        scalar = file["scalar"].read()

    expected = [
        {"event_id": 11, "hits": [{"id": 1, "pos": {"x": 1.5}}, {"id": 2, "pos": {"x": 2.5}}]},
        {"event_id": 22, "hits": [{"id": 3, "pos": {"x": -3.5}}, {"id": 4, "pos": {"x": 4.5}}]},
    ]
    hit_layout = events.layout.content("hits")
    assert isinstance(hit_layout, ak.contents.RegularArray)
    assert hit_layout.size == 2
    assert isinstance(hit_layout.content, ak.contents.RecordArray)
    assert isinstance(hit_layout.content.content("pos"), ak.contents.RecordArray)
    assert ak.to_list(events) == expected
    assert hits.layout.form == hit_layout.form
    assert ak.to_list(hits) == [event["hits"] for event in expected]
    assert ak.to_list(scalar) == expected[1:]


def test_read_compound_with_fixed_size_arrays(tmp_path):
    path = tmp_path / "compound_arrays.h5"
    dtype = np.dtype(
        {
            "names": ["marker", "matrix", "labels"],
            "formats": ["u1", (np.dtype("f4").newbyteorder("S"), (2, 3)), ("S4", (2,))],
            "offsets": [0, 3, 28],
            "itemsize": 40,
        }
    )
    data = np.zeros((2, 3), dtype=dtype)
    data["marker"] = np.arange(6).reshape(2, 3)
    matrices = np.arange(36, dtype="f4").reshape(2, 3, 2, 3) / 2 - 7
    data["matrix"] = matrices
    labels = [
        [["a\0b", ""], ["hi", " tea"], ["\udcff", "end"]],
        [["one", "two"], ["3", "4"], ["5", "6"]],
    ]
    data["labels"] = [
        [[value.encode("ascii", "surrogateescape") for value in pair] for pair in row]
        for row in labels
    ]

    with h5py.File(path, "w") as file:
        file["records"] = data
        file["scalar"] = data[0, 1]

    with File(path) as file:
        dataset = file["records"]
        records = dataset.read()
        projected = dataset.read((slice(None), slice(1, None)), fields=["labels", "matrix"])
        indexed = dataset[1, ::2, "matrix"]
        single_field_records = dataset.read((slice(None), slice(None, None, 2)), fields=["matrix"])
        empty = dataset.read((slice(None), slice(0, 0)), fields="matrix")
        scalar = file["scalar"].read(fields="matrix")

    record_type = "{marker: uint8, matrix: 2 * 3 * float32, labels: 2 * string}"
    assert str(ak.type(records)) == f"2 * 3 * {record_type}"
    assert ak.to_list(records.marker) == data["marker"].tolist()
    assert ak.to_list(records.labels) == labels
    assert ak.to_numpy(records.matrix).dtype == np.dtype("f4")
    np.testing.assert_array_equal(ak.to_numpy(records.matrix), matrices)
    record_layout = records.layout.content
    assert isinstance(record_layout.content("matrix"), ak.contents.RegularArray)
    assert isinstance(record_layout.content("matrix").content, ak.contents.RegularArray)
    assert isinstance(record_layout.content("labels"), ak.contents.RegularArray)
    assert ak.fields(projected) == ["labels", "matrix"]
    assert ak.to_list(projected.labels) == [row[1:] for row in labels]
    np.testing.assert_array_equal(ak.to_numpy(projected.matrix), matrices[:, 1:])
    np.testing.assert_array_equal(ak.to_numpy(indexed), matrices[1, ::2])
    assert str(ak.type(single_field_records)) == "2 * 2 * {matrix: 2 * 3 * float32}"
    assert ak.to_numpy(single_field_records.matrix).dtype == np.dtype("f4")
    np.testing.assert_array_equal(ak.to_numpy(single_field_records.matrix), matrices[:, ::2])
    assert str(ak.type(empty)) == "2 * 0 * 2 * 3 * float32"
    assert ak.to_list(empty) == [[], []]
    assert str(ak.type(scalar)) == "1 * 2 * 3 * float32"
    np.testing.assert_array_equal(ak.to_numpy(scalar), matrices[0, 1][None])


@pytest.fixture
def waveform_file(tmp_path):
    path = tmp_path / "waveforms.h5"
    sample_dtype = np.dtype("u2").newbyteorder("S")
    frame = h5py.h5t.array_create(h5py.h5t.py_create(sample_dtype), (40,))
    frames = h5py.h5t.vlen_create(frame)
    waveform = h5py.h5t.array_create(frames, (2,))

    # Supply the HDF5 hvl_t memory representation directly. The payload arrays
    # must stay alive until DatasetID.write finishes reading their pointers.
    hvl_dtype = np.dtype([("length", np.uintp), ("pointer", np.uintp)], align=True)
    record_dtype = np.dtype([("event_id", ">u8"), ("waveform", hvl_dtype, (2,))], align=True)
    records = np.zeros(3, dtype=record_dtype)
    records["event_id"] = [5, 2**63 + 7, 2**64 - 1]
    compound = h5py.h5t.create(h5py.h5t.COMPOUND, record_dtype.itemsize)
    compound.insert(b"event_id", record_dtype.fields["event_id"][1], h5py.h5t.STD_U64BE)
    compound.insert(b"waveform", record_dtype.fields["waveform"][1], waveform)
    lengths = [(2, 0), (1, 3), (0, 1)]
    payloads = [
        [
            (np.arange(length * 40).reshape(length, 40) + 1000 * (2 * row + channel)).astype(
                sample_dtype
            )
            for channel, length in enumerate(channels)
        ]
        for row, channels in enumerate(lengths)
    ]
    for row, channels in enumerate(payloads):
        for channel, samples in enumerate(channels):
            records["waveform"][row, channel] = (len(samples), samples.ctypes.data)

    with h5py.File(path, "w") as file:
        space = h5py.h5s.create_simple(records.shape)
        dataset = h5py.h5d.create(file.id, b"events", compound, space)
        dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, records, mtype=compound)

        descriptors = np.ascontiguousarray(records["waveform"])
        # Group two hvl_t descriptors into each standalone HDF5 array element.
        array_values = descriptors.view(f"V{waveform.get_size()}").reshape(records.shape)
        dataset = h5py.h5d.create(file.id, b"waveforms", waveform, space)
        dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, array_values, mtype=waveform)
        list_space = h5py.h5s.create_simple(descriptors.shape)
        dataset = h5py.h5d.create(file.id, b"frames", frames, list_space)
        dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, descriptors, mtype=frames)

    expected = [[samples.tolist() for samples in channels] for channels in payloads]
    return path, records["event_id"].tolist(), expected


def test_read_compound_ragged(waveform_file):
    path, event_ids, expected = waveform_file
    with File(path) as file:
        dataset = file["events"]
        waveform_repr = repr(dataset.dtype.fields["waveform"])
        events = dataset.read()
        projected = dataset.read(slice(None, None, 2), fields=["waveform", "event_id"])
        selected = dataset[1, "waveform"]
        empty = dataset.read(slice(0, 0), fields="waveform")

    assert "shape=(2,) base=<Datatype kind='vlen'" in waveform_repr
    assert "base=<Datatype kind='array' itemsize=80 shape=(40,)" in waveform_repr
    assert str(ak.type(events)) == "3 * {event_id: uint64, waveform: 2 * var * 40 * uint16}"
    assert ak.to_list(events.waveform) == expected
    assert ak.to_list(events.event_id) == event_ids
    waveform_layout = events.layout.content("waveform")
    assert isinstance(waveform_layout, ak.contents.RegularArray)
    assert isinstance(waveform_layout.content, ak.contents.ListOffsetArray)
    assert isinstance(waveform_layout.content.content, ak.contents.RegularArray)
    assert ak.fields(projected) == ["waveform", "event_id"]
    assert ak.to_list(projected.waveform) == expected[::2]
    assert ak.to_list(projected.event_id) == event_ids[::2]
    assert str(ak.type(selected)) == "1 * 2 * var * 40 * uint16"
    assert ak.to_list(selected) == expected[1:2]
    assert str(ak.type(empty)) == "0 * 2 * var * 40 * uint16"
    assert ak.to_list(empty) == []


@pytest.mark.parametrize("name", ["waveforms", "frames"])
def test_read_standalone_ragged(waveform_file, name):
    path, _, expected = waveform_file
    with File(path) as file:
        dataset = file[name]
        result = dataset.read()
        selected = dataset[::2]
        empty = dataset[:0]

    waveform_type = "2 * var * 40 * uint16"
    assert str(ak.type(result)) == f"3 * {waveform_type}"
    assert ak.to_list(result) == expected
    assert isinstance(result.layout, ak.contents.RegularArray)
    assert isinstance(result.layout.content, ak.contents.ListOffsetArray)
    assert isinstance(result.layout.content.content, ak.contents.RegularArray)
    assert str(ak.type(selected)) == f"2 * {waveform_type}"
    assert ak.to_list(selected) == expected[::2]
    assert str(ak.type(empty)) == f"0 * {waveform_type}"
    assert ak.to_list(empty) == []


def test_read_standalone_fixed_size_arrays(tmp_path):
    path = tmp_path / "fixed_size_arrays.h5"
    dtype = np.dtype("i2")
    disk_dtype = np.dtype((dtype.newbyteorder("S"), (2, 3)))
    values = np.arange(-12, 12, dtype=dtype).reshape(2, 2, 2, 3)
    with h5py.File(path, "w") as file:
        dataset = file.create_dataset("matrices", (2, 2), dtype=disk_dtype)
        dataset[...] = values
        scalar = file.create_dataset("scalar", (), dtype=disk_dtype)
        scalar[()] = values[0, 0]

    with File(path) as file:
        dataset = file["matrices"]
        result = dataset.read()
        selected = dataset[1, :]
        empty = dataset[:, :0]
        scalar = file["scalar"].read()

    assert str(ak.type(result)) == "2 * 2 * 2 * 3 * int16"
    assert str(ak.type(selected)) == "2 * 2 * 3 * int16"
    assert str(ak.type(empty)) == "2 * 0 * 2 * 3 * int16"
    assert str(ak.type(scalar)) == "1 * 2 * 3 * int16"
    assert ak.to_numpy(result).dtype == dtype
    np.testing.assert_array_equal(ak.to_numpy(result), values)
    np.testing.assert_array_equal(ak.to_numpy(selected), values[1, :])
    np.testing.assert_array_equal(ak.to_numpy(scalar), values[0, 0][None])
    assert ak.to_list(empty) == [[], []]


@pytest.mark.parametrize("variable", [False, True])
def test_read_standalone_string_arrays(tmp_path, variable):
    path = tmp_path / "string_arrays.h5"
    string_dtype = h5py.string_dtype("utf-8", length=None if variable else 5)
    expected = [["café", ""], ["茶", " hi "]]
    values = expected if variable else [[value.encode() for value in row] for row in expected]
    with h5py.File(path, "w") as file:
        dataset = file.create_dataset("strings", (2,), dtype=np.dtype((string_dtype, (2,))))
        dataset[...] = np.array(values, dtype=string_dtype)

    with File(path) as file:
        result = file["strings"].read()

    assert str(ak.type(result)) == "2 * 2 * string"
    assert ak.to_list(result) == expected


def test_read_compound_with_variable_length_fields(tmp_path):
    path = tmp_path / "variable_fields.h5"
    dtype = np.dtype(
        [
            ("code", "u1"),
            ("values", h5py.vlen_dtype(np.dtype("i4"))),
            ("text", h5py.string_dtype("utf-8")),
        ]
    )
    records = np.empty(3, dtype=dtype)
    records["code"] = [3, 5, 7]
    records["values"] = [np.array(value, dtype="i4") for value in [[], [-1], [256, 9]]]
    records["text"] = ["café", "", "茶"]
    with h5py.File(path, "w") as file:
        file["records"] = records
        file.create_dataset("empty", (0,), dtype=dtype)

    with File(path) as file:
        dataset = file["records"]
        result = dataset.read()
        projected = dataset.read(fields=["code", "text", "values"])
        ids = dataset["code"]
        empty = file["empty"].read()

    record_type = "{code: uint8, values: var * int32, text: string}"
    assert str(ak.type(result)) == f"3 * {record_type}"
    assert str(ak.type(empty)) == f"0 * {record_type}"
    expected = [
        {"code": 3, "values": [], "text": "café"},
        {"code": 5, "values": [-1], "text": ""},
        {"code": 7, "values": [256, 9], "text": "茶"},
    ]
    assert ak.fields(projected) == ["code", "text", "values"]
    assert ak.to_list(result) == ak.to_list(projected) == expected
    assert ak.to_list(ids) == [3, 5, 7]


def test_read_nested_compound_with_variable_length_fields(tmp_path):
    path = tmp_path / "nested_variable_fields.h5"
    payload = np.dtype([("text", h5py.string_dtype("utf-8")), ("tail", "u1")])
    dtype = np.dtype([("code", "u1"), ("payload", payload), ("end", "u1")])
    data = np.array([(1, ("café", 2), 3), (4, ("", 5), 6), (7, ("茶", 8), 9)], dtype=dtype)
    with h5py.File(path, "w") as file:
        file["records"] = data

    with File(path) as file:
        result = file["records"].read()

    assert ak.to_list(result) == [
        {"code": 1, "payload": {"text": "café", "tail": 2}, "end": 3},
        {"code": 4, "payload": {"text": "", "tail": 5}, "end": 6},
        {"code": 7, "payload": {"text": "茶", "tail": 8}, "end": 9},
    ]


def test_read_compound_with_nested_array_datatype(tmp_path):
    path = tmp_path / "nested_array.h5"
    dtype = np.dtype([("values", ">i2", (2, 3))])
    data = np.zeros(2, dtype)
    data["values"] = np.arange(-6, 6, dtype="i2").reshape(2, 2, 3)

    # Create two distinct HDF5 array types instead of a single multi-dimensional type.
    inner = h5py.h5t.array_create(h5py.h5t.STD_I16BE, (3,))
    outer = h5py.h5t.array_create(inner, (2,))
    compound = h5py.h5t.create(h5py.h5t.COMPOUND, dtype.itemsize)
    compound.insert(b"values", 0, outer)
    with h5py.File(path, "w") as file:
        space = h5py.h5s.create_simple(data.shape)
        dataset = h5py.h5d.create(file.id, b"nested", compound, space)
        dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, data, mtype=compound)

    with File(path) as file:
        values = file["nested"]["values"]

    assert str(ak.type(values)) == "2 * 2 * 3 * int16"
    assert ak.to_numpy(values).dtype == np.dtype("i2")
    np.testing.assert_array_equal(ak.to_numpy(values), data["values"])


def test_read_pytables_boolean_columns_as_bitfields(tmp_path):
    path = tmp_path / "pytables.h5"
    columns = {
        "enabled": tables.BoolCol(pos=0),
        "mask": tables.BoolCol(shape=(3,), pos=1),
        "code": tables.UInt8Col(pos=2),
    }
    with tables.open_file(path, mode="w") as file:
        table = file.create_table("/", "events", columns)
        expected = np.array(
            [
                (True, [True, False, True], 0),
                (False, [False, False, True], 1),
                (True, [True, True, False], 1),
            ],
            dtype=table.dtype,
        )
        table.append(expected)

    with File(path) as file:
        dataset = file["events"]
        records = dataset[:]
    masks = dataset[::2, "mask"]

    assert str(ak.type(records)) == "3 * {enabled: uint8, mask: 3 * uint8, code: uint8}"
    assert str(ak.type(masks)) == "2 * 3 * uint8"
    assert isinstance(records.layout.content("mask"), ak.contents.RegularArray)
    for name in expected.dtype.names:
        np.testing.assert_array_equal(ak.to_numpy(records[name]), expected[name])
    cast_masks = ak.values_astype(masks, bool)
    assert str(ak.type(cast_masks)) == "2 * 3 * bool"
    np.testing.assert_array_equal(ak.to_numpy(cast_masks), expected["mask"][::2])


@pytest.mark.parametrize(
    ("base", "dtype"),
    [
        (h5py.h5t.STD_B8LE, "u1"),
        (h5py.h5t.STD_B16BE, ">u2"),
        (h5py.h5t.STD_B32BE, ">u4"),
        (h5py.h5t.STD_B64BE, ">u8"),
    ],
)
def test_read_compound_with_bitfield_array(tmp_path, base, dtype):
    path = tmp_path / "bitfields.h5"
    records = np.zeros(2, dtype=[("id", "i1"), ("mask", dtype, (3,))])
    records["id"] = [5, 6]
    high_bit = 1 << (base.get_size() * 8 - 1)
    records["mask"] = [[0, 1, high_bit], [high_bit + 1, 2, 0]]
    compound = h5py.h5t.create(h5py.h5t.COMPOUND, records.dtype.itemsize)
    compound.insert(b"id", 0, h5py.h5t.STD_I8LE)
    compound.insert(b"mask", 1, h5py.h5t.array_create(base, (3,)))
    with h5py.File(path, "w") as file:
        space = h5py.h5s.create_simple(records.shape)
        dataset = h5py.h5d.create(file.id, b"records", compound, space)
        dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, records, mtype=compound)

    with File(path) as file:
        dataset = file["records"]
        result = dataset[:]
        selected = dataset[1:, "mask"]

    assert ak.to_list(result.id) == [5, 6]
    assert isinstance(result.layout.content("mask"), ak.contents.RegularArray)
    masks = ak.to_numpy(result["mask"])
    assert masks.dtype == np.dtype(dtype).newbyteorder("=")
    np.testing.assert_array_equal(masks, records["mask"])
    np.testing.assert_array_equal(ak.to_numpy(selected), records["mask"][1:])


def test_read_compound_rejects_unsupported_array_base(tmp_path):
    path = tmp_path / "unsupported_array_base.h5"
    enum = h5py.enum_dtype({"yes": 1}, basetype="u1")
    dtype = np.dtype([("marker", "u1"), ("flags", enum, (2,))])
    with h5py.File(path, "w") as file:
        file.create_dataset("records", (2,), dtype=dtype)

    with File(path) as file:
        dataset = file["records"]
        with pytest.raises(NotImplementedError):
            dataset.read()
        with pytest.raises(NotImplementedError):
            dataset.read(fields="flags")
        assert ak.to_list(dataset["marker"]) == [0, 0]


def test_read_rejects_unsupported_datatypes(tmp_path):
    path = tmp_path / "unsupported.h5"
    with h5py.File(path, "w") as file:
        datasets = {
            "enum": h5py.enum_dtype({"yes": 1}, basetype="u1"),
            "array_of_enums": np.dtype((h5py.enum_dtype({"yes": 1}, basetype="u1"), (2,))),
            "compound_with_nested_enum": np.dtype(
                [("id", "i1"), ("child", [("value", h5py.enum_dtype({"yes": 1}, basetype="u1"))])]
            ),
            "compound_with_ragged_enum": np.dtype(
                [("ragged", h5py.vlen_dtype(h5py.enum_dtype({"yes": 1}, basetype="u1")))]
            ),
            "ragged_strings": h5py.vlen_dtype(np.dtype("S2")),
        }
        for name, dtype in datasets.items():
            file.create_dataset(name, (1,), dtype=dtype)
        file.create_dataset("empty_enum", (0,), dtype=datasets["enum"])

    with File(path) as file:
        for name in file.keys():
            with pytest.raises(NotImplementedError):
                file[name].read()
        assert ak.to_list(file["compound_with_nested_enum"]["id"]) == [0]


@pytest.fixture
def sliced_numeric(tmp_path):
    path = tmp_path / "sliced_numeric.h5"
    values = np.arange(120, dtype=np.int16).reshape(4, 5, 6)
    with h5py.File(path, "w") as file:
        file.create_dataset("data", data=values.astype(">i2"), chunks=(2, 2, 3))
    with File(path) as file:
        yield file["data"], values


@pytest.mark.parametrize(
    "selection",
    [
        Ellipsis,
        (),
        2,
        slice(-3, 100, 2),
        slice(-(2**100), 2**100, 2**100),
        (slice(1, None, 2), slice(-4, 4, 2), slice(1, None, 3)),
        (Ellipsis, np.int64(-2)),
        (2, Ellipsis, -1),
        (-3, 2, 1),
        (slice(None), slice(4, 1), slice(1, 5, 2)),
        (slice(3, 0), slice(None), -1),
        (slice(None), 2, slice(100, 101)),
    ],
)
def test_read_sliced_numeric(sliced_numeric, selection):
    dataset, values = sliced_numeric
    expected = values[selection]
    if expected.ndim == 0:
        expected = np.asarray(expected)[None]

    result = dataset.read(selection=selection)

    assert isinstance(result, ak.Array)
    assert str(ak.type(result)) == " * ".join([*(str(n) for n in expected.shape), "int16"])
    actual = ak.to_numpy(result)
    assert actual.dtype == np.dtype("int16")
    np.testing.assert_array_equal(actual, expected)


def test_read_does_not_access_unselected_external_data(tmp_path):
    path = tmp_path / "external.h5"
    values = np.arange(4, dtype=np.int32)
    external = [
        (tmp_path / "present.raw", 0, values.nbytes),
        (tmp_path / "missing.raw", 0, values.nbytes),
    ]
    with h5py.File(path, "w") as file:
        dataset = file.create_dataset("data", (8,), dtype=values.dtype, external=external)
        dataset[:4] = values

    with File(path) as file:
        dataset = file["data"]
        result = dataset.read(slice(1, 4, 2))
        indexed = dataset[1:4:2]

    assert ak.to_list(result) == [1, 3]
    assert ak.to_list(indexed) == [1, 3]


@pytest.mark.parametrize(
    ("selection", "error"),
    [
        (4, IndexError),
        (-5, IndexError),
        pytest.param(10**5000, IndexError, id="very-large-integer"),
        ((0, 0, 0, 0), IndexError),
        ((Ellipsis, Ellipsis), ValueError),
        (slice(None, None, 0), ValueError),
        (slice(None, None, -1), ValueError),
        (None, TypeError),
        (True, TypeError),
        ([1, 2], TypeError),
        (np.array([True, False, True, False]), TypeError),
    ],
)
def test_read_rejects_invalid_selection(sliced_numeric, selection, error):
    dataset, _ = sliced_numeric
    with pytest.raises(error):
        dataset.read(selection)


def test_read_full_selection_on_scalar_and_null(tmp_path):
    path = tmp_path / "sliced_dataspaces.h5"
    with h5py.File(path, "w") as file:
        file["scalar"] = np.int32(-42)
        file["null"] = h5py.Empty("i2")

    with File(path) as file:
        assert ak.to_list(file["scalar"].read(())) == [-42]
        assert ak.to_list(file["scalar"].read(...)) == [-42]
        assert file["null"].read(...) is None
        assert file["null"].read((...,)) is None
        with pytest.raises(IndexError):
            file["scalar"].read(0)
        with pytest.raises(IndexError):
            file["null"].read(slice(None))


def test_read_sliced_variable_length(tmp_path):
    path = tmp_path / "sliced_vlen.h5"
    base = np.dtype("u2")
    with h5py.File(path, "w") as file:
        file.create_dataset(
            "strings", data=[["café", ""], ["茶", " hi "]], dtype=h5py.string_dtype("utf-8")
        )
        data = file.create_dataset("lists", (2, 2), dtype=h5py.vlen_dtype(base))
        for index, value in zip(np.ndindex(data.shape), [[99], [], [88], [2, 3]], strict=True):
            data[index] = np.asarray(value, dtype=base)

    with File(path) as file:
        strings = file["strings"].read((slice(None), -2))
        lists = file["lists"].read((slice(None), -1))
        one_list = file["lists"].read((0, -1))

    assert str(ak.type(strings)) == "2 * string"
    assert ak.to_list(strings) == ["café", "茶"]
    assert str(ak.type(lists)) == "2 * var * uint16"
    assert ak.to_list(lists) == [[], [2, 3]]
    assert str(ak.type(one_list)) == "1 * var * uint16"
    assert ak.to_list(one_list) == [[]]


@pytest.fixture
def sliced_compound(tmp_path):
    path = tmp_path / "sliced_compound.h5"
    enum = h5py.enum_dtype({"no": 0, "yes": 1}, basetype="u1")
    dtype = np.dtype(
        {
            "names": ["name", "extra", "count"],
            "formats": ["S5", enum, ">u4"],
            "offsets": [12, 4, 20],
            "itemsize": 28,
        }
    )
    data = np.zeros((2, 3), dtype=dtype)
    data["name"] = [[b"alpha", b"beta", b"gamma"], [b"delta", b"psi", b"omega"]]
    data["count"] = [[1, 2, 3], [4, 5, 4294967295]]
    with h5py.File(path, "w") as file:
        file["records"] = data
    with File(path) as file:
        yield file["records"]


def test_read_sliced_compound_fields(sliced_compound):
    selection = (slice(None), slice(None, None, 2))
    records = sliced_compound.read(selection, fields=["count", "name"])
    values = sliced_compound.read(selection, fields="count")
    all_names = sliced_compound.read(fields="name")
    single_field_records = sliced_compound.read((0, -1), fields=["name"])
    empty = sliced_compound.read((slice(None), slice(0, 0)), fields=["count", "name"])

    assert ak.fields(records) == ["count", "name"]
    assert str(ak.type(records)) == "2 * 2 * {count: uint32, name: string}"
    assert ak.to_list(records) == [
        [{"count": 1, "name": "alpha"}, {"count": 3, "name": "gamma"}],
        [{"count": 4, "name": "delta"}, {"count": 4294967295, "name": "omega"}],
    ]
    assert str(ak.type(values)) == "2 * 2 * uint32"
    assert ak.to_list(values) == [[1, 3], [4, 4294967295]]
    assert str(ak.type(all_names)) == "2 * 3 * string"
    assert ak.to_list(all_names) == [["alpha", "beta", "gamma"], ["delta", "psi", "omega"]]
    assert str(ak.type(single_field_records)) == "1 * {name: string}"
    assert ak.to_list(single_field_records) == [{"name": "gamma"}]
    assert str(ak.type(empty)) == "2 * 0 * {count: uint32, name: string}"
    assert ak.to_list(empty) == [[], []]


def test_index_compound_fields(sliced_compound):
    dataset = sliced_compound
    names = dataset["name"]
    counts = dataset[..., "count", ::2]
    records = dataset[1, 1:, "count", "name"]

    assert str(ak.type(names)) == "2 * 3 * string"
    assert ak.to_list(names) == [["alpha", "beta", "gamma"], ["delta", "psi", "omega"]]
    assert str(ak.type(counts)) == "2 * 2 * uint32"
    assert ak.to_list(counts) == [[1, 3], [4, 4294967295]]
    assert ak.fields(records) == ["count", "name"]
    assert ak.to_list(records) == [
        {"count": 5, "name": "psi"},
        {"count": 4294967295, "name": "omega"},
    ]
    with pytest.raises(KeyError):
        dataset[:, "missing"]


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ("missing", KeyError),
        ("name\x00extra", KeyError),
        (["count", "missing"], KeyError),
        (["name", "name"], ValueError),
        ([], ValueError),
        ("extra", NotImplementedError),
        (["name", "extra"], NotImplementedError),
    ],
)
def test_read_rejects_invalid_field_projection(sliced_compound, fields, error):
    with pytest.raises(error):
        sliced_compound.read(slice(0, 1), fields=fields)


def test_read_rejects_fields_for_noncompound(sliced_numeric):
    dataset, _ = sliced_numeric
    with pytest.raises(TypeError):
        dataset.read(fields="value")
