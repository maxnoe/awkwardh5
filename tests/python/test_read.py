import awkward as ak
import h5py
import numpy as np
import pytest
import tables

from awkwardh5 import File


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
    assert str(ak.type(empty)) == "2 * 0 * 2 * 3 * float32"
    assert ak.to_list(empty) == [[], []]
    assert str(ak.type(scalar)) == "1 * 2 * 3 * float32"
    np.testing.assert_array_equal(ak.to_numpy(scalar), matrices[0, 1][None])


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
            "array": np.dtype(("f4", (2,))),
            "compound_with_compound": np.dtype([("child", [("value", "i1")])]),
            "compound_with_strings": np.dtype([("text", h5py.string_dtype("utf-8"))]),
            "compound_with_ragged": np.dtype([("ragged", h5py.vlen_dtype(np.dtype("i4")))]),
            "ragged_strings": h5py.vlen_dtype(np.dtype("S2")),
        }
        for name, dtype in datasets.items():
            file.create_dataset(name, (1,), dtype=dtype)
        file.create_dataset("empty_enum", (0,), dtype=datasets["enum"])

    with File(path) as file:
        for name in file.keys():
            with pytest.raises(NotImplementedError):
                file[name].read()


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
    dtype = np.dtype(
        {
            "names": ["name", "extra", "count"],
            "formats": ["S5", [("value", "i1")], ">u4"],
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
