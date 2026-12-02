import awkward as ak
import h5py
import numpy as np
import pytest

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
