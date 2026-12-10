import h5py
import numpy as np
import pytest

from awkwardh5 import File


def test_create_and_update_attributes_on_all_objects(tmp_path):
    path = tmp_path / "attributes.h5"
    with File(path, mode="w") as file:
        file.attrs["title"] = "München"
        assert file.root.attrs["title"] == "München"
        file.create_group("group").attrs["count"] = np.uint32(5)
        file.create_dataset("group/data", [1, 2]).attrs["offset"] = np.float32(-0.5)

    with File(path, mode="r+") as file:
        assert file.attrs["title"] == "München"
        assert file["group"].attrs["count"] == 5
        assert file["group/data"].attrs["offset"] == -0.5
        file.root.attrs["title"] = ["雨", ""]
        file["group"].attrs["count"] = np.array([[1, 2]], dtype="i2")
        file["group/data"].attrs["offset"] = b"cm"
        assert file.attrs["title"].tolist() == ["雨", ""]

    with File(path) as file:
        assert list(file.attrs) == ["title"]
        assert file.attrs["title"].tolist() == ["雨", ""]
        assert list(file["group"].attrs) == ["count"]
        assert file["group"].attrs["count"].dtype == np.dtype("i2")
        assert file["group"].attrs["count"].tolist() == [[1, 2]]
        assert list(file["group/data"].attrs) == ["offset"]
        assert file["group/data"].attrs["offset"] == "cm"

    with h5py.File(path) as file:
        title = file.attrs.get_id("title")
        assert title.shape == (2,)
        assert h5py.check_string_dtype(title.dtype) == ("utf-8", None)
        assert file.attrs["title"].tolist() == ["雨", ""]
        count = file["group"].attrs.get_id("count")
        assert count.shape == (1, 2)
        assert count.dtype == np.dtype("i2")
        assert file["group"].attrs["count"].tolist() == [[1, 2]]
        offset = file["group/data"].attrs.get_id("offset")
        assert offset.shape == ()
        assert h5py.check_string_dtype(offset.dtype) == ("ascii", 2)
        assert file["group/data"].attrs["offset"] == b"cm"


@pytest.mark.parametrize("code", ["i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f4", "f8"])
def test_write_numeric_attribute_keeps_width_shape_and_byte_order(tmp_path, code):
    path = tmp_path / "numeric_attribute.h5"
    dtype = np.dtype(code)
    if dtype.kind == "f":
        values = [[np.nan, -0.25], [np.inf, -np.inf]]
    else:
        bounds = np.iinfo(dtype)
        values = [[bounds.min, bounds.max], [1, 0]]
    source = np.empty((2, 4), dtype=dtype.newbyteorder("S"))[:, ::-2]
    source[:] = values
    with File(path, mode="w") as file:
        file.attrs["sample"] = source

    with File(path) as file:
        actual = file.attrs["sample"]
        assert actual.shape == source.shape
        assert actual.dtype == dtype
        np.testing.assert_array_equal(actual, source)

    with h5py.File(path) as file:
        assert file.attrs.get_id("sample").dtype == source.dtype
        assert file.attrs.get_id("sample").shape == source.shape
        np.testing.assert_array_equal(file.attrs["sample"], source)


def test_python_integer_sequence_preserves_uint64_values(tmp_path):
    path = tmp_path / "wide_integers.h5"
    values = [[0, 2**63 + 1], [1, 2**64 - 1]]
    with File(path, mode="w") as file:
        file.attrs["integers"] = values
        assert file.attrs["integers"].tolist() == values

    with h5py.File(path) as file:
        assert file.attrs.get_id("integers").dtype == np.dtype("u8")
        assert file.attrs["integers"].tolist() == values


def test_write_scalar_and_empty_attributes_and_string_arrays(tmp_path):
    path = tmp_path / "shapes.h5"
    labels = np.array([[b"a", b"four"], [b"bc", b""]], dtype="S7")[:, ::-1]
    words = np.array([["é", "x"], ["", "東京"]])[:, ::-1]
    with File(path, mode="w") as file:
        file.attrs["integer"] = np.int16(-7)
        file.attrs["float"] = np.float32(0.25)
        file.attrs["unsigned"] = np.uint64(2**64 - 1)
        file.attrs["text"] = ""
        file.attrs["empty_numeric"] = np.empty((2, 0, 3), dtype="f4")
        file.attrs["empty_strings"] = np.empty((0, 3), dtype="U3")
        file.attrs["empty_bytes"] = np.empty((0, 2), dtype="S5")
        file.attrs["labels"] = labels
        file.attrs["words"] = words

    with File(path) as file:
        assert type(file.attrs["integer"]) is int
        assert file.attrs["integer"] == -7
        assert type(file.attrs["float"]) is float
        assert file.attrs["float"] == 0.25
        assert file.attrs["unsigned"] == 2**64 - 1
        assert file.attrs["text"] == ""
        assert file.attrs["empty_numeric"].shape == (2, 0, 3)
        assert file.attrs["empty_numeric"].dtype == np.dtype("f4")
        assert file.attrs["empty_strings"].shape == (0, 3)
        assert file.attrs["empty_bytes"].shape == (0, 2)
        assert file.attrs["labels"].tolist() == [["four", "a"], ["", "bc"]]
        assert file.attrs["words"].tolist() == words.tolist()

    with h5py.File(path) as file:
        for name, dtype in [("integer", "i2"), ("float", "f4"), ("unsigned", "u8")]:
            assert file.attrs.get_id(name).shape == ()
            assert file.attrs.get_id(name).dtype == np.dtype(dtype)
        assert file.attrs.get_id("text").shape == ()
        assert file.attrs["text"] == ""
        assert file.attrs.get_id("empty_numeric").shape == (2, 0, 3)
        assert file.attrs.get_id("empty_numeric").dtype == np.dtype("f4")
        assert file.attrs.get_id("empty_strings").shape == (0, 3)
        assert h5py.check_string_dtype(file.attrs.get_id("empty_strings").dtype) == ("utf-8", None)
        assert file.attrs.get_id("empty_bytes").shape == (0, 2)
        assert file.attrs.get_id("empty_bytes").dtype == np.dtype("S5")
        assert file.attrs.get_id("labels").dtype == np.dtype("S7")
        assert file.attrs["labels"].tolist() == labels.tolist()
        assert h5py.check_string_dtype(file.attrs.get_id("words").dtype) == ("utf-8", None)
        assert file.attrs["words"].tolist() == words.tolist()


def test_read_only_attribute_writes_rejected_with_same_file_open_for_writing(tmp_path):
    path = tmp_path / "read_only.h5"
    with File(path, mode="w") as writer:
        writer.attrs["original"] = 3
        writer.create_group("group").attrs["original"] = 4
        writer.create_dataset("group/data", [0]).attrs["original"] = 5

        with File(path) as reader:
            for attrs in (reader.attrs, reader["group"].attrs, reader["group/data"].attrs):
                with pytest.raises(OSError):
                    attrs["original"] = 9
                with pytest.raises(OSError):
                    attrs["absent"] = 0

        assert writer.attrs["original"] == 3
        assert writer["group"].attrs["original"] == 4
        assert writer["group/data"].attrs["original"] == 5
        assert "absent" not in writer["group/data"].attrs


@pytest.mark.parametrize(
    "value,exception",
    [
        (True, TypeError),
        ([True, "text"], TypeError),
        ([np.array([True]), ["text"]], TypeError),
        ([7, "text"], TypeError),
        ([-1, 2**63 + 1], OverflowError),
        (np.complex64(1 + 2j), TypeError),
        (np.float16(3), TypeError),
        (np.array([None], dtype=object), TypeError),
        (np.ma.array([1, 2], mask=[False, True]), TypeError),
        ([np.ma.masked, 1], TypeError),
        (["valid", "embedded\0null"], ValueError),
        (b"embedded\0null", ValueError),
        ("\ud800", UnicodeEncodeError),
    ],
)
def test_invalid_attribute_value_does_not_replace_existing_value(tmp_path, value, exception):
    path = tmp_path / "invalid_value.h5"
    with File(path, mode="w") as file:
        file.attrs["original"] = np.array([1, 7], dtype="u2")
        with pytest.raises(exception):
            file.attrs["original"] = value
        with pytest.raises(exception):
            file.attrs["absent"] = value
        assert list(file.attrs) == ["original"]
        assert file.attrs["original"].tolist() == [1, 7]

    with h5py.File(path) as file:
        assert list(file.attrs) == ["original"]
        assert file.attrs.get_id("original").dtype == np.dtype("u2")
        assert file.attrs["original"].tolist() == [1, 7]


def test_attribute_names_allow_unicode_and_reject_empty_and_nul(tmp_path):
    path = tmp_path / "names.h5"
    with File(path, mode="w") as file:
        file.attrs["标题"] = 5
        assert file.attrs["标题"] == 5
        for name in ("", "标题\0suffix"):
            with pytest.raises(ValueError):
                file.attrs[name] = 6
        with pytest.raises(TypeError):
            file.attrs[b"wrong type"] = 7
        assert list(file.attrs) == ["标题"]

    with h5py.File(path) as file:
        assert list(file.attrs) == ["标题"]
        assert file.attrs["标题"] == 5


def test_replace_attributes_created_with_null_dataspace_or_unreadable_datatype(tmp_path):
    path = tmp_path / "external.h5"
    with h5py.File(path, mode="w") as file:
        file.attrs["null"] = h5py.Empty("f8")
        file.attrs["compound"] = np.array((5,), dtype=[("field", "i4")])

    with File(path, mode="r+") as file:
        assert file.attrs["null"] is None
        with pytest.raises(NotImplementedError):
            _ = file.attrs["compound"]
        file.attrs["null"] = np.float64(1.5)
        file.attrs["compound"] = np.array([4, 5], dtype="i2")
        assert file.attrs["null"] == 1.5
        assert file.attrs["compound"].tolist() == [4, 5]

    with h5py.File(path) as file:
        assert set(file.attrs) == {"compound", "null"}
        assert file.attrs.get_id("null").shape == ()
        assert file.attrs["null"] == 1.5
        assert file.attrs.get_id("compound").dtype == np.dtype("i2")
        assert file.attrs["compound"].tolist() == [4, 5]


def test_string_dtype_hints_preserve_hdf5_string_storage(tmp_path):
    path = tmp_path / "string_dtype_hints.h5"
    fixed_utf8 = h5py.string_dtype(encoding="utf-8", length=6)
    vlen_ascii = h5py.string_dtype(encoding="ascii")
    vlen_utf8 = h5py.string_dtype(encoding="utf-8")
    with File(path, mode="w") as file:
        file.attrs["fixed_utf8"] = np.array(["é".encode(), b""], dtype=fixed_utf8)
        file.attrs["vlen_ascii"] = np.array([b"abc", b""], dtype=vlen_ascii)
        file.attrs["vlen_utf8"] = np.array(["π", ""], dtype=vlen_utf8)
        file.attrs["empty_ascii"] = np.empty((2, 0), dtype=vlen_ascii)

    with File(path) as file:
        assert file.attrs["fixed_utf8"].tolist() == ["é", ""]
        assert file.attrs["vlen_ascii"].tolist() == ["abc", ""]
        assert file.attrs["vlen_utf8"].tolist() == ["π", ""]
        assert file.attrs["empty_ascii"].shape == (2, 0)

    with h5py.File(path) as file:
        assert h5py.check_string_dtype(file.attrs.get_id("fixed_utf8").dtype) == ("utf-8", 6)
        assert h5py.check_string_dtype(file.attrs.get_id("vlen_ascii").dtype) == ("ascii", None)
        assert h5py.check_string_dtype(file.attrs.get_id("vlen_utf8").dtype) == ("utf-8", None)
        assert h5py.check_string_dtype(file.attrs.get_id("empty_ascii").dtype) == ("ascii", None)
        assert file.attrs.get_id("empty_ascii").shape == (2, 0)


def test_same_type_and_shape_update_preserves_creation_order(tmp_path):
    path = tmp_path / "order.h5"
    with h5py.File(path, mode="w") as file:
        group = file.create_group("group", track_order=True)
        group.attrs["first"] = np.int16(1)
        group.attrs["second"] = np.int16(2)

    with File(path, mode="r+") as file:
        file["group"].attrs["first"] = np.int16(3)

    with h5py.File(path) as file:
        attrs = file["group"].attrs
        assert list(attrs) == ["first", "second"]
        assert attrs["first"] == 3
        assert attrs["second"] == 2


def test_hdf5_creation_error_keeps_original_attribute(tmp_path):
    path = tmp_path / "compact_attributes.h5"
    with h5py.File(path, mode="w", libver=("earliest", "v108")) as file:
        file.attrs["original"] = np.int16(3)

    with File(path, mode="r+") as file:
        # Exceeds the compact attribute message size of this object header.
        oversized = np.ones(100_000, dtype="i4")
        with pytest.raises(OSError):
            file.attrs["original"] = oversized
        assert list(file.attrs) == ["original"]
        assert file.attrs["original"] == 3

    with h5py.File(path) as file:
        assert list(file.attrs) == ["original"]
        assert file.attrs.get_id("original").dtype == np.dtype("i2")
        assert file.attrs["original"] == 3
