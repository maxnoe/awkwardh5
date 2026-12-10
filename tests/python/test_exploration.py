import h5py
import numpy as np
import pytest
import tables

import awkwardh5


@pytest.fixture
def hdf5_path(tmp_path):
    path = tmp_path / "exploration.h5"
    with tables.open_file(path, mode="w", pytables_sys_attrs=False) as file:
        group = file.create_group("/", "measurements")
        scalar = file.create_array("/", "scalar", np.array(3, dtype=np.int16))
        file.create_array(group, "matrix", np.arange(6, dtype=np.int32).reshape(2, 3))
        file.create_array(group, "empty", np.empty((0, 3), dtype=np.float64))
        file.create_hard_link("/", "alias", group)
        file.create_hard_link(group, "loop", group)
        file.create_soft_link("/", "soft", "/measurements")
        file.create_external_link("/", "external", "missing.h5:/")

        file.root._v_attrs["title"] = "München"
        file.root._v_attrs["signed"] = np.int32(-4)
        file.root._v_attrs["unsigned"] = np.uint64(2**64 - 1)
        file.root._v_attrs["fraction"] = np.float32(0.25)
        file.root._v_attrs["unsupported"] = np.complex64(2 + 3j)
        group._v_attrs["labels"] = np.array([[b"a", b"bc"], [b"", b"d"]], dtype="S2")
        group._v_attrs["empty"] = np.empty((0, 3), dtype=np.int16)
        scalar.attrs["values"] = np.array([[1, -2], [3, 5]], dtype=np.int16)
    return path


def test_explore_file(hdf5_path):
    with awkwardh5.File(hdf5_path) as file:
        root = file.root
        assert isinstance(root, awkwardh5.Group)
        assert root.name == "/"
        assert file["/"].name == "/"
        assert list(file.keys()) == list(root.keys()) == ["alias", "measurements", "scalar"]

        group = file["measurements"]
        assert isinstance(group, awkwardh5.Group)
        assert group.name == "/measurements"
        assert list(group.keys()) == ["empty", "loop", "matrix"]
        matrix = group["matrix"]
        assert isinstance(matrix, awkwardh5.Dataset)
        assert matrix.name == "/measurements/matrix"
        assert matrix.shape == (2, 3)
        assert file["/measurements/matrix"].name == matrix.name
        assert group["/scalar"].shape == ()
        assert group["empty"].shape == (0, 3)

        for path in [
            "absent",
            "measurements/absent",
            "scalar/absent",
            "soft",
            "soft/matrix",
            "external",
        ]:
            with pytest.raises(KeyError):
                file[path]
        with pytest.raises((KeyError, ValueError)):
            file["scalar\0suffix"]


def test_group_values_and_items(hdf5_path):
    with awkwardh5.File(hdf5_path) as file:
        assert [child.name for child in file.root] == ["/alias", "/measurements", "/scalar"]
        group = file["alias"]
        children = group.values()
        assert [type(child) for child in children] == [
            awkwardh5.Dataset,
            awkwardh5.Group,
            awkwardh5.Dataset,
        ]
        assert [child.name for child in children] == [
            "/alias/empty",
            "/alias/loop",
            "/alias/matrix",
        ]
        assert [(name, child.name) for name, child in group.items()] == [
            ("empty", "/alias/empty"),
            ("loop", "/alias/loop"),
            ("matrix", "/alias/matrix"),
        ]


def test_file_and_object_repr(hdf5_path):
    path = str(hdf5_path)
    with awkwardh5.File(hdf5_path) as file:
        assert repr(file) == f"<File path={path!r} mode='r'>"
        assert repr(file.root) == "<Group name='/'>"
        group = file["alias"]
        assert repr(group) == "<Group name='/alias'>"
        dataset = group["matrix"]

    assert repr(dataset) == "<Dataset name='/alias/matrix'>"


def test_walk_is_depth_first_and_handles_hard_link_cycles(hdf5_path):
    with awkwardh5.File(str(hdf5_path)) as file:
        assert [node.name for node in file.walk()] == [
            "/",
            "/alias",
            "/alias/empty",
            "/alias/loop",
            "/alias/matrix",
            "/measurements",
            "/measurements/empty",
            "/measurements/loop",
            "/measurements/matrix",
            "/scalar",
        ]
        assert [node.name for node in file["alias"].walk()] == [
            "/alias",
            "/alias/empty",
            "/alias/loop",
            "/alias/matrix",
        ]


def test_read_attributes(hdf5_path):
    with awkwardh5.File(hdf5_path) as file:
        attrs = file.attrs
        names = {"title", "signed", "unsigned", "fraction", "unsupported"}
        assert set(attrs) == set(attrs.keys()) == set(file.root.attrs) == names
        assert len(attrs) == len(names)
        assert "unsupported" in attrs
        assert "unsupported" in attrs.keys()
        assert "absent" not in attrs
        assert "" not in attrs
        assert "title\0suffix" not in attrs
        assert b"title" not in attrs
        assert "\ud800" not in attrs
        assert type(attrs["title"]) is str
        assert attrs["title"] == "München"
        assert type(attrs["signed"]) is int
        assert attrs["signed"] == -4
        assert type(attrs["unsigned"]) is int
        assert attrs["unsigned"] == 2**64 - 1
        assert type(attrs["fraction"]) is float
        assert attrs["fraction"] == 0.25
        with pytest.raises(NotImplementedError):
            attrs["unsupported"]
        with pytest.raises(KeyError):
            attrs["absent"]
        with pytest.raises((KeyError, ValueError)):
            attrs["title\0suffix"]
        with pytest.raises(TypeError):
            attrs["title"] = "new title"

        group_attrs = file["measurements"].attrs
        labels = group_attrs["labels"]
        assert labels.dtype == np.dtype(object)
        assert labels.shape == (2, 2)
        assert labels.tolist() == [["a", "bc"], ["", "d"]]
        assert group_attrs["empty"].shape == (0, 3)
        assert group_attrs["empty"].dtype == np.dtype(np.int16)
        assert len(file["measurements/matrix"].attrs) == 0
        dataset_attrs = file["scalar"].attrs
        assert len(dataset_attrs) == 1
        assert "values" in dataset_attrs
        values = dataset_attrs["values"]
        np.testing.assert_array_equal(values, [[1, -2], [3, 5]])
        assert values.dtype == np.dtype(np.int16)


def test_attribute_repr(hdf5_path):
    with awkwardh5.File(hdf5_path) as file:
        attrs = file.attrs
        attrs_repr = repr(attrs)
        assert "'title': 'München'" in attrs_repr
        assert "'unsupported': <unsupported HDF5 attribute>" in attrs_repr
        assert repr(attrs.keys()) == repr(dict.fromkeys(attrs).keys())
        values_repr = repr(attrs.values())
        assert values_repr.startswith("dict_values([")
        assert "'München'" in values_repr
        assert "<unsupported HDF5 attribute>" in values_repr

        group_attrs = file["measurements"].attrs
        expected = dict(group_attrs)
        assert repr(group_attrs) == repr(expected)
        assert repr(group_attrs.keys()) == repr(expected.keys())
        assert repr(group_attrs.values()) == repr(expected.values())

        empty_attrs = file["measurements/matrix"].attrs
        assert repr(empty_attrs) == "{}"
        assert repr(empty_attrs.keys()) == "dict_keys([])"
        assert repr(empty_attrs.values()) == "dict_values([])"


def test_variable_length_strings_null_dataspaces_and_big_endian_attributes(tmp_path):
    path = tmp_path / "metadata.h5"
    with h5py.File(path, "w") as file:
        string_dtype = h5py.string_dtype()
        file.attrs.create("title", "Köln", dtype=string_dtype)
        file.attrs.create("words", [["é", "x"], ["", "東京"]], dtype=string_dtype)
        file.attrs.create("empty_words", np.empty((0, 3), dtype=object), dtype=string_dtype)
        file.attrs["null_words"] = h5py.Empty(string_dtype)
        file["null"] = h5py.Empty("uint32")
        file["named_type"] = np.dtype(">i2")
        file["null"].attrs["floats"] = np.array([[1.5, 2.0], [-3.25, 0.0]], dtype=">f8")

    with awkwardh5.File(path) as file:
        assert list(file.keys()) == ["null"]
        with pytest.raises(KeyError):
            file["named_type"]
        assert file["null"].shape is None
        assert file.attrs["null_words"] is None
        empty = file.attrs["empty_words"]
        assert empty.dtype == np.dtype(object)
        assert empty.shape == (0, 3)
        assert file.attrs["title"] == "Köln"
        words = file.attrs["words"]
        assert words.dtype == np.dtype(object)
        assert words.shape == (2, 2)
        assert words.tolist() == [["é", "x"], ["", "東京"]]
        floats = file["null"].attrs["floats"]
        assert floats.dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(floats, [[1.5, 2.0], [-3.25, 0.0]])


def test_file_close_keeps_open_objects_usable(hdf5_path):
    with awkwardh5.File(hdf5_path) as file:
        root = file.root
        dataset = file["scalar"]
        attrs = file.attrs

    with pytest.raises(ValueError):
        _ = file.root
    with pytest.raises(ValueError):
        file["scalar"]
    assert root["scalar"].name == dataset.name
    assert dataset.shape == ()
    assert attrs["title"] == "München"
    file.close()


def test_file_open_errors_include_the_path(tmp_path):
    missing = tmp_path / "missing.h5"
    invalid = tmp_path / "invalid.h5"
    invalid.write_text("invalid HDF5 contents", encoding="utf-8")

    for path in (missing, invalid):
        with pytest.raises(OSError) as exc:
            awkwardh5.File(path)
        assert str(path) in str(exc.value)
