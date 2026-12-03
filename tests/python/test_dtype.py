import h5py
import numpy as np
import pytest

import awkwardh5


@pytest.fixture(scope="module")
def dtype_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("dtype") / "metadata.h5"
    enum_dtype = h5py.enum_dtype({"bad": 0, "good": 1}, basetype=">u2")
    compound_dtype = np.dtype(
        {
            "names": ["flag", "position"],
            "formats": [enum_dtype, "<f4"],
            "offsets": [8, 0],
            "itemsize": 12,
        }
    )
    with h5py.File(path, "w") as file:
        file.create_dataset("signed", shape=(), dtype=">i4")
        file.create_dataset("unsigned", shape=(), dtype="<u2")
        file.create_dataset("float", shape=(), dtype=">f8")
        file["named_type"] = np.dtype(">u4")
        committed = file.create_dataset("committed", shape=(), dtype=file["named_type"])
        assert committed.id.get_type().committed()
        file.create_dataset("fixed_ascii", shape=(), dtype=h5py.string_dtype("ascii", 7))
        file.create_dataset("fixed_utf8", shape=(), dtype=h5py.string_dtype("utf-8", 10))
        variable = file.create_dataset("variable_utf8", shape=(), dtype=h5py.string_dtype("utf-8"))
        variable_size = variable.id.get_type().get_size()
        file.create_dataset("compound", shape=(1,), dtype=compound_dtype)
        file.create_dataset("array", shape=(5,), dtype=np.dtype((">i2", (2, 3))))
        file.create_dataset("vlen", shape=(1,), dtype=h5py.vlen_dtype(np.dtype("<i2")))
        file.create_dataset("opaque", shape=(), dtype=h5py.opaque_dtype(np.dtype("V5")))
        file.create_dataset("reference", shape=(), dtype=h5py.ref_dtype)
        scalar = h5py.h5s.create(h5py.h5s.SCALAR)
        h5py.h5d.create(file.id, b"bitfield", h5py.h5t.STD_B16BE, scalar)
        h5py.h5d.create(file.id, b"time", h5py.h5t.UNIX_D32BE, scalar)
    return path, variable_size


@pytest.mark.parametrize(
    ("name", "kind", "itemsize", "byteorder", "signed"),
    [
        ("signed", "integer", 4, "big", True),
        ("unsigned", "integer", 2, "little", False),
        ("float", "float", 8, "big", None),
        ("committed", "integer", 4, "big", False),
    ],
)
def test_numeric_dtype(dtype_path, name, kind, itemsize, byteorder, signed):
    path, _ = dtype_path
    with awkwardh5.File(path) as file:
        dataset = file[name]
        dtype = dataset.dtype
        assert isinstance(dtype, awkwardh5.Datatype)
        with pytest.raises(AttributeError):
            dataset.dtype = None

    del dataset
    assert dtype.kind == kind
    assert dtype.itemsize == itemsize
    assert dtype.byteorder == byteorder
    assert dtype.signed is signed
    assert dtype.encoding is None
    assert dtype.length is None
    assert dtype.is_variable_length is False
    assert dtype.fields is None
    assert dtype.base is None
    assert dtype.shape is None
    assert repr(dtype) == f"<Datatype kind='{kind}' itemsize={itemsize}>"


def test_string_dtypes(dtype_path):
    path, variable_size = dtype_path
    with awkwardh5.File(path) as file:
        for name, encoding, length, itemsize in [
            ("fixed_ascii", "ascii", 7, 7),
            ("fixed_utf8", "utf-8", 10, 10),
            ("variable_utf8", "utf-8", None, variable_size),
        ]:
            dtype = file[name].dtype
            assert dtype.kind == "string"
            assert dtype.itemsize == itemsize
            assert dtype.encoding == encoding
            assert dtype.length == length
            assert dtype.is_variable_length is (length is None)
            assert dtype.base is None
            if length is not None:
                assert dtype.byteorder is None


def test_compound_fields_and_enum_base(dtype_path):
    path, _ = dtype_path
    with awkwardh5.File(path) as file:
        dtype = file["compound"].dtype

    assert dtype.kind == "compound"
    assert repr(dtype) == "<Datatype kind='compound' itemsize=12 nfields=2>"
    assert dtype.itemsize == 12
    assert dtype.byteorder == "mixed"
    fields = dtype.fields
    assert isinstance(fields, dict)
    assert list(fields) == ["flag", "position"]
    flag = fields["flag"]
    position = fields["position"]
    assert isinstance(flag, awkwardh5.Field)
    assert flag.name == "flag"
    assert flag.offset == 8
    assert position.name == "position"
    assert position.offset == 0
    assert position.dtype.kind == "float"
    assert position.dtype.byteorder == "little"
    with pytest.raises(AttributeError):
        flag.offset = 0

    flag_dtype = flag.dtype
    del flag, position, fields, dtype
    assert isinstance(flag_dtype, awkwardh5.Datatype)
    assert flag_dtype.kind == "enum"
    assert flag_dtype.signed is None
    assert flag_dtype.itemsize == 2
    enum_base = flag_dtype.base
    del flag_dtype
    assert enum_base.kind == "integer"
    assert enum_base.signed is False
    assert enum_base.itemsize == 2
    assert enum_base.byteorder == "big"


def test_array_and_vlen_dtypes(dtype_path):
    path, _ = dtype_path
    with awkwardh5.File(path) as file:
        dataset = file["array"]
        assert dataset.shape == (5,)
        array = dataset.dtype
        vlen = file["vlen"].dtype

    assert array.kind == "array"
    assert array.shape == (2, 3)
    assert array.itemsize == 12
    assert array.is_variable_length is False
    assert array.base.kind == "integer"
    assert array.base.byteorder == "big"

    assert vlen.kind == "vlen"
    assert vlen.shape is None
    assert vlen.is_variable_length is True
    assert vlen.base.kind == "integer"
    assert vlen.base.byteorder == "little"


def test_other_datatype_kinds(dtype_path):
    path, _ = dtype_path
    with awkwardh5.File(path) as file:
        for kind in ("opaque", "reference", "bitfield", "time"):
            dtype = file[kind].dtype
            assert dtype.kind == kind
            assert dtype.base is None


def test_native_complex_dtype(tmp_path):
    complex_type = getattr(h5py.h5t, "COMPLEX_IEEE_F32LE", None)
    if complex_type is None or awkwardh5.get_hdf5_version() < (2, 0, 0):
        pytest.skip("native complex datatypes require HDF5 2.0 in both libraries")
    path = tmp_path / "complex.h5"
    with h5py.File(path, "w") as file:
        scalar = h5py.h5s.create(h5py.h5s.SCALAR)
        h5py.h5d.create(file.id, b"complex", complex_type, scalar)

    with awkwardh5.File(path) as file:
        dtype = file["complex"].dtype

    assert dtype.kind == "complex"
    assert dtype.itemsize == 8
    assert dtype.base.kind == "float"
    assert dtype.base.itemsize == 4
    assert dtype.base.byteorder == "little"
