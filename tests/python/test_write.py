import os
import re
import traceback

import awkward as ak
import h5py
import numpy as np
import pytest

from awkwardh5 import Dataset, File, Group


def test_create_file_groups_and_dataset(tmp_path):
    path = tmp_path / "created.h5"
    with File(path, mode="w") as file:
        assert "mode='w'" in repr(file)
        run = file.create_group("run")
        events = run.create_group("events")
        dataset = run.create_dataset("events/counts", [[1, 2], [3, 4]])
        calibration = events.create_group("/calibración")
        gain = file.create_dataset("calibración/gain", np.array([0.5, 2.0], dtype="f4"))
        assert isinstance(events, Group)
        assert isinstance(dataset, Dataset)
        assert events.name == "/run/events"
        assert dataset.name == "/run/events/counts"
        assert calibration.name == "/calibración"
        assert gain.name == "/calibración/gain"
        assert dataset.shape == dataset.maxshape == (2, 2)

    assert events["counts"].name == dataset.name
    assert ak.to_list(dataset.read()) == [[1, 2], [3, 4]]
    del run, events, calibration, dataset, gain

    with File(path) as file:
        assert "mode='r'" in repr(file)
        assert file.keys() == ["calibración", "run"]
        assert file["run/events"].keys() == ["counts"]
        assert ak.to_list(file["calibración/gain"].read()) == [0.5, 2.0]

    with h5py.File(path) as file:
        assert isinstance(file["run/events"], h5py.Group)
        np.testing.assert_array_equal(file["run/events/counts"][:], [[1, 2], [3, 4]])
        assert file["run/events/counts"].maxshape == (2, 2)
        assert file["calibración/gain"].dtype == np.dtype("f4")
        np.testing.assert_array_equal(file["calibración/gain"][:], [0.5, 2.0])


def test_file_modes_update_and_truncate(tmp_path):
    path = tmp_path / "modes.h5"
    for mode in ("r", "r+"):
        with pytest.raises(OSError, match="modes[.]h5"):
            File(path, mode=mode)
        assert not path.exists()

    with h5py.File(path, "w") as file:
        file["original"] = np.int16(19)

    with pytest.raises(ValueError):
        File(path, mode="a")

    with File(path, mode="r+") as file:
        assert "mode='r+'" in repr(file)
        assert ak.to_list(file["original"].read()) == [19]
        file.create_group("added")

    with h5py.File(path) as file:
        assert list(file) == ["added", "original"]
        assert file["original"][()] == 19

    with File(path, mode="w") as file:
        assert file.keys() == []
        file.create_group("replacement")

    with h5py.File(path) as file:
        assert list(file) == ["replacement"]


def test_update_of_open_read_only_file_reports_hdf5_stack(tmp_path, capfd):
    path = tmp_path / "read_only.h5"
    with File(path, mode="w"):
        pass

    with File(path):
        with pytest.raises(OSError, match="Error opening file") as error:
            File(path, mode="r+")

    message = str(error.value)
    assert repr(str(path)) in message.splitlines()[0]
    assert re.search(r"\bH5Fopen\b[^\n]*H5F\.c:\d+", message)
    assert "already open for read-only" in message
    assert isinstance(error.value.__context__, RuntimeError)
    rendered = "".join(traceback.format_exception(error.value))
    assert "Traceback (most recent call last)" in rendered
    assert rendered.count("HDF5 error stack:") == 1
    assert rendered.count("already open for read-only") == 1
    assert "OSError: Error opening file" in rendered
    assert capfd.readouterr().err == ""


def test_open_invalid_hdf5_file_reports_hdf5_stack(tmp_path, capfd):
    path = tmp_path / "invalid.h5"
    path.write_text("plain text", encoding="utf-8")

    with pytest.raises(OSError, match="Error opening file") as error:
        File(path)

    message = str(error.value)
    assert "H5Fopen" in message
    assert "file signature not found" in message
    assert capfd.readouterr().err == ""


@pytest.mark.skipif(os.name != "posix", reason="POSIX paths may contain undecodable bytes")
def test_missing_path_with_undecodable_byte_reports_hdf5_stack(tmp_path, capfd):
    path = tmp_path / "missing_\udcff.h5"

    with pytest.raises(OSError, match="Error opening file") as error:
        File(path)

    message = str(error.value)
    assert repr(str(path)) in message.splitlines()[0]
    assert "H5Fopen" in message
    assert capfd.readouterr().err == ""


def test_create_existing_group_reports_hdf5_stack(tmp_path, capfd):
    with File(tmp_path / "groups.h5", mode="w") as file:
        file.create_group("existing")
        with pytest.raises(OSError, match="Error creating HDF5 group") as error:
            file.create_group("existing")

        message = str(error.value)
        assert "H5Gcreate2" in message
        assert "name already exists" in message
        rendered = "".join(traceback.format_exception(error.value))
        assert rendered.count("HDF5 error stack:") == 1
        with pytest.raises(KeyError, match="missing"):
            file["missing"]

    assert capfd.readouterr().err == ""


def test_read_only_mode_with_another_writable_handle(tmp_path):
    path = tmp_path / "simultaneous.h5"
    with File(path, mode="w") as writer:
        writer.create_group("existing")
        with File(path) as reader:
            with pytest.raises(OSError):
                reader.create_group("unexpected")
            with pytest.raises(OSError):
                reader["existing"].create_dataset("unexpected", [1])
        assert writer.keys() == ["existing"]
        assert writer["existing"].keys() == []


@pytest.mark.parametrize("code", ["i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f4", "f8"])
def test_create_numeric_dataset_preserves_shape_dtype_and_values(tmp_path, code):
    path = tmp_path / "numeric.h5"
    dtype = np.dtype(code)
    if dtype.kind == "f":
        values = [0.25, -100.5, 1.5, np.inf, -np.inf, np.nan]
    else:
        limits = np.iinfo(dtype)
        values = [limits.min, limits.max, 1, 0, limits.max // 2, 2]

    # Exercise opposite byte order, negative strides, and noncontiguous rows.
    source = np.empty((2, 6), dtype=dtype.newbyteorder("S"))[:, ::-2]
    source[:] = np.array(values, dtype=dtype).reshape(2, 3)
    with File(path, mode="w") as file:
        file.create_dataset("data", source)

    with File(path) as file:
        data = file["data"]
        assert data.shape == data.maxshape == (2, 3)
        result = data.read()
        assert str(ak.type(result)) == f"2 * 3 * {dtype.name}"
        np.testing.assert_array_equal(ak.to_numpy(result), source)

    with h5py.File(path) as file:
        data = file["data"]
        assert data.shape == data.maxshape == (2, 3)
        assert data.dtype == source.dtype
        np.testing.assert_array_equal(data[:], source)


def test_create_scalar_and_empty_datasets(tmp_path):
    path = tmp_path / "dataspaces.h5"
    empty = np.empty((2, 0, 3), dtype="u2")
    with File(path, mode="w") as file:
        file.create_dataset("scalar", np.int32(-42))
        file.create_dataset("empty", empty)

    with File(path) as file:
        scalar = file["scalar"]
        assert scalar.shape == scalar.maxshape == ()
        assert ak.to_list(scalar.read()) == [-42]
        dataset = file["empty"]
        assert dataset.shape == dataset.maxshape == empty.shape
        assert str(ak.type(dataset.read())) == "2 * 0 * 3 * uint16"

    with h5py.File(path) as file:
        assert file["scalar"].shape == ()
        assert file["scalar"].dtype == np.dtype("i4")
        assert file["scalar"][()] == -42
        assert file["empty"].shape == file["empty"].maxshape == empty.shape
        assert file["empty"].dtype == empty.dtype


@pytest.mark.parametrize("dtype", ["?", "f2", "c8", "O", "S2", "U2", [("x", "i4")]])
def test_create_dataset_rejects_unsupported_datatype_without_creating_link(tmp_path, dtype):
    with File(tmp_path / "unsupported.h5", mode="w") as file:
        with pytest.raises(TypeError):
            file.create_dataset("data", np.zeros(2, dtype=dtype))
        assert file.keys() == []


@pytest.mark.parametrize(
    "source",
    [
        np.ma.array([1, 2], dtype="i2", mask=[False, True]),
        [np.ma.array([1, 2], dtype="i2", mask=[False, True])],
        (np.ma.masked, 1),
    ],
)
def test_create_dataset_rejects_masked_values_without_creating_link(tmp_path, source):
    with File(tmp_path / "masked.h5", mode="w") as file:
        with pytest.raises(TypeError):
            file.create_dataset("data", source)
        assert file.keys() == []


def test_create_rejects_invalid_destinations(tmp_path):
    path = tmp_path / "destinations.h5"
    with File(path, mode="w") as file:
        file.create_group("group")
        file.create_dataset("data", [1, 2])
        for name in ("", "/", "bad\0name"):
            with pytest.raises(ValueError):
                file.create_group(name)
            with pytest.raises(ValueError):
                file.create_dataset(name, [0])
        for name in ("group", "data", "missing/child", "data/child"):
            with pytest.raises(OSError):
                file.create_group(name)
            with pytest.raises(OSError):
                file.create_dataset(name, [0])
        assert file.keys() == ["data", "group"]
        assert ak.to_list(file["data"].read()) == [1, 2]

    with File(path) as file:
        with pytest.raises(OSError):
            file.create_group("read_only")
        with pytest.raises(OSError):
            file["group"].create_dataset("read_only", [1])
        assert file.keys() == ["data", "group"]
        assert file["group"].keys() == []


def test_create_reports_duplicate_names_with_non_utf8_bytes(tmp_path):
    with File(tmp_path / "raw_names.h5", mode="w") as file:
        group_name = "group\udcff"
        dataset_name = "data\udcfe"
        file.create_group(group_name)
        file.create_dataset(dataset_name, [1])
        with pytest.raises(OSError):
            file.create_group(group_name)
        with pytest.raises(OSError):
            file.create_dataset(dataset_name, [2])
        assert file[group_name].name == f"/{group_name}"
        assert ak.to_list(file[dataset_name].read()) == [1]


def test_create_traverses_hard_linked_groups_only(tmp_path):
    path = tmp_path / "links.h5"
    external_path = tmp_path / "external.h5"
    with h5py.File(external_path, "w") as file:
        file.create_group("external")
    with h5py.File(path, "w") as file:
        group = file.create_group("group")
        file["hard"] = group
        file["soft"] = h5py.SoftLink("/group")
        file["external"] = h5py.ExternalLink(external_path.name, "/external")

    with File(path, mode="r+") as file:
        assert file.create_group("hard/child").name == "/hard/child"
        for link in ("soft", "external"):
            with pytest.raises(OSError):
                file.create_group(f"{link}/unexpected")
            with pytest.raises(OSError):
                file.create_dataset(f"{link}/data", [1])

    with h5py.File(path) as file:
        assert list(file["group"]) == ["child"]
    with h5py.File(external_path) as file:
        assert list(file["external"]) == []
