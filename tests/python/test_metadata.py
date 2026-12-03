import h5py
import numpy as np
import pytest

import awkwardh5


def test_dataset_storage_layout_and_extent(tmp_path):
    path = tmp_path / "layout.h5"
    with h5py.File(path, "w", libver="v110") as file:
        source = file.create_dataset("contiguous", data=np.arange(4, dtype="i2"))
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_layout(h5py.h5d.COMPACT)
        space = h5py.h5s.create_simple((3,))
        compact = h5py.h5d.create(file.id, b"compact", h5py.h5t.NATIVE_INT32, space, dcpl=dcpl)
        compact.write(h5py.h5s.ALL, h5py.h5s.ALL, np.arange(3, dtype="i4"))

        file.create_dataset(
            "chunked", (0, 3), maxshape=(None, 5), chunks=(2, 3), dtype="i4", track_order=True
        )
        layout = h5py.VirtualLayout(shape=(4,), dtype="i2")
        layout[:] = h5py.VirtualSource(source)
        file.create_virtual_dataset("virtual", layout)
        file["scalar"] = np.int16(42)
        file["null"] = h5py.Empty("i2")

    with awkwardh5.File(path) as file:
        for name, layout, shape, maxshape, chunks, ndim, size, storage_size in [
            ("contiguous", "contiguous", (4,), (4,), None, 1, 4, 8),
            ("compact", "compact", (3,), (3,), None, 1, 3, 12),
            ("chunked", "chunked", (0, 3), (None, 5), (2, 3), 2, 0, 0),
            ("virtual", "virtual", (4,), (4,), None, 1, 4, 0),
            ("scalar", "contiguous", (), (), None, 0, 1, 2),
            ("null", "contiguous", None, None, None, 0, None, 0),
        ]:
            dataset = file[name]
            assert dataset.layout == layout
            assert dataset.shape == shape
            assert dataset.maxshape == maxshape
            assert dataset.chunks == chunks
            assert dataset.ndim == ndim
            assert dataset.size == size
            assert dataset.storage_size == storage_size
            assert dataset.filters == ()
            assert dataset.tracks_attribute_creation_order is (name == "chunked")
            assert dataset.compression is None
            assert dataset.compression_opts is None
            assert dataset.shuffle is False
            assert dataset.fletcher32 is False
            assert dataset.scaleoffset is None


def test_group_storage_and_creation_order(tmp_path):
    path = tmp_path / "groups.h5"
    with h5py.File(path, "w", libver="earliest") as file:
        file.create_group("symbol_table", track_order=False).create_group("child")

    with h5py.File(path, "a", libver="v110") as file:
        gcpl = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
        gcpl.set_attr_creation_order(h5py.h5p.CRT_ORDER_TRACKED)
        compact = h5py.Group(h5py.h5g.create(file.id, b"compact", gcpl=gcpl))
        compact.create_group("child")

        gcpl = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
        gcpl.set_link_creation_order(h5py.h5p.CRT_ORDER_TRACKED)
        dense = h5py.Group(h5py.h5g.create(file.id, b"dense", gcpl=gcpl))
        for i in range(10):
            dense.create_group(f"child{i}")
        dense["alias"] = dense["child0"]
        dense["soft"] = h5py.SoftLink("/missing")
        dense["external"] = h5py.ExternalLink("missing.h5", "/")
        dense["named_type"] = np.dtype("u4")

    with awkwardh5.File(path) as file:
        for name, nlinks, tracks_link_order, tracks_attr_order in [
            ("symbol_table", 1, False, False),
            ("compact", 1, False, True),
            ("dense", 14, True, False),
        ]:
            group = file[name]
            assert group.storage_type == name
            assert group.nlinks == nlinks
            assert group.tracks_link_creation_order is tracks_link_order
            assert group.tracks_attribute_creation_order is tracks_attr_order
            assert group.filters == ()
        dense = file["dense"]

    assert dense.nlinks == 14
    assert len(dense.keys()) == 11


def test_dataset_filter_pipeline(tmp_path):
    path = tmp_path / "filters.h5"
    with h5py.File(path, "w") as file:
        dataset = file.create_dataset(
            "compressed",
            data=np.arange(100, dtype="i2"),
            chunks=(20,),
            compression="gzip",
            compression_opts=6,
            shuffle=True,
            fletcher32=True,
        )
        dcpl = dataset.id.get_create_plist()
        expected = [dcpl.get_filter(i) for i in range(dcpl.get_nfilters())]
        storage_size = dataset.id.get_storage_size()

        file.create_dataset("scaled", (100,), dtype="i2", scaleoffset=2)

    with awkwardh5.File(path) as file:
        dataset = file["compressed"]
        assert dataset.storage_size == storage_size
        assert dataset.compression == "gzip"
        assert dataset.compression_opts == 6
        assert dataset.shuffle is True
        assert dataset.fletcher32 is True
        assert dataset.scaleoffset is None
        assert isinstance(dataset.filters, tuple)
        assert [f.id for f in dataset.filters] == [
            h5py.h5z.FILTER_SHUFFLE,
            h5py.h5z.FILTER_DEFLATE,
            h5py.h5z.FILTER_FLETCHER32,
        ]
        for descriptor, (filter_id, flags, options, name) in zip(
            dataset.filters, expected, strict=True
        ):
            assert isinstance(descriptor, awkwardh5.Filter)
            assert descriptor.id == filter_id
            assert descriptor.name == name.decode()
            assert descriptor.flags == flags
            assert isinstance(descriptor.options, tuple)
            assert descriptor.options == options
        with pytest.raises((AttributeError, TypeError)):
            dataset.filters[0].id = 0

        scaled = file["scaled"]
        assert [f.id for f in scaled.filters] == [h5py.h5z.FILTER_SCALEOFFSET]
        assert scaled.scaleoffset == 2
        assert scaled.compression is None
        assert scaled.compression_opts is None


@pytest.mark.parametrize(
    ("compression", "options", "filter_id"),
    [
        ("lzf", None, h5py.h5z.FILTER_LZF),
        ("szip", ("nn", 8), h5py.h5z.FILTER_SZIP),
        ("szip", ("ec", 8), h5py.h5z.FILTER_SZIP),
    ],
)
def test_dataset_compression_options(tmp_path, compression, options, filter_id):
    if not h5py.h5z.filter_avail(filter_id) or not (
        h5py.h5z.get_filter_info(filter_id) & h5py.h5z.FILTER_CONFIG_ENCODE_ENABLED
    ):
        pytest.skip(f"h5py does not support encoding {compression}")
    path = tmp_path / "compression.h5"
    with h5py.File(path, "w") as file:
        file.create_dataset(
            "data",
            data=np.arange(100, dtype="i2"),
            chunks=(20,),
            compression=compression,
            compression_opts=options,
        )

    with awkwardh5.File(path) as file:
        dataset = file["data"]
        assert [f.id for f in dataset.filters] == [filter_id]
        assert dataset.compression == compression
        assert dataset.compression_opts == options


def test_describe_unknown_dataset_filter(tmp_path):
    path = tmp_path / "unknown_filter.h5"
    filter_id = 65000
    flags = h5py.h5z.FLAG_OPTIONAL
    options = (17, 29)
    with h5py.File(path, "w") as file:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((2,))
        dcpl.set_filter(filter_id, flags, options)
        space = h5py.h5s.create_simple((2,))
        h5py.h5d.create(file.id, b"data", h5py.h5t.NATIVE_INT8, space, dcpl=dcpl)

    with awkwardh5.File(path) as file:
        dataset = file["data"]
        (descriptor,) = dataset.filters
        assert isinstance(descriptor, awkwardh5.Filter)
        assert isinstance(descriptor.name, str)
        assert descriptor.id == filter_id
        assert descriptor.flags == flags
        assert descriptor.options == options
        assert dataset.compression is None
        assert dataset.compression_opts is None
