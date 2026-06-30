import awkwardh5


def test_version():
    assert awkwardh5.__version__

def test_get_hdf5_version():
    h5_version = awkwardh5.get_hdf5_version()
    assert isinstance(h5_version, tuple)
    assert len(h5_version) == 3
    assert h5_version >= (1, 10, 0)
