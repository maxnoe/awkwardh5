import argparse
from pathlib import Path

import numpy as np
import tables

parser = argparse.ArgumentParser()
parser.add_argument("base", type=Path)


def simple_array(base: Path):
    path = base / "simple.h5"
    with tables.open_file(path, "w") as f:
        data = f.create_array("/", "data", np.arange(10, dtype=np.int64))
        data.attrs["offset"] = np.int32(-5)
    return path


def main(args=None):
    args = parser.parse_args(args)
    args.base.mkdir(exist_ok=True, parents=True)

    simple_array(args.base)


if __name__ == "__main__":
    main()
