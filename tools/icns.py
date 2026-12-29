"""Assemble the ten standard PNG representations in an ICNS container."""

import struct
import sys
from pathlib import Path


def chunk(key, data):
    return struct.pack(">4sI", key.encode(), len(data) + 8) + data


def package(folder):
    blocks = []
    for size, normal, retina in [
        (16, "icp4", "ic11"),
        (32, "icp5", "ic12"),
        (128, "ic07", "ic13"),
        (256, "ic08", "ic14"),
        (512, "ic09", "ic10"),
    ]:
        for code, suffix, factor in [(normal, "", 1), (retina, "@2x", 2)]:
            data = (folder / f"icon_{size}x{size}{suffix}.png").read_bytes()
            if (
                data[:8] != bytes.fromhex("89504e470d0a1a0a")
                or struct.unpack(">II", data[16:24]) != (size * factor,) * 2
            ):
                raise ValueError("invalid icon dimensions")
            blocks.append(chunk(code, data))
    return chunk("icns", b"".join(blocks))


if __name__ == "__main__":
    Path(sys.argv[2]).write_bytes(package(Path(sys.argv[1])))
