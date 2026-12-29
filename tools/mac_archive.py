"""Zip only the signed app data. Strip filesystem-specific Finder metadata."""

import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def archive(app, output):
    required = {
        "Contents/Info.plist",
        "Contents/Resources/Blackout.icns",
        "Contents/Resources/Blackout.html",
        "Contents/MacOS/Blackout",
        "Contents/_CodeSignature/CodeResources",
    }
    actual = {
        p.relative_to(app).as_posix()
        for p in app.rglob("*")
        if not p.is_dir() and p.name != ".DS_Store"
    }
    if actual != required:
        raise ValueError("unexpected bundle layout")
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=9) as out:
        for p in sorted(app.rglob("*")):
            if p.is_dir() or p.name == ".DS_Store":
                continue
            if not p.is_file() or p.is_symlink():
                raise ValueError(f"unexpected bundle member {p}")
            key = "Blackout.app/" + p.relative_to(app).as_posix()
            info = ZipInfo(key, (2026, 12, 29, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (0o100755 if p.name == "Blackout" else 0o100644) << 16
            info.compress_type = ZIP_DEFLATED
            out.writestr(info, p.read_bytes())
    with ZipFile(output) as out:
        if out.testzip() is not None or len(out.namelist()) != 5:
            raise ValueError("invalid zip")
        for key in required:
            if out.read("Blackout.app/" + key) != (app / key).read_bytes():
                raise ValueError("archive differs from the signed data")


if __name__ == "__main__":
    archive(Path(sys.argv[1]), Path(sys.argv[2]))
