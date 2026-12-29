"""Build a reproducible source distribution from an explicit manifest."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

MANIFEST = Path("tools/source-files.txt")


def members():
    """Only include explicitly reviewed paths. Never walk a contributor's data directory."""
    names = MANIFEST.read_text(encoding="utf-8").splitlines()
    if names != sorted(set(names)) or MANIFEST.as_posix() not in names:
        raise ValueError("release manifest must list itself once and be sorted")
    for name in names:
        p = Path(name)
        if (
            not name
            or p.is_absolute()
            or ".." in p.parts
            or p.as_posix() != name
            or (name != ".gitignore" and any(t.startswith(".") for t in p.parts))
            or any(t in ("reviews", "dist", "__pycache__", "build") for t in p.parts)
            or name == "docs/brief.md"
            or not p.is_file()
            or any(t.is_symlink() for t in [p, *p.parents])
            or not p.resolve().is_relative_to(Path.cwd())
        ):
            raise ValueError(f"invalid release input: {name}")
        yield p


def main():
    dist = Path("dist")
    dist.mkdir(exist_ok=True)
    output = dist / "Blackout-1.0.0-source.zip"
    entries = list(members())
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=9) as bundle:
        for p in entries:
            entry = ZipInfo("Blackout/" + p.as_posix(), (2026, 12, 29, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = (
                0o100755 if p.suffix == ".sh" or p.name.startswith("verify") else 0o100644
            ) << 16
            entry.compress_type = ZIP_DEFLATED
            bundle.writestr(entry, p.read_bytes())
    with ZipFile(output) as bundle:
        if bundle.testzip() is not None or len(bundle.namelist()) != len(entries):
            raise ValueError("zip failed integrity check")
    print(output.name, len(entries), "files", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
