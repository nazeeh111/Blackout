"""Verify the downloadable artifacts against reviewed inputs before publishing."""

from base64 import urlsafe_b64encode
from csv import reader
from hashlib import sha256
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

from tools.bundle import bundle
from tools.source import members
from verify import require


def check_files(archive, expected):
    actual = archive.namelist()
    require(len(actual) == len(expected) and set(actual) == expected, "archive manifest mismatch")
    require(archive.testzip() is None, "damaged archive")
    require(not any(e.extra or e.comment for e in archive.infolist()), "unexpected extra metadata")
    require(all(e.external_attr >> 16 in (0o100644, 0o100755) for e in archive.infolist()), "file mode")


def check_wheel(file):
    prefix = "blackout_coordination-1.0.0.dist-info/"
    files = {p.as_posix() for p in members() if p.parent == Path("blackout") and p.suffix == ".py"}
    files.add("verify.py")
    expected = files | {
        prefix + s for s in ("METADATA", "WHEEL", "RECORD", "entry_points.txt", "licenses/LICENSE")
    }
    with ZipFile(file) as z:
        check_files(z, expected)
        for name in files:
            require(z.read(name) == Path(name).read_bytes(), f"wheel mismatch in {name}")
        require(z.read(prefix + "licenses/LICENSE") == Path("LICENSE").read_bytes(), "license")
        require(z.read(prefix + "METADATA").endswith(Path("README.md").read_bytes()), "description")
        entries = list(reader(StringIO(z.read(prefix + "RECORD").decode())))
        require(len(entries) == len(expected) and {r[0] for r in entries} == expected, "wheel record")
        for name, digest, n in entries:
            if name == prefix + "RECORD":
                require(not digest and not n, "RECORD cannot contain its own digest")
                continue
            data = z.read(name)
            require(
                "sha256=" + urlsafe_b64encode(sha256(data).digest()).rstrip(b"=").decode() == digest,
                "wheel digest",
            )
            require(int(n) == len(data), "wheel file size")


def check_mac(root, archive, page):
    prefix = "Blackout.app/Contents/"
    expected = {
        prefix + s
        for s in (
            "Info.plist",
            "Resources/Blackout.icns",
            "Resources/Blackout.html",
            "MacOS/Blackout",
            "_CodeSignature/CodeResources",
        )
    }
    with ZipFile(archive) as z:
        check_files(z, expected)
        for name in expected:
            require(
                not (root / name).is_symlink() and z.read(name) == (root / name).read_bytes(),
                "native bundle",
            )
        require(z.read(prefix + "Resources/Blackout.html") == page.read_bytes(), "embedded app")
        require(z.read(prefix + "Info.plist") == Path("native/Info.plist").read_bytes(), "plist")
        require(z.getinfo(prefix + "MacOS/Blackout").external_attr >> 16 == 0o100755, "executable mode")


def main():
    root = Path("dist")
    page = root / "Blackout.html"
    source = root / "Blackout-1.0.0-source.zip"
    wheel = root / "blackout_coordination-1.0.0-py3-none-any.whl"
    paper = root / "Blackout-Research.pdf"
    mac = root / "Blackout-macOS-arm64.zip"
    portable = root / "Blackout-offline.zip"
    files = sorted([page, source, wheel, paper, mac, portable])
    require(all(p.is_file() and not p.is_symlink() for p in files), "missing or linked release file")
    require(page.read_text() == bundle(), "standalone app mismatch")
    require(
        paper.read_bytes().startswith(b"%PDF-") and paper.read_bytes().rstrip().endswith(b"%%EOF"),
        "PDF",
    )
    with ZipFile(portable) as z:
        check_files(z, {page.name})
        require(z.read(page.name) == page.read_bytes(), "offline download does not match game")
    with ZipFile(source) as z:
        check_files(z, {"Blackout/" + p.as_posix() for p in members()})
        for p in members():
            require(z.read("Blackout/" + p.as_posix()) == p.read_bytes(), f"source mismatch in {p}")
    check_wheel(wheel)
    check_mac(root, mac, page)
    (root / "SHA256SUMS").write_text(
        "".join(sha256(p.read_bytes()).hexdigest() + "  " + p.name + "\n" for p in files)
    )
    print("Release checks passed", len(files), "files")


if __name__ == "__main__":
    main()
