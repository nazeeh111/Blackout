"""Create the pure Python release wheel directly, with no transient build trees.

The normal setuptools backend remains available via pyproject.toml. This
alternate path supports read-mostly directories and uses Python 3.11+ tomllib.
"""

import base64
import csv
import hashlib
import io
import zipfile
from pathlib import Path

import tomllib


def build():
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    name = project["name"]
    version = project["version"]
    dist = name.replace("-", "_") + "-" + version
    info = dist + ".dist-info/"
    meta = "\n".join(
        [
            "Metadata-Version: 2.4",
            f"Name: {name}",
            f"Version: {version}",
            "Summary: " + project["description"],
            "License-Expression: MIT",
            "License-File: LICENSE",
            "Requires-Python: " + project["requires-python"],
            "Description-Content-Type: text/markdown",
            "",
            Path("README.md").read_text(encoding="utf-8"),
        ]
    )
    entry = "[console_scripts]\n" + "".join(f"{k} = {v}\n" for k, v in project["scripts"].items())
    paths = sorted(Path("blackout").glob("*.py")) + [Path("verify.py")]
    files = {p.as_posix(): p.read_bytes() for p in paths}
    files[info + "METADATA"] = meta.encode()
    files[info + "WHEEL"] = (
        b"Wheel-Version: 1.0\nGenerator: blackout-release\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    )
    files[info + "licenses/LICENSE"] = Path("LICENSE").read_bytes()
    files[info + "entry_points.txt"] = entry.encode()
    data = io.StringIO()
    writer = csv.writer(data, lineterminator="\n")
    for k, b in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(b).digest()).decode().rstrip("=")
        writer.writerow((k, "sha256=" + digest, len(b)))
    writer.writerow((info + "RECORD", "", ""))
    files[info + "RECORD"] = data.getvalue().encode()
    output = Path("dist") / (dist + "-py3-none-any.whl")
    output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output, "w") as out:
        for k, b in files.items():
            entry = zipfile.ZipInfo(k, (2026, 12, 29, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            out.writestr(entry, b, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(output) as inp:
        if inp.testzip() is not None or any(inp.read(k) != v for k, v in files.items()):
            raise RuntimeError("wheel readback failed")
    print(output)


if __name__ == "__main__":
    build()
