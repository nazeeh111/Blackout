"""Built-in evidence and file consistency checks. No external services."""

from __future__ import annotations

import json
import re
from base64 import b64encode
from hashlib import sha256
from pathlib import Path

from tools.bundle import bundle
from tools.records import build
from tools.source import members
from verify import require


def main():
    root = Path.cwd()
    public = {p.resolve() for p in members()}
    destinations = public | {parent for p in public for parent in p.parents}
    require(
        (root / "web/records.js").read_text() == build(),
        "web data out of date, rebuild with make portable",
    )
    body = bundle()
    scripts = re.findall(r'<script data-module="[^"]+">(.*?)</script>', body, re.S)
    require(len(scripts) == 7, "missing embedded scripts")
    for script in scripts:
        tag = "sha256-" + b64encode(sha256(script.encode()).digest()).decode()
        require(tag in body, "bad policy hash")
    require(len(re.findall("data:image/png;base64,", body)) == 3, "missing landscape")
    require(len(re.findall("data:font/ttf;base64,", body)) == 2, "missing font")
    for doc in sorted(p for p in public if p.suffix == ".md"):
        for link in re.findall(r"\]\(([^()\n]+)\)", doc.read_text()):
            if link.startswith(("https://", "http://", "#")):
                continue
            target = (doc.parent / link.split("#")[0]).resolve()
            require(
                target.is_relative_to(root) and target in destinations,
                f"bad reference {doc.name} -> {link}",
            )
    for path in sorted(p for p in public if p.suffix == ".json"):
        json.loads(path.read_text(), parse_constant=lambda x: require(False, "nonfinite number " + x))
    print(
        "Local references, evidence records, fonts, landscapes and seven inline script hashes verified."
    )


if __name__ == "__main__":
    main()
