"""Bundle the same local code and art into a single, portable, offline HTML file."""

import base64
import re
from hashlib import sha256
from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
MIMES = {".ttf": "font/ttf", ".png": "image/png", ".svg": "image/svg+xml"}


def b64(data):
    return base64.b64encode(data).decode("ascii")


def asset(path):
    p = WEB / path
    return "data:" + MIMES[p.suffix] + ";base64," + b64(p.read_bytes())


def bundle():
    html = (WEB / "index.html").read_text()
    css = (WEB / "style.css").read_text()
    for font in ["space.ttf", "plex.ttf"]:
        css = css.replace("fonts/" + font, asset("fonts/" + font))
    html = html.replace('<link rel="stylesheet" href="style.css">', "<style>" + css + "</style>")
    html = html.replace("art/badge.svg", asset("art/badge.svg"))
    scripts = []
    for file in re.findall(r'<script src="([^"]+)"></script>', html):
        js = (WEB / file).read_text()
        for art in ("umbra", "halo", "cirrus"):
            source = "art/" + art + ".png"
            if source in js:
                js = js.replace(source, asset(source))
        if "</script" in js.lower():
            raise ValueError("unexpected inline script terminator")
        js = js.rstrip() + "\n"
        scripts.append("'sha256-" + b64(sha256(js.encode()).digest()) + "'")
        html = html.replace(
            f'<script src="{file}"></script>', f'<script data-module="{file}">' + js + "</script>"
        )
    csp = (
        "default-src 'none'; script-src "
        + " ".join(scripts)
        + "; style-src 'unsafe-inline'; img-src data:; font-src data:; base-uri 'none'; object-src 'none'; form-action 'none'"
    )
    html = re.sub(
        r'<meta http-equiv="Content-Security-Policy".*?>',
        '<meta http-equiv="Content-Security-Policy" content="' + csp + '">',
        html,
    )
    notices = []
    for f in [
        "NOTICE.md",
        "LICENSE",
        "web/fonts/space-license.txt",
        "web/fonts/plex-license.txt",
        "data/README.md",
    ]:
        notices.append(escape((ROOT / f).read_text()))
    html = html.replace(
        "</body>", '<pre hidden id="attributions">' + "\n\n".join(notices) + "</pre></body>"
    )
    if len(scripts) != 7 or 'src="art/' in html or "script src=" in html:
        raise ValueError("incomplete module manifest")
    return html


def main():
    target = ROOT / "dist/Blackout.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(bundle(), encoding="utf-8")
    # Raw HTML can be shown as plain text by a hosting provider. A single
    # ZIP member also preserves the extension on systems that add ".txt".
    archive = target.with_name("Blackout-offline.zip")
    member = ZipInfo(target.name, (2026, 12, 29, 0, 0, 0))
    member.create_system = 3
    member.compress_type = ZIP_DEFLATED
    member.external_attr = 0o100644 << 16
    with ZipFile(archive, "w") as stream:
        stream.writestr(member, target.read_bytes(), compresslevel=9)
    print(target.name, target.stat().st_size, sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
