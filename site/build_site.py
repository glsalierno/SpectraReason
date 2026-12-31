#!/usr/bin/env python3
"""Assemble the GitHub Pages site without changing the reference snapshots."""

from pathlib import Path
import html
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "_site"
REPO = "https://github.com/glsalierno/SpectraReason"

REPORTS = {
    "front": "Front-facing report",
    "debug": "Debug report",
    "static_figures": "Static-figures report",
}


def copy(source: str, target: str) -> None:
    dest = DEST / target
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / source, dest)


def publish_report(name: str, label: str) -> None:
    path = ROOT / "reports" / "reference_snapshots" / name / "REPORT.html"
    source = path.read_bytes()
    if source.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise SystemExit(f"{path.relative_to(ROOT)} is a Git LFS pointer; run git lfs pull")
    for marker in (b"</head>", b"</body>"):
        if source.count(marker) != 1:
            raise SystemExit(f"Expected exactly one {marker.decode()} in {path.relative_to(ROOT)}")

    body = re.search(rb"<body\b[^>]*>", source)
    if len(re.findall(rb"<body\b[^>]*>", source)) != 1 or body is None:
        raise SystemExit(f"Expected exactly one body in {path.relative_to(ROOT)}")

    head = (
        b'<link rel="icon" href="../../favicon.ico" type="image/x-icon" sizes="16x16 32x32 48x48 64x64">'
    )
    if b'name="viewport"' not in source and b"name='viewport'" not in source:
        head += b'<meta name="viewport" content="width=device-width, initial-scale=1">'
    head += (
        b'<link rel="icon" href="../../icon_dark_32.png" type="image/png" sizes="32x32">'
        b'<link rel="apple-touch-icon" href="../../icon_dark_180.png" sizes="180x180">'
        b'<link rel="stylesheet" href="../../reports.css">'
    )

    links = []
    for other, other_label in REPORTS.items():
        current = ' aria-current="page"' if other == name else ""
        links.append(f'<a href="../{other}/REPORT.html"{current}>{html.escape(other_label)}</a>')
    header = (
        '<header class="pub-header"><div class="pub-inner">'
        '<a class="pub-brand" href="../../index.html">'
        '<img src="../../assets/icon_dark_64.png" alt="" width="32" height="32">SpectraReason</a>'
        '<nav aria-label="Site"><a href="../../index.html">Home</a>'
        + "".join(links)
        + "</nav></div></header>"
    ).encode("utf-8")
    footer = (
        '<footer class="pub-footer"><div class="pub-inner">'
        f'<p>SpectraReason · {html.escape(label)} · Reference snapshot</p>'
        f'<nav aria-label="Contact"><a href="../../index.html">Back to home</a>'
        f'<a href="{REPO}/issues">Contact via GitHub comment</a><a href="https://orcid.org/0000-0002-2903-0575">ORCID</a></nav>'
        "</div></footer>"
    ).encode("utf-8")

    result = source[: body.end()] + header + source[body.end() :]
    result = result.replace(b"</head>", head + b"</head>", 1)
    result = result.replace(b"</body>", footer + b"</body>", 1)
    dest = DEST / "reports" / name / "REPORT.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(result)


def main() -> None:
    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.mkdir(parents=True)
    copy("site/index.html", "index.html")
    copy("site/style.css", "style.css")
    copy("site/site.js", "site.js")
    copy("site/og-preview.png", "assets/og-preview.png")
    copy("site/example-report.webp", "assets/example-report.webp")
    vendor = ROOT / "site" / "vendor"
    for path in sorted(vendor.rglob("*")):
        if path.is_file():
            copy(str(path.relative_to(ROOT)), str(path.relative_to(ROOT / "site")))
    copy("site/reports.css", "reports.css")
    for icon in ("favicon.ico", "icon_dark_32.png", "icon_dark_180.png"):
        copy(f"docs/assets/logo/{icon}", icon)
    copy("docs/assets/logo/icon_dark_64.png", "assets/icon_dark_64.png")
    for shot in ("front_report.png", "matlab_spectrum_peaks.png", "region_ruler.png"):
        copy(f"docs/assets/screenshots/{shot}", f"assets/{shot}")
    for name, label in REPORTS.items():
        publish_report(name, label)
    (DEST / ".nojekyll").touch()
    print("Pages site assembled in _site/")


if __name__ == "__main__":
    main()
