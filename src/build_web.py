"""Build the browser demo from web/template.html + web/model.json + web/classifier.js.

Writes web/index.html, a single self-contained page you can open by double-clicking.
Usage: python src/build_web.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "web"


def main():
    page = (W / "template.html").read_text()
    clf_js = (W / "classifier.js").read_text().split("if (typeof module")[0]
    page = page.replace("__MODEL__", (W / "model.json").read_text()).replace("__CLASSIFIER__", clf_js)
    (W / "page_fragment.html").write_text(page)
    head = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n')
    # title/meta/link/style go in head, the rest in body
    split = page.index("</style>") + len("</style>")
    (W / "index.html").write_text(head + page[:split] + "\n</head>\n<body>\n" + page[split:] + "\n</body>\n</html>\n")
    print("Wrote", W / "index.html", f"({(W / 'index.html').stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
