"""Build the docs site locally with the GitHub Pages builder and check it, like the `docs` workflow does on GitHub.

    python3 scripts/check_site.py                 # build into a temporary directory and check it
    python3 scripts/check_site.py --keep _site    # keep the built site

Needs Ruby with Bundler. Gems go to $BUNDLE_PATH (default ~/.cache/contilab-site-gems). The build uses a copy of
docs/ in which `remote_theme: just-the-docs/just-the-docs@vX` becomes `theme: just-the-docs` at the same version
(scripts/site/Gemfile), so it works where codeload.github.com cannot be reached. Checks: the build succeeds, every
internal link and asset resolves, and every JSON-LD block parses. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
GEMFILE = ROOT / "scripts" / "site" / "Gemfile"


class _Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.jsonld: list[str] = []
        self._in_ld = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.links += [a[k] for k in ("href", "src") if a.get(k)]
        self._in_ld = tag == "script" and a.get("type") == "application/ld+json"

    def handle_data(self, data):
        if self._in_ld:
            self.jsonld.append(data)

    def handle_endtag(self, tag):
        self._in_ld = False


def build(dest: Path, baseurl: str) -> None:
    cfg = (DOCS / "_config.yml").read_text()
    m = re.search(r"^remote_theme:\s*just-the-docs/just-the-docs@v?([\w.]+)\s*$", cfg, flags=re.M)
    env = {**os.environ, "JEKYLL_ENV": "production", "PAGES_REPO_NWO": "JonPark0/contilab",
           "BUNDLE_PATH": os.environ.get("BUNDLE_PATH", str(Path.home() / ".cache" / "contilab-site-gems"))}
    if m:
        env["JTD_VERSION"] = m.group(1)
    with tempfile.TemporaryDirectory() as tmp:
        # Jekyll loads the Pages plugins (README index, optional front matter, ...) only from a Gemfile in the working
        # directory, so the build runs in a directory holding the Gemfile and the copy of docs/
        work = Path(tmp)
        shutil.copy(GEMFILE, work / "Gemfile")
        env["BUNDLE_GEMFILE"] = str(work / "Gemfile")
        src = work / "docs"
        shutil.copytree(DOCS, src)
        if m:
            (src / "_config.yml").write_text(cfg.replace(m.group(0), "theme: just-the-docs"))
        subprocess.run(["bundle", "install", "--quiet"], env=env, cwd=work, check=True)
        subprocess.run(["bundle", "exec", "jekyll", "build", "-s", str(src), "-d", str(dest)], env=env, cwd=work,
                       check=True)
    print(f"built {dest} (theme just-the-docs {env.get('JTD_VERSION', '?')}, baseurl {baseurl})")


def check(site: Path, baseurl: str) -> list[str]:
    problems, pages = [], 0
    for path in sorted(site.rglob("*.html")):
        pages += 1
        p = _Page()
        p.feed(path.read_text(encoding="utf-8"))
        for block in p.jsonld:
            try:
                json.loads(block)
            except json.JSONDecodeError as e:
                problems.append(f"{path.relative_to(site)}: JSON-LD does not parse ({e})")
        for link in p.links:
            u = urlparse(link)
            if u.scheme or link.startswith(("#", "mailto:", "//")):
                continue
            target = unquote(u.path)
            if target.startswith(baseurl + "/"):
                t = site / target[len(baseurl) + 1:]
            elif target.startswith("/"):
                problems.append(f"{path.relative_to(site)}: link outside the site base {baseurl}: {link}")
                continue
            else:
                t = (path.parent / target).resolve()
            if t.is_dir():
                t = t / "index.html"
            if not t.exists():
                problems.append(f"{path.relative_to(site)}: broken link {link}")
    print(f"checked {pages} pages")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", type=Path, help="build into this directory and keep it")
    a = ap.parse_args()
    baseurl = re.search(r"^baseurl:\s*(\S+)", (DOCS / "_config.yml").read_text(), flags=re.M).group(1).rstrip("/")
    with tempfile.TemporaryDirectory() as tmp:
        site = a.keep.resolve() if a.keep else Path(tmp) / "_site"
        build(site, baseurl)
        problems = check(site, baseurl)
    for p in problems:
        print(p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
