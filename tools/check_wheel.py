"""Check that a built Opal Studio wheel is the pure, light-base release artifact.

    python tools/check_wheel.py dist/opal_studio-<version>-py3-none-any.whl

The wheel is what a DarkRoom workflow (or anyone) installs by URL and SHA-256, so it must be a pure-Python
wheel (no compiled files, any platform), hold `opal_studio/core/` and the modules it imports, and declare the
light base, the extras and the markers designed in docs/CORE-PACKAGING-PROPOSAL.md. Standard library only.
Exit status 0 when every check passes; otherwise the failures are printed and the status is 1.
"""

from __future__ import annotations

import email.parser
import re
import sys
import zipfile
from pathlib import Path

BASE = ["numpy", "pillow", "tifffile", "imagecodecs", "numcodecs", "typing-extensions"]
EXTRAS = ["all", "analysis", "cluster", "gui", "mcp", "project", "table", "tensorflow", "torch"]
TENSORFLOW_STACK = ["tensorflow", "tensorflow-addons", "tensorflow-io-gcs-filesystem", "protobuf", "spektral",
                    "deepcell", "deepcell-toolbox", "deepcell-tracking", "stardist", "csbdeep"]
COMPILED = (".so", ".dll", ".pyd", ".dylib", ".a", ".o", ".exe")
MUST_CONTAIN = ["opal_studio/__init__.py", "opal_studio/core/render.py", "opal_studio/core/source.py",
                "opal_studio/core/dataset.py", "opal_studio/core/masks.py", "opal_studio/contours.py",
                "opal_studio/image_loader.py", "opal_studio/main_window.py", "opal_studio/mcp_server/__main__.py"]


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def check(path):
    problems = []
    path = Path(path)
    if not path.name.endswith("-py3-none-any.whl"):
        problems.append("the file name is not *-py3-none-any.whl: %s" % path.name)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        dist_info = sorted({n.split("/")[0] for n in names if n.split("/")[0].endswith(".dist-info")})
        if len(dist_info) != 1:
            return problems + ["expected one .dist-info directory, found %s" % dist_info]
        wheel_meta = email.parser.Parser().parsestr(z.read(dist_info[0] + "/WHEEL").decode("utf-8"))
        if wheel_meta.get("Root-Is-Purelib") != "true":
            problems.append("WHEEL: Root-Is-Purelib is not true")
        if wheel_meta.get_all("Tag") != ["py3-none-any"]:
            problems.append("WHEEL: tags are %s, not py3-none-any" % wheel_meta.get_all("Tag"))
        for n in names:
            if n.lower().endswith(COMPILED):
                problems.append("a compiled file: %s" % n)
            top = n.split("/")[0]
            if top != "opal_studio" and top not in dist_info:
                problems.append("a file outside opal_studio/ and the dist-info: %s" % n)
            if re.search(r"(^|/)(models|\.git|__pycache__)/|\.(h5|pt|pth|onnx|env)$|(^|/)\.env", n) and "/models.py" not in n:
                problems.append("a model, cache or secret-looking file: %s" % n)
        for n in MUST_CONTAIN:
            if n not in names:
                problems.append("missing %s" % n)
        meta = email.parser.Parser().parsestr(z.read(dist_info[0] + "/METADATA").decode("utf-8"))
    if meta.get("Requires-Python") != ">=3.9":
        problems.append("Requires-Python is %r, not '>=3.9'" % meta.get("Requires-Python"))
    provided = sorted(meta.get_all("Provides-Extra") or [])
    if provided != EXTRAS:
        problems.append("extras are %s, expected %s" % (provided, EXTRAS))
    base, by_extra = [], {}
    for r in meta.get_all("Requires-Dist") or []:
        m = re.search(r"extra\s*==\s*['\"]([^'\"]+)['\"]", r)
        (by_extra.setdefault(m.group(1), []) if m else base).append(r)
    if sorted(norm(re.match(r"[A-Za-z0-9._-]+", r).group(0)) for r in base) != sorted(BASE):
        problems.append("the base requirements are %s, expected %s" % (base, BASE))
    for r in base:
        if "==" in r or ";" in r:
            problems.append("the base must hold unmarked lower bounds only: %s" % r)
    tf = {norm(re.match(r"[A-Za-z0-9._-]+", r).group(0)): r for r in by_extra.get("tensorflow", [])}
    for name in TENSORFLOW_STACK:
        if name not in tf:
            problems.append("tensorflow extra lacks %s" % name)
        elif not re.search(r"python_full_version\s*<\s*['\"]3\.11|python_version\s*<\s*['\"]3\.11", tf[name]):
            problems.append("no python < 3.11 marker on %s" % tf[name])
    mcp = by_extra.get("mcp", [])
    if len(mcp) != 1 or not re.search(r"python_(full_)?version\s*>=\s*['\"]3\.10", mcp[0]):
        problems.append("the mcp extra lost its python >= 3.10 marker: %s" % mcp)
    gui = {norm(re.match(r"[A-Za-z0-9._-]+", r).group(0)): r for r in by_extra.get("gui", [])}
    for name in ("numpy", "pillow", "scipy", "numcodecs", "zarr", "pandas", "anndata"):
        if "==" not in gui.get(name, ""):
            problems.append("the gui extra does not pin %s exactly: %s" % (name, gui.get(name)))
    return problems


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    problems = check(argv[1])
    for p in problems:
        print("FAIL:", p)
    if not problems:
        print("OK: %s is a pure py3-none-any wheel with the designed light base, extras and markers" % Path(argv[1]).name)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
