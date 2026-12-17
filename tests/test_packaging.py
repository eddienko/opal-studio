"""The declared dependencies: a light base, extras, and the GUI pins kept equal to requirements.txt.

``pip install opal-studio`` gives the light base (what ``opal_studio.core`` needs to open and render an
image); the GUI, TensorFlow, torch and clustering stacks are extras. The exact versions the GUI was tested
with are repeated in the ``gui`` extra, and ``requirements.txt`` (the README's install) holds the same
pins: this test keeps the two from drifting apart.

Run directly: python tests/test_packaging.py
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

HEAVY = {"pyside6", "tensorflow", "torch", "torchvision", "cellpose", "stardist", "deepcell", "scanpy",
         "phenograph", "multiplex2brightfield"}
BASE = ["numpy", "pillow", "tifffile", "imagecodecs", "numcodecs", "typing-extensions"]
EXTRAS = ["analysis", "table", "project", "gui", "tensorflow", "torch", "cluster", "mcp", "all"]
TENSORFLOW_STACK = ["tensorflow", "tensorflow-addons", "tensorflow-io-gcs-filesystem", "protobuf", "spektral",
                    "deepcell", "deepcell-toolbox", "deepcell-tracking", "stardist", "csbdeep"]


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_name(req):
    return norm(re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", req).group(1))


def _strings(block):
    """The quoted strings of a TOML array, comments left out."""
    block = re.sub(r"(?m)^\s*#.*$", "", block)
    return re.findall(r'"([^"]*)"', block)


def pyproject_dependencies():
    """(base requirements, {extra: requirements}) read from pyproject.toml without a TOML library."""
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    project = text[text.index("[project]"):text.index("[project.optional-dependencies]")]
    m = re.search(r"(?ms)^dependencies\s*=\s*\[(.*?)^\]", project)
    base = _strings(m.group(1))
    extras_text = text[text.index("[project.optional-dependencies]"):text.index("[project.scripts]")]
    extras = {}
    for m in re.finditer(r"(?ms)^([a-z0-9_-]+)\s*=\s*\[(.*?)\]\s*$", extras_text.split("\n", 1)[1]):
        extras[m.group(1)] = _strings(m.group(2))
    return base, extras


def pins(requirements):
    """{name: version} of the exact (==) requirements, markers ignored."""
    out = {}
    for r in requirements:
        m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*==\s*([^\s;]+)", r)
        if m:
            out[norm(m.group(1))] = m.group(2)
    return out


def requirements_txt_lines():
    lines = []
    for ln in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines():
        ln = ln.split("#", 1)[0].strip()
        if ln:
            lines.append(ln)
    return lines


def requirements_txt_pins():
    return pins(requirements_txt_lines())


def specifiers(requirements):
    """{name: {version specifier}} with spaces and markers removed: '==1.2', '>=68.0,<70.0.0' ..."""
    out = {}
    for r in requirements:
        m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*([^;]*)", r)
        spec = re.sub(r"\s+", "", m.group(2))
        if spec:
            out.setdefault(norm(m.group(1)), set()).add(spec)
    return out


class Packaging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.extras = pyproject_dependencies()

    def test_base_is_light(self):
        self.assertEqual(sorted(requirement_name(r) for r in self.base), sorted(BASE))
        for r in self.base:
            self.assertNotIn("==", r, "the base carries lower bounds only, never pins: %s" % r)
            self.assertNotIn(requirement_name(r), HEAVY)

    def test_extras_exist(self):
        self.assertEqual(sorted(self.extras), sorted(EXTRAS))

    def test_light_extras_have_no_pins_and_no_gui_stack(self):
        for name in ("analysis", "table", "project"):
            for r in self.extras[name]:
                self.assertNotIn("==", r, "%s: %s" % (name, r))
                self.assertNotIn(requirement_name(r), HEAVY)

    def test_gui_repeats_the_base_pins(self):
        gui = pins(self.extras["gui"])
        for name in ("numpy", "pillow", "tifffile", "imagecodecs", "numcodecs", "scipy", "scikit-image", "numba",
                     "pandas", "anndata", "zarr", "geopandas", "shapely", "pyarrow"):
            self.assertIn(name, gui, "the gui extra must repeat the exact pin of %s" % name)

    def test_extras_pins_equal_requirements_txt(self):
        want = requirements_txt_pins()
        have = {}
        for name in ("gui", "tensorflow", "torch", "cluster"):
            for k, v in pins(self.extras[name]).items():
                self.assertEqual(have.setdefault(k, v), v, "%s is pinned differently in two extras" % k)
        shared = sorted(set(want) & set(have))
        self.assertGreater(len(shared), 25, "too few pins in common with requirements.txt: %s" % shared)
        for k in shared:
            self.assertEqual(have[k], want[k], "%s: pyproject extras pin %s, requirements.txt pins %s" % (k, have[k], want[k]))
        # What requirements.txt pins and the extras do not mention would be missing from `opal-studio[all]`.
        ignored = {"networkx", "contourpy", "llvmlite", "imageio", "pydot", "packaging", "six", "colorama",
                   "threadpoolctl", "numexpr", "flowsom"}      # transitive, or not used by the package itself
        self.assertEqual(sorted(set(want) - set(have) - ignored), [], "pinned in requirements.txt, missing from the extras")
        # The same for every requirement of requirements.txt, ranges included (multiplex2brightfield>=0.2.8,
        # setuptools>=68.0,<70.0.0): its whole specifier must be in one of the pinned stacks' extras.
        want_all = specifiers(requirements_txt_lines())
        have_all = {}
        for name in ("gui", "tensorflow", "torch", "cluster"):
            for k, v in specifiers(self.extras[name]).items():
                have_all.setdefault(k, set()).update(v)
        for k, spec in sorted(want_all.items()):
            if k in ignored:
                continue
            self.assertIn(k, have_all, "%s%s is in requirements.txt but in no extra" % (k, sorted(spec)))
            self.assertTrue(spec <= have_all[k], "%s: requirements.txt has %s, the extras have %s" % (
                k, sorted(spec), sorted(have_all[k])))

    def test_tensorflow_stack_only_where_tensorflow_builds(self):
        pinned = {requirement_name(r): r for r in self.extras["tensorflow"]}
        for name in TENSORFLOW_STACK:
            self.assertIn(name, pinned)
            self.assertIn("python_version < '3.11'", pinned[name], name)

    def test_mcp_keeps_its_python_marker(self):
        self.assertEqual(len(self.extras["mcp"]), 1)
        self.assertIn("python_version >= '3.10'", self.extras["mcp"][0])

    def test_all_includes_every_stack(self):
        self.assertEqual(len(self.extras["all"]), 1)
        inner = re.search(r"\[(.*)\]", self.extras["all"][0]).group(1).split(",")
        self.assertEqual(sorted(inner), sorted(["analysis", "table", "project", "gui", "tensorflow", "torch", "cluster"]))

    def test_requires_python(self):
        text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
        self.assertRegex(text, r'(?m)^requires-python\s*=\s*">=3\.9"\s*$')


if __name__ == "__main__":
    unittest.main(verbosity=2)
