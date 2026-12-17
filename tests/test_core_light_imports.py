"""The analysis core runs without the GUI, TensorFlow, torch and the other heavy stacks.

``opal_studio.core`` is meant to be usable on its own (the MCP server and, in
a DarkRoom workflow, a batch job). This test proves that nothing the core needs
at import time, or on the paths below, comes from a package a light install
would not have.

Every check runs in a fresh interpreter in which a ``sys.meta_path`` finder, put
first before anything is imported, raises ``ImportError`` for the blocked
packages. The finder also records each attempt, so an import that the code
swallows in ``try/except`` is still found.

Two tiers:

* LIGHT blocks PySide6, tensorflow, torch, cellpose, stardist, deepcell,
  instanseg, scanpy, phenograph and multiplex2brightfield, and the packages derived
  from them (torchvision, keras, csbdeep, cellpose_omni, tensorflow_addons). numpy, scipy,
  scikit-image, numba, pandas, anndata, tifffile, zarr, Pillow and so on stay
  allowed. Every module of ``opal_studio.core`` and the top-level modules it
  imports are imported, and the paths of the analysis are run end to end.
* BARE also blocks numba, scipy, scikit-image, scikit-learn, pandas, anndata,
  tifffile, zarr, numcodecs, h5py, geopandas, shapely, pyarrow, cv2, matplotlib,
  imagecodecs and the EXTRA_WATCHED set (dask, xarray, spatialdata, jax, umap,
  yaml, tqdm, seaborn ...), so that only numpy and Pillow are left: ``render_image`` without overlays (the first
  target of the workflow packaging) must run there.

Per module the test lists what it needs from outside (the third-party packages
in ``sys.modules`` after the import). It fails if a module needs one of the
WATCHED packages that the EXPECTED table below does not allow it; other packages
that show up (dependencies of the watched ones, which differ between versions)
are listed but not judged. The numpy-and-Pillow tier judges everything: nothing
else may be imported. Run the test directly or with ``-s`` to see the list.

Run directly: python tests/test_core_light_imports.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CORE_DIR = REPO / "opal_studio" / "core"

# Never imported by the paths under test (a light install must not need them).
# The last five are derived packages that import the ones before them.
LIGHT_BLOCKED = ["PySide6", "tensorflow", "torch", "cellpose", "stardist", "deepcell",
                 "instanseg", "scanpy", "phenograph", "multiplex2brightfield",
                 "torchvision", "keras", "csbdeep", "cellpose_omni", "tensorflow_addons"]
# Further packages that a light core must not need; also judged per module (WATCHED).
EXTRA_WATCHED = ["dask", "xarray", "spatialdata", "jax", "keras", "torchvision", "umap", "yaml", "tqdm",
                 "seaborn", "psutil", "natsort", "mahotas", "igraph", "leidenalg", "louvain", "flowsom"]
# Everything but numpy and Pillow (no-overlay render path).
BARE_BLOCKED = LIGHT_BLOCKED + EXTRA_WATCHED + ["numba", "scipy", "skimage", "sklearn", "pandas", "anndata",
                                "tifffile", "zarr", "numcodecs", "h5py", "geopandas", "shapely",
                                "pyarrow", "cv2", "matplotlib", "imagecodecs"]

# The top-level modules of opal_studio that the core imports (at module level or in
# a function). The ones that only the segmentation paths reach are included to
# show that merely importing them is light.
TOP_LEVEL_HELPERS = ["cell_area", "clustering", "contours", "deconvolution", "dimensionality_reduction",
                     "image_loader", "model_store", "project_io", "region_io", "remove_hotpixels",
                     "segmentation_engine", "uber", "watershed"]

# What importing a module may need from outside (third-party top-level packages, besides
# opal_studio itself). A new entry is a decision, not a convenience: it is what a light
# install has to carry.
EXPECTED = {
    "core.cell_table": {"numpy"},
    "core.channels": set(),
    "core.cluster": {"numpy"},
    "core.dataset": {"numpy"},
    "core.display": {"numpy"},
    "core.io_formats": {"numpy"},
    "core.masks": {"numpy", "scipy", "skimage"},
    "core.models": set(),
    "core.phenotype": {"numpy"},
    "core.positivity": {"numpy"},
    "core.preprocess": {"numpy"},
    "core.project": {"numpy"},
    "core.render": {"numpy"},
    "core.segment": {"numpy"},
    "core.source": {"numpy"},
    "cell_area": {"numpy"},
    "clustering": {"numpy"},
    "contours": {"numpy", "numba", "llvmlite", "scipy", "yaml"},   # numba imports scipy and yaml when installed
    "deconvolution": {"numpy"},
    "dimensionality_reduction": {"numpy"},
    "image_loader": {"numpy", "tifffile", "numcodecs", "imagecodecs"},          # tifffile imports imagecodecs
    "model_store": set(),
    "project_io": {"numpy", "numcodecs"},
    "region_io": set(),
    "remove_hotpixels": {"numpy", "scipy"},
    "segmentation_engine": {"numpy"},
    "uber": {"numpy", "scipy", "skimage"},
    "watershed": {"numpy", "scipy", "skimage"},
}

# The third-party packages the table above is about. A package outside this set that shows up in the
# list (charset_normalizer, msgpack ...) is a dependency of one of these, differs between versions
# and is listed but not judged.
WATCHED = set(LIGHT_BLOCKED) | set(BARE_BLOCKED) | set(EXTRA_WATCHED) | {"numpy", "PIL", "llvmlite", "imagecodecs",
                                                                           "networkx", "imageio"}

# Runs in the fresh interpreter: argv = repo, scenario, blocked (comma separated).
PROBE = r'''
import json, os, sys, sysconfig, traceback, importlib, importlib.util

repo, scenario, blocked = sys.argv[1], sys.argv[2], set(filter(None, sys.argv[3].split(",")))
extra_ours = sys.argv[4:]          # self-test only: directories whose code counts as Opal's
sys.path.insert(0, repo)
stdlib_dirs = {os.path.realpath(sysconfig.get_paths()[k]) for k in ("stdlib", "platstdlib")}


def in_stdlib(filename):
    if filename.startswith("<"):
        return False
    path = os.path.realpath(filename)
    return (any(path.startswith(d) for d in stdlib_dirs)
            and "site-packages" not in path and "dist-packages" not in path)


class Blocker:
    def __init__(self, names):
        self.names, self.attempts, self.library = set(names), [], []

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.names:
            # The importer is the first frame that is neither the import machinery (<frozen ...>) nor the
            # standard library: so importlib.import_module(...) called from Opal's code counts as Opal's.
            f = sys._getframe(1)
            while f is not None and (f.f_code.co_filename.startswith("<frozen") or in_stdlib(f.f_code.co_filename)):
                f = f.f_back
            who = os.path.realpath(f.f_code.co_filename) if f is not None else "?"
            # Opal's own code, or a library that probes for an optional package (anndata tries torch).
            ours = [os.path.realpath(os.path.join(repo, "opal_studio"))] + [os.path.realpath(d) for d in extra_ours]
            (self.attempts if any(who.startswith(d) for d in ours) else self.library).append(name)
            raise ImportError("blocked by test_core_light_imports: " + name)
        return None


blocker = Blocker(blocked)
already = sorted(n for n in sys.modules if n.split(".")[0] in blocked)
sys.meta_path.insert(0, blocker)

def is_stdlib(top):
    if top in getattr(sys, "stdlib_module_names", ()):
        return True
    mod = sys.modules.get(top)
    origin = getattr(getattr(mod, "__spec__", None), "origin", None)
    if origin in (None, "built-in", "frozen"):
        return origin is not None or top.startswith("_")
    origin = os.path.realpath(origin)
    return (any(origin.startswith(d) for d in stdlib_dirs)
            and "site-packages" not in origin and "dist-packages" not in origin)


def outside():
    tops = {n.split(".")[0] for n in sys.modules}
    # cython_runtime is numpy's pseudo-module; packaging is imported by Pillow's FreeTypeFont inside
    # try/except ImportError and by lazy_loader (a scikit-image dependency); typing_extensions is a backport that
    # Pillow and numpy pull in on old Pythons: none is a requirement of the core.
    noise = {"cython_runtime", "packaging", "lazy_loader", "typing_extensions"}
    return sorted(t for t in tops if not t.startswith("_") and t != "opal_studio" and t not in noise
                  and not is_stdlib(t))


def need_block():
    # The blocker itself must work: if it did not, the test would prove nothing.
    for n in sorted(blocked):
        try:
            importlib.import_module(n)
        except ImportError as e:
            assert "blocked by test_core_light_imports" in str(e), (n, str(e))
        else:
            raise AssertionError("%s was imported although blocked" % n)
    blocker.attempts.clear()
    blocker.library.clear()


def import_numpy():
    # Not at the top: an "import:" scenario must show what the module itself needs.
    global np
    import numpy as np


def grid_labels(h, w, step, size):
    lab = np.zeros((h, w), np.int32)
    n = 0
    for y in range(2, h - size, step):
        for x in range(2, w - size, step):
            n += 1
            lab[y:y + size, x:x + size] = n
    return lab


def make_dataset(n_channels=3, h=160, w=200):
    from opal_studio.core.source import ArraySource
    from opal_studio.core.dataset import Dataset, Layer
    rng = np.random.default_rng(0)
    labels = grid_labels(h, w, 40, 30)
    data = rng.integers(0, 50, (n_channels, h, w)).astype(np.uint16)
    for c in range(n_channels):
        data[c][labels > 0] += np.uint16(400 * ((labels[labels > 0] + c) % 2))   # half the cells bright
    ds = Dataset.from_source(ArraySource(data, ["M%d" % i for i in range(n_channels)], pixel_size=0.5))
    ds.layers.append(Layer("cells", "mask", data=labels))
    return ds


def png_ok(png):
    assert png[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"


def decode(png):
    import io
    from PIL import Image
    png_ok(png)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def varied(img, minimum=20):
    """At least `minimum` different colours: not a blank or flat picture."""
    return len({tuple(p) for p in img.reshape(-1, 3)[::7].tolist()}) >= minimum


out = {}
need_block()


def run():
    kind, _, what = scenario.partition(":")
    if kind == "plant":
        # Self-test: a module of "ours" (extra_ours) that swallows an importlib import of a blocked package.
        sys.path.insert(0, what)
        import planted
        planted.f()
        return
    if kind == "import":
        importlib.import_module("opal_studio." + what)
        return
    import_numpy()
    channels = lambda ds: ds.layers_of("channel")
    mask = lambda ds: ds.layers_of("mask")[0]
    if what == "render_composite":
        from opal_studio.core.render import render_image
        ds = make_dataset()
        png, text = render_image(ds, channels=channels(ds), mode="composite", brightness=4,
                                 limits={"default": [0, "99%"]}, colors={"M0": "blue", "M1": "green", "M2": "#ff0000"},
                                 size=400)
        img = decode(png)
        assert "Composite as the GUI" in text, text
        assert 200 <= max(img.shape[:2]) <= 400 and min(img.shape[:2]) >= 100, img.shape      # the requested size
        assert varied(img), "the composite is flat"
        # blue, green and red cells: each colour channel carries signal somewhere
        assert all(img[..., c].max() > 100 for c in range(3)), "a colour is missing from the composite"
        png, text = render_image(ds, channels=channels(ds)[:2], mode="panels", size=400)
        img2 = decode(png)
        assert "panels" in text, text
        assert varied(img2) and img2.shape[1] > img.shape[1] // 2, img2.shape
    elif what in ("render_overlay_outline", "render_overlay_fill"):
        from opal_studio.core.render import render_image
        ds = make_dataset()
        style = "outline" if what.endswith("outline") else "fill"
        plain = decode(render_image(ds, channels=channels(ds)[:1], size=600)[0])
        png, text = render_image(ds, channels=channels(ds)[:1], overlays=[mask(ds)], style=style, size=600)
        img = decode(png)
        assert ("outlined." if style == "outline" else "filled.") in text, text      # not silently the other style
        assert img.shape == plain.shape and (img != plain).any(), "the overlay drew nothing"
    elif what == "positivity_and_gate":
        from opal_studio.core import phenotype, positivity
        ds = make_dataset()
        lab = mask(ds).labels()
        n = int(lab.max())
        for method in ("otsu", "triangle", "li", "yen", "isodata"):
            summary = positivity.threshold_positivity(ds, mask(ds), method=method, log=lambda *a: None)
            assert summary["cells"] == n and len(summary["layers"]) == 3, (method, summary["cells"])
            means_by = ds.measurements.means
            for name, thr in summary["thresholds"].items():
                c = int(name[1:])
                means = np.asarray(means_by[name])[1:n + 1]
                bright = (np.arange(1, n + 1) + c) % 2 == 1               # the cells made bright in make_dataset
                assert means[bright].min() > 300 > means[~bright].max(), (name, "cell means are not two populations")
                # any sane threshold lies between the two populations' extremes, and the call is mean > threshold
                # (triangle puts its threshold next to the bright peak, so it is only held below the brightest cell)
                top = means[bright].max() if method == "triangle" else means[bright].min()
                assert means[~bright].min() - 25 < thr < top, (method, name, thr)
                layer = [l for l in ds.layers_of("positivity") if l.source_marker == name][0]
                states = np.asarray(layer.pos_lut)[1:n + 1]
                assert (states == np.where(means > thr, 2, 1)).all(), (method, name)
                if method != "triangle":
                    assert (states[bright] == 2).all(), (method, name, "a bright cell is not positive")
                else:
                    assert (states[bright] == 2).any(), (method, name)
        positivity.threshold_positivity(ds, mask(ds), method="otsu", log=lambda *a: None)   # the gate uses the otsu calls
        maps = phenotype.positivity_maps(
            [(l.source_marker, l.data, l.pos_lut) for l in ds.layers_of("positivity")])
        # A: M0 positive, B: M0 negative: two disjoint populations (odd and even labels)
        defs = phenotype.definitions(["A", "B"], {("M0", "A"): 1, ("M0", "B"): 2}, ["M0"])
        types, unknown = phenotype.gate(maps, defs)
        got = {name: m for name, m, _ in types}
        assert set(got) == {"A", "B"}, list(got)
        lut = np.asarray([l for l in ds.layers_of("positivity") if l.source_marker == "M0"][0].pos_lut)
        pos_ids, neg_ids = np.flatnonzero(lut == 2), np.flatnonzero(lut[:n + 1] == 1)
        pos_ids, neg_ids = pos_ids[pos_ids > 0], neg_ids[neg_ids > 0]
        assert pos_ids.size and neg_ids.size, "otsu called every cell the same"
        assert (got["A"] > 0).tolist() == np.isin(lab, pos_ids).tolist(), "A is not the positive cells"
        assert (got["B"] > 0).tolist() == np.isin(lab, neg_ids).tolist(), "B is not the negative cells"
        assert not (got["A"] > 0)[got["B"] > 0].any(), "the two types overlap"
        assert unknown is None or not unknown.any()
    elif what == "masks":
        from opal_studio.core import masks
        ds = make_dataset()
        lab = mask(ds).labels()
        for fn in (masks.expand_labels_labelmap, masks.expand_labels_watershed):
            grown = fn(lab, 3)
            assert (grown > 0).sum() > (lab > 0).sum(), fn.__name__           # it really grows the objects
            assert (grown[lab > 0] == lab[lab > 0]).all(), fn.__name__
            assert grown.max() == lab.max()
        assert (masks.filter_size(lab, 10, 100000) == lab).all()
        assert masks.filter_size(lab, 5000, 100000).max() == 0                # every object (900 px) is too small
        lab2 = masks.expand_labels_labelmap(lab, 2)
        for merit in ("simple", "pop"):
            merged, name = masks.merge_masks([lab, lab2], merit=merit, nsize=40)
            assert (merged > 0).sum() >= (lab > 0).sum() and len(np.unique(merged)) > 1, (merit, name)
    elif what == "cell_table":
        from opal_studio.core import cell_table
        ds = make_dataset()
        lab = mask(ds).labels()
        lut = np.arange(lab.max() + 1, dtype=np.float32)
        pos = (np.arange(lab.max() + 1) % 2 + 1).astype(np.uint8)
        df, meta = cell_table.build_cell_dataframe(lab, 0.5, markers=[("M0", lut, pos)], thresholds={"M0": 3.0})
        assert len(df) == lab.max(), len(df)
        assert (df["area_px"] == 900).all() and np.allclose(df["x_um"], df["x_px"] * 0.5)
        assert np.allclose(df["M0_mean"], df["cell_id"])
        adata = cell_table.build_cells_anndata(df, meta, region_name="labels_cells")
        assert adata.n_obs == len(df) and adata.n_vars == 1 and adata.obsm["spatial"].shape == (len(df), 2)
    elif what == "preprocess":
        from opal_studio.core import preprocess
        data = np.random.default_rng(1).random((64, 64)).astype(np.float32) * 100
        data[10, 10] = 10000.0                                       # a hot pixel
        eq = dict(p_low=1, p_high=99, apply_clahe=True, clahe_kernel=16, clahe_clip=0.01)
        res = {}
        for ft, params in (("median", dict(filter_value=3)), ("opening", dict(filter_value=3)),
                           ("clahe", eq), ("subtract background", dict(sigma=1, radius=10)),
                           ("remove hotpixels", dict(threshold=10, npass=1, filter_size=3)),
                           ("intensity rescale", dict(p1=2, p2=98))):
            x, _ = preprocess.apply_filter(data, ft, params)
            assert x.shape == data.shape and np.isfinite(x).all() and (x != data).any(), ft
            res[ft] = x
        assert res["median"][10, 10] < 1000 and res["remove hotpixels"][10, 10] < 1000      # the hot pixel is gone
        assert (res["opening"] <= data + 1e-4).all()                                       # opening never adds
        assert res["intensity rescale"].min() < res["intensity rescale"].max()
        m, _ = preprocess.merge(data, data[::-1])
        assert np.allclose(m, (data + data[::-1]) / 2)
    elif what == "brightfield_needs_its_package":
        # multiplex2brightfield is imported inside the function: it is the one preprocess step that needs it.
        from opal_studio.core import preprocess
        try:
            preprocess.brightfield(["a"], [np.zeros((4, 4), np.float32)])
        except ImportError as e:
            assert "blocked by test_core_light_imports" in str(e), str(e)
        else:
            raise AssertionError("brightfield ran without multiplex2brightfield")
    elif what == "segment_free_paths":
        # The cluster path's pure parts and the segmentation catalogue need no segmentation library.
        from opal_studio.core import cluster, models, segment  # noqa: F401
        assert models.catalog("stardist")
    else:
        raise AssertionError("unknown scenario " + scenario)


try:
    run()
    out["ok"] = True
except BaseException as e:
    out["ok"] = False
    out["error"] = "".join(traceback.format_exception_only(type(e), e)).strip()
    out["trace"] = traceback.format_exc()[-1800:]
out["attempts"] = sorted(set(blocker.attempts))
out["library_probes"] = sorted(set(blocker.library))
out["already_imported"] = already
out["outside"] = outside()
print("RESULT:" + json.dumps(out))
'''


def _have(name):
    return importlib.util.find_spec(name) is not None


def probe(scenario, blocked, extra_ours=()):
    """Run one scenario in a fresh interpreter; returns the probe's result dict."""
    proc = subprocess.run([sys.executable, "-I", "-c", PROBE, str(REPO), scenario, ",".join(blocked), *extra_ours],
                          capture_output=True, text=True, timeout=600)
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT:")]
    if not lines:
        raise AssertionError("the probe did not finish (exit %s)\n%s\n%s" % (proc.returncode, proc.stdout[-800:],
                                                                               proc.stderr[-1500:]))
    return json.loads(lines[-1][len("RESULT:"):])


def core_modules():
    return sorted("core." + p.stem for p in CORE_DIR.glob("*.py") if not p.name.startswith("_"))


class CoreLightImports(unittest.TestCase):
    probes = {}             # scenario -> blocked packages that a library tried (and survived without)
    needs = {}              # module -> what importing it needs from outside (printed at the end)
    skipped_modules = {}    # module -> packages not installed, so it was not checked

    @classmethod
    def tearDownClass(cls):
        if cls.needs:
            width = max(len(m) for m in cls.needs)
            lines = ["", "What importing each module needs from outside (third-party packages):"]
            lines += ["  %-*s  %s" % (width, m, ", ".join(sorted(n)) or "-") for m, n in sorted(cls.needs.items())]
            lines += ["", "Blocked packages that a library probed for (and did without): %s" % (
                "; ".join("%s: %s" % kv for kv in sorted(cls.probes.items())) or "none")]
            if cls.skipped_modules:
                lines += ["", "Modules not checked (package not installed): %s" % "; ".join(
                    "%s needs %s" % (m, ", ".join(sorted(a))) for m, a in sorted(cls.skipped_modules.items()))]
            print("\n".join(lines), file=sys.stderr)

    def check(self, scenario, blocked, skip_if_missing=()):
        for name in skip_if_missing:
            if not _have(name):
                self.skipTest("%s is not installed" % name)
        r = probe(scenario, blocked)
        self.assertEqual(r["already_imported"], [], "a blocked package was loaded before the test could block it")
        self.assertTrue(r["ok"], "%s failed with %s blocked:\n%s" % (scenario, ", ".join(blocked), r.get("trace", r.get("error"))))
        # A blocked import that the code caught still counts: the path must not need it.
        self.assertEqual(r["attempts"], [], "%s: Opal's code tried to import blocked packages (even if it swallowed the error)" % scenario)
        if r["library_probes"]:
            self.probes[scenario] = r["library_probes"]
        return r

    def test_the_blocker_works(self):
        # The probe's first act is to try each blocked package; a probe that cannot block fails there.
        r = self.check("run:segment_free_paths", LIGHT_BLOCKED)
        self.assertNotIn("PySide6", r["outside"])

    def test_every_module_imports_without_the_heavy_stacks(self):
        mods = core_modules() + TOP_LEVEL_HELPERS
        missing = [m for m in mods if m not in EXPECTED]
        self.assertEqual(missing, [], "add these modules to EXPECTED")
        for mod in mods:
            with self.subTest(module=mod):
                absent = [n for n in EXPECTED[mod] if n not in ("llvmlite", "yaml") and not _have(n)]    # optional extras of numba
                if absent:                      # not installed here: skip this module, not the whole test
                    self.skipped_modules[mod] = absent
                    continue
                r = self.check("import:" + mod, LIGHT_BLOCKED)
                needs = set(r["outside"])
                self.needs[mod] = needs
                extra = (needs & WATCHED) - EXPECTED[mod]
                self.assertEqual(extra, set(), "%s imports more than expected: %s" % (mod, ", ".join(sorted(extra))))

    def test_a_swallowed_importlib_import_of_a_blocked_package_is_reported(self):
        # Self-test of the gate: Opal's code that does `try: importlib.import_module("tensorflow") except
        # ImportError: pass` must be caught, as must a plain swallowed import statement.
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            Path(d, "planted.py").write_text(
                "import importlib\n"
                "def f():\n"
                "    try:\n        importlib.import_module('tensorflow')\n    except ImportError:\n        pass\n"
                "    try:\n        import torch\n    except ImportError:\n        pass\n"
                "    try:\n        import torchvision\n    except ImportError:\n        pass\n")
            r = probe("plant:" + d, LIGHT_BLOCKED, extra_ours=[d])
        self.assertTrue(r["ok"], r.get("trace"))
        self.assertEqual(r["attempts"], ["tensorflow", "torch", "torchvision"])

    def test_expected_covers_every_core_module(self):
        self.assertEqual(sorted(m for m in EXPECTED if m.startswith("core.")), core_modules())

    def test_render_without_overlays_needs_only_numpy_and_pillow(self):
        r = self.check("run:render_composite", BARE_BLOCKED)
        self.assertEqual(sorted(set(r["outside"]) - {"numpy", "PIL"}), [])
        self.assertIn("PIL", r["outside"])

    def test_render_with_outlines(self):                       # numba, scipy, scikit-image allowed
        r = self.check("run:render_overlay_outline", LIGHT_BLOCKED, skip_if_missing=("numba", "scipy", "skimage"))
        self.needs["(render, outline overlay)"] = set(r["outside"])

    def test_render_with_fill(self):
        r = self.check("run:render_overlay_fill", LIGHT_BLOCKED, skip_if_missing=("scipy", "skimage"))
        self.needs["(render, fill overlay)"] = set(r["outside"])

    def test_threshold_positivity_and_gate(self):
        r = self.check("run:positivity_and_gate", LIGHT_BLOCKED, skip_if_missing=("scipy", "skimage"))
        self.needs["(threshold positivity, gate)"] = set(r["outside"])

    def test_masks(self):
        r = self.check("run:masks", LIGHT_BLOCKED, skip_if_missing=("scipy", "skimage"))
        self.needs["(masks: expand, filter, merge)"] = set(r["outside"])

    def test_cell_table(self):
        r = self.check("run:cell_table", LIGHT_BLOCKED, skip_if_missing=("pandas", "anndata", "skimage"))
        self.needs["(cell table, anndata)"] = set(r["outside"])

    def test_preprocess(self):
        r = self.check("run:preprocess", LIGHT_BLOCKED, skip_if_missing=("scipy", "skimage"))
        self.needs["(preprocess, without brightfield)"] = set(r["outside"])

    def test_brightfield_is_the_one_preprocess_step_that_needs_its_package(self):
        # Importing core.preprocess is light (tested above); calling brightfield asks for the package.
        r = probe("run:brightfield_needs_its_package", LIGHT_BLOCKED)
        self.assertTrue(r["ok"], r.get("trace"))
        self.assertEqual(r["attempts"], ["multiplex2brightfield"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
