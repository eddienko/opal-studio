# A light `opal_studio.core` install: packaging proposal (stage 1)

**Status.** Written in stage 1 as a proposal; stage 2 implements option (a) in the same branch: `pyproject.toml` (light base and extras, version 0.2.0 as a proposal), `tools/check_wheel.py`, `tests/test_packaging.py`, `.github/workflows/release-wheel.yml` and the README's "Light install" section. The sections below describe what was measured and proposed in stage 1; the text that says "nothing in `pyproject.toml` has changed" no longer applies. `requirements.txt` is unchanged. The choice of the version number, extras names and publishing route belongs to the owner.

## Why
A workflow (a hash-locked, binary-wheel-only environment, Python 3.12, numpy 2, zarr 3 from a current `spatialdata`) cannot install `opal-studio` 0.1.10: `requires-python` is `>=3.9,<3.11`, and it pins PySide6, TensorFlow 2.8, torch 2.1.2 and exact versions of numpy 1.26.4, zarr 2.18.2, numcodecs 0.12.1, anndata 0.10.9 and Pillow 11.3.0. The audit shows the code itself is already light: no import had to move.

## How it was measured
Target as `dwf lock` does: Linux x86_64, Python 3.12. The command (`packaging-locks/compile.sh`):

```
uv pip compile <in...> --python-version 3.12 --python-platform x86_64-manylinux_2_39 --generate-hashes --only-binary :all: --no-header --no-annotate --quiet --default-index https://pypi.org/simple -o <out>
```

Sizes: `uv pip install --python-version 3.12 --python-platform x86_64-manylinux_2_39 --only-binary :all: --no-deps --target DIR -r <list>` then `du -sk DIR` (uncompiled, no `.pyc`). Resolved on 2026-12-17 against PyPI. All tests and timings ran on macOS arm64; nothing ran on Linux.

### The tiers (unpinned, today's versions; lists in `packaging-locks/`)

| Tier | Adds | Needed for | Packages | Installed (Linux) |
|---|---|---|---|---|
| T0 | numpy 2.5.5, pillow 13.0.0 | `render_image` without overlays on an in-memory `ArraySource` | 2 | 75,972 KiB |
| T1 | tifffile 2026.12.12, imagecodecs 2026.11.11, numcodecs 0.17.1, typing-extensions 4.16.0 | the same from a file or SpatialData store (`core.source.open_path`) | 6 | 168,656 KiB |
| T1a | scipy 1.18.1, scikit-image 0.26.0, numba 0.68.1 (+ llvmlite, networkx, imageio, lazy-loader, packaging) | overlays, positivity, masks, preprocess, gating | 14 | 518,964 KiB |
| T1b | pandas 3.1.2, anndata 0.13.5 (+ zarr 3.4.2, h5py, pydantic, ...) | cell table | 35 | 602,560 KiB |
| T1c | opencv-python-headless 5.1.0.95 | polygon areas (`cell_area`) | 36 | 781,460 KiB |
| T2 | zarr, geopandas, shapely, pyarrow, scikit-learn | project import and export, clustering | 47 | 1,144,624 KiB |
| T2 + spatialdata 0.9, dask, zarr>=3 | | what a workflow environment adds | 111 | 1,262,292 KiB |

T0 = `numpy==2.5.5`, `pillow==13.0.0`. T1 = `imagecodecs==2026.11.11 numcodecs==0.17.1 numpy==2.5.5 pillow==13.0.0 tifffile==2026.12.12 typing-extensions==4.16.0`. T1a = `imagecodecs==2026.11.11 imageio==2.38.2 lazy-loader==0.6 llvmlite==0.50.0 networkx==3.7 numba==0.68.1 numcodecs==0.17.1 numpy==2.5.5 packaging==26.4 pillow==13.0.0 scikit-image==0.26.0 scipy==1.18.1 tifffile==2026.12.12 typing-extensions==4.16.0`. None of these sets contains PySide6, TensorFlow or torch (and the 3.12 sets of option (a) below were grepped for them: 0 matches). Adding spatialdata and zarr 3 to a tier gives 106 packages for T0, 107 for T1, 108 for T1c and 111 for T2.

### The current pins cannot be in the base
With Opal's pins as requirements (numpy==1.26.4, pillow==11.3.0, tifffile==2024.8.30, imagecodecs==2024.12.30, numcodecs==0.12.1 and so on) the tiers resolve on 3.12 alone (2, 5, 22 and 35 packages for the pinned equivalents of T0, T1, T1a+pandas/anndata/opencv, and T2). **With `spatialdata>=0.9,<0.10` and `zarr>=3,<4` every one fails**: spatialdata>=0.9 needs numpy>=2, zarr 3 needs numcodecs>=0.14, and Opal pins numpy 1.26.4, numcodecs 0.12.1 and zarr 2.18.2. The light base therefore has to carry lower bounds, not pins.

`pip install opal-studio` itself does not resolve with `--only-binary :all:` on 3.12 (tensorflow 2.8.0 has wheels for cp37 to cp310 only) nor on 3.10 (deepcell has no wheel). That is a property of binary-only resolution; GUI users do not install that way.

## NumPy 2, Pillow 13, Python 3.12: does the code work there?
Same branch code, two environments, a fixed synthetic 4-channel image, 35 output arrays compared (decoded pixels, not PNG bytes):

| | numpy | Pillow | scipy | scikit-image | numba | pandas | Python |
|---|---|---|---|---|---|---|---|
| Opal's pins | 1.26.4 | 11.3.0 | 1.13.1 | 0.24.0 | 0.60.0 | 2.3.3 | 3.10.22 |
| light stack | 2.5.5 | 13.0.0 | 1.18.1 | 0.26.0 | 0.68.1 | 3.1.2 | 3.12.15 |

Result: **identical, bit for bit** (composite, panels, outline and fill overlays, thresholds, positivity tables, gated masks, expand, filter, merges, cell-table columns, every preprocess filter). The single break was `np.NaN` in `uber.py` (fixed here). A zarr v3 SpatialData store written by spatialdata 0.9 and an OME-TIFF both opened and rendered in a 6-package environment (T1: no zarr, no scipy, no spatialdata).

The new test (`tests/test_core_light_imports.py`) passes in Python 3.9 and 3.10 with Opal's pins, in 3.12 with the light stack, and in 3.12 with only numpy and Pillow installed (the numpy-and-Pillow tier). It also passes against the unzipped wheels of the candidates (a) and (b), installed in clean 3.12 environments.

## The options

### (a) Extras on `opal-studio`, light base (candidate in `packaging-locks/option-a-candidate-pyproject-fragment.toml`)
- Base `dependencies`: `numpy>=1.26`, `pillow>=10.1`, `tifffile>=2024.8.30`, `imagecodecs>=2024.12.30`, `numcodecs>=0.12.1` (resolves to T1: 6 packages, 168,656 KiB; no GUI stack).
- Extras: `analysis` (scipy, scikit-image, numba, opencv), `table` (pandas, anndata), `project` (zarr, geopandas, shapely, pyarrow), `gui`, `tensorflow` (each pin with `; python_version < '3.11'`), `torch`, `cluster`, `mcp`, `all`. `requires-python` widened to `>=3.9`. The bucket split of the pins into `gui`, `torch` and `cluster` is illustrative: it was not checked import by import.
- The exact current pins of the base libraries are repeated in `gui` and `all` (see below).
- Measured on 3.12, Linux: base 6 packages; base + analysis + table + project 42 packages, 1,104,784 KiB; base + analysis + spatialdata 108 packages, 1,225,016 KiB (numpy 2.5.5, Pillow 13.0.0, zarr 3.4.2, numcodecs 0.17.1, anndata 0.13.5). The `[tensorflow]` extra on 3.12 resolves to 6 packages (the markers work).
- **GUI users.** The README installs from source with `pip install -r requirements.txt` then `pip install --no-deps -e .`; that is unaffected. Only someone running `pip install opal-studio` from PyPI would get the light base and would need `opal-studio[all]`.
- **Drift if the pins are not repeated.** Compiling `[gui,cluster,analysis,table,project]` for Python 3.10 (binary-only, 88 packages) moves 12 pinned libraries away from today's tested pins: tifffile 2024.8.30 to 2025.5.10, imagecodecs 2024.12.30 to 2025.3.30, scikit-image 0.24.0 to 0.25.2, scipy 1.13.1 to 1.15.3, numba 0.60.0 to 0.68.1, anndata 0.10.9 to 0.11.4, pillow 11.3.0 to 12.3.0, zarr 2.18.2 to 2.18.3, numcodecs 0.12.1 to 0.13.1, geopandas 1.0.1 to 1.1.4, shapely 2.0.7 to 2.1.2, pyarrow 21.0.0 to 25.0.1. With the exact pins repeated in the `gui` extra the drift is empty (`packaging-locks/option-a-gui-cluster-analysis-py310-with-pins-repeated.txt`).
- NOT RUN: the `torch` and `tensorflow` extras on 3.10, and the full `all` set. `omnipose`, `deepcell` and others are source-only, so resolving them means building code downloaded from PyPI.
- The candidate dropped the `python_version >= '3.10'` marker of the existing `mcp` extra; stage 2 must keep it.
- Maintenance: pins live in the extras; one distribution, one namespace. Release: version bump and build. The package has no compiled files, so the wheel is pure Python (`py3-none-any`, as built here). The owner's direction is to publish that wheel as a GitHub release asset and have DarkRoom pin it by URL and SHA-256 through a planned `dwf` extension, with PyPI (`twine upload` by whoever owns the PyPI project, not recorded in the repository) as the fallback. The option (a) wheel suits either route; the publishing route is decided on the DarkRoom side. The upstream repository is TristanWhitmarsh/opal-studio and DarkRoom has no push access, so changes go through a fork and a pull request.

### (b) A second distribution `opal-studio-core` built from the same repository
- A staged copy (`opal_studio/__init__.py`, `core/`, and the 13 top-level helpers `core` imports) builds a 130 KB wheel with the same five base dependencies and an `analysis` extra. `opal-studio-core[analysis]` installs and passes the test in a clean 3.12 environment.
- **All 29 `.py` files in it also exist in the full `opal-studio` wheel.** With both installed, pip does not warn; uninstalling `opal-studio-core` then deletes the shared files and `import opal_studio.core.render` fails (`No module named 'opal_studio.core'`). setuptools cannot select individual modules of one package, so the build needs a staging step, or the shared modules move to a package of their own (a code change).
- Two distributions to release and keep in step.

### (c) Others
- **(c1) markers only.** Keep today's pins, add `; python_version < '3.11'` to each, and add the five base ranges unconditionally. On 3.12 it resolves to the same 6 packages as T1 (verified: the compile output is identical to T1's). On 3.10 the list equals today's plus ranges that today's pins satisfy (not compiled: sdists). Needs no extras and no README change, but what `pip install opal-studio` installs would depend silently on the interpreter: a 3.12 user gets no GUI and no error.
- Copying Opal's code is ruled out by the owner. A git dependency and `--no-deps` installs cannot be locked by `dwf` today; a URL plus SHA-256 pin of a pure-Python wheel is the planned `dwf` extension noted under (a).

## Risks found that do not depend on the option
- **numba cache.** `contours.py` uses `@njit(cache=True)`. With a read-only install and no writable cache location (read-only or absent home, no `NUMBA_CACHE_DIR`), importing it raises `RuntimeError: cannot cache function '_trace_labels': no locator available`. With a writable home numba uses a user-wide cache; with `NUMBA_CACHE_DIR` set it works (tested). Cold first call about 1.4 s, warm 0.09 s (macOS). Only outline overlays import `contours`. Open question for the workflow side: do Jobs have a writable cache directory?
- **Which tier a workflow needs.** A workflow that builds its own `ArraySource` needs T0. One that uses `open_path` needs T1. Overlays need T1a, a cell table T1b.
- `image_loader.open_image` silently skips tifffile's zarr fast path under zarr 3 (`zarr.hierarchy` is a zarr 2 name): slower, not wrong.

## Known failures in Opal's existing tests (pre-existing, not caused by this branch)
Identical per-test outcomes on main and on the branch in both environments. The failures need PySide6 (Qt, a display), torch or stardist, which are not installed, except:
- `tests/test_mcp_reference.py::Reference::test_tool_reference_is_up_to_date`: "MCP_TOOLS.md is out of date" on main as well, with mcp 2.3.0. Not investigated (may depend on the mcp version).
- `tests/test_project_table.py::ProjectTable::test_table_reads_back` and `::test_table_without_markers`: fail only with numpy 2.5, zarr 3.4 and anndata 0.13 (`project_io._read_table`: "cannot create an OBJECT array from memory buffer", the table is logged as unreadable); they pass with Opal's pins. The cause is not isolated (zarr 3, anndata 0.13 or pandas 3). Outside the render path.
- Skipped in the numpy 2 environment: `test_spatialdata_zarr_v2` (needs zarr 2 to write V2 stores) and `test_count_cells_in_regions` (a Windows store path).

## Recommendation
Option (a): extras on `opal-studio`, with
- base = numpy, Pillow, tifffile, imagecodecs, numcodecs (plus typing-extensions, which numcodecs brings), as lower bounds;
- an `analysis` extra (scipy, scikit-image, numba, opencv-python-headless), and `table` and `project` extras for pandas/anndata and zarr/geopandas/shapely/pyarrow;
- the exact current pins repeated in the `gui` and `all` extras, so GUI installs from PyPI do not drift (the measured drift above);
- `requires-python >=3.9`, with `python_version < '3.11'` markers on the TensorFlow pins, and the `mcp` marker kept.

Why: one distribution and one namespace (no file overlap, no second release), the README and `requirements.txt` stay valid, and a workflow pins `opal-studio[analysis]==X` and gets 14 packages (T1a) before its own. (b) splits one package across two distributions that pip lets overwrite each other; (c1) is the cheapest but makes the install depend silently on the interpreter. Stage 2 would implement this in the same branch and test it with `uv pip compile --only-binary :all:` of the light install on Python 3.12, and `dwf lock` of the first consuming workflow.
