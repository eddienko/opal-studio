# What `opal_studio.core` needs from outside

Audit of the third-party packages that `opal_studio/core/` and the top-level modules it imports pull in, made at `626799a` (version 0.1.10) and checked by `tests/test_core_light_imports.py`. "Module level" means imported when the module is imported; "in function" means imported when that function runs.

The point of the audit: the analysis in `core/` runs with no PySide6, TensorFlow, torch, cellpose, stardist, deepcell, instanseg, scanpy, phenograph or multiplex2brightfield. The test proves it in a fresh interpreter in which those packages cannot be imported (a `sys.meta_path` finder raises `ImportError` and records every attempt, including ones the code swallows).

## Result

- No `core/` module, and none of the top-level modules it imports, imports a GUI, TensorFlow, torch or segmentation library at module level, or on the paths the test runs. **No import had to be moved.**
- The test passes on main with Opal's pins (Python 3.9 and 3.10, numpy 1.26). The test runs, with those ten packages (and torchvision, keras, csbdeep, cellpose_omni, tensorflow_addons) blocked: every `core/` module and top-level helper imported; `render_image` (composite and panels, outline overlay, fill overlay); `positivity.threshold_positivity` (all five threshold methods); `phenotype.gate`; `masks` (expand, filter, merge, including the CellSampler merges "pop"); `cell_table` (DataFrame and AnnData); `preprocess.apply_filter` (every filter but `brightfield`) and `merge`.
- A second tier blocks everything but numpy and Pillow (also numba, scipy, scikit-image, scikit-learn, pandas, anndata, tifffile, zarr, numcodecs, h5py, geopandas, shapely, pyarrow, cv2, matplotlib, imagecodecs, dask, xarray, spatialdata, jax, umap, yaml, tqdm, seaborn, psutil, natsort, mahotas, igraph, leidenalg, louvain, flowsom) and runs `render_image` without overlays on an in-memory `ArraySource`: it passes. **The no-overlay render path needs numpy and Pillow only.**
- One change was needed, for NumPy 2 and not for imports: `uber.py` used `np.NaN` (removed in NumPy 2.0) in three places; `np.nan` is the same value on every NumPy version. Without it `masks.merge_masks` with the "pop", "j1" and "cstd" merits raises `AttributeError` under NumPy 2.

## Per module

Third-party packages only; the standard library is left out. "Phase" is what needs the module in a DarkRoom workflow (R render, P positivity, G phenotype gating, C clustering, X preprocess, T cell table, S segmentation).

### `opal_studio/core/`

| Module | Module level | In function | Needed by |
|---|---|---|---|
| `channels` | none | none | R, G, C (colours, default active channels) |
| `display` | numpy | none | R |
| `source` | numpy | `image_loader` (see below) in `ImageDataSource`, `open_path`; `project_io` in `reference`. `ArraySource` needs only numpy. | R (reading a file or store) |
| `dataset` | numpy | `masks` (`Layer.labels`, `expand`); `deconvolution` (`read_channel` of a brightfield stain); `models`, `segment`, `cell_area`, `model_store` (`run_segmentation` and `model_entry`, segmentation only) | R, P, G |
| `render` | numpy | Pillow (`_font`, `draw_panel`, `tile`); `deconvolution` (brightfield stains: scikit-image); `io_formats.label_contours` (outline overlays: numba through `contours`). It does not import `masks` itself: mask overlays reach it through `Layer.labels()` in `dataset.py` (scipy, scikit-image) | R |
| `masks` | numpy, scipy.ndimage, scikit-image (`segmentation.find_boundaries`) | scikit-image `segmentation` (`watershed`, `expand_labels`); `uber` (scikit-image) for the CellSampler merges | R overlays, S |
| `io_formats` | numpy | tifffile (label stacks, brightfield export); `contours` (numba); scikit-image `draw` (`contours_from_features`); `region_io` | R (outlines), export |
| `positivity` | numpy | scikit-image `filters` (threshold methods); `cell_area`; `ThreadPoolExecutor`. The AI path (`run_ai_positivity`): `multiprocessing`, `segmentation_engine.run_positivity_task` (TensorFlow, in a spawned process) | P (threshold only) |
| `phenotype` | numpy | `channels` | G |
| `preprocess` | numpy | scipy.ndimage, scikit-image (`morphology`, `restoration`, `exposure`); `remove_hotpixels` (scipy); **`multiplex2brightfield` (`brightfield` only)** | X |
| `cell_table` | numpy | pandas, scikit-image (`regionprops_table`), anndata | T |
| `cluster` | numpy | scipy.ndimage; scikit-learn (PCA, quality metrics); `clustering` (see below); `dimensionality_reduction` (scikit-learn, umap-learn) | C |
| `segment` | numpy | scipy; `watershed` (scikit-image); `cell_area`; scikit-image `segmentation`; `deconvolution` (`brightfield_inputs`, scikit-image); `models` (`CELLPOSE_DEFAULTS`, in `_cellpose_diameter`); `segmentation_engine` in `run_worker` (spawned process: stardist, cellpose, torch, instanseg, deepcell, tensorflow, maskrcnn, hoverfast) | S |
| `models` | none | `model_store` | S |
| `project` | numpy | `project_io`, `cell_table`, `source` | export, import of an Opal project |

`core/` has no `__init__.py` (it is an implicit namespace package inside `opal_studio`). It is included in the wheel (setuptools' `find` is namespace-aware in `pyproject.toml`), checked by building the 0.1.10 wheel.

### Top-level modules that `core/` imports

| Module | Module level | In function | Notes |
|---|---|---|---|
| `contours` | numpy, **numba** | PySide6 in `_to_qpolygons` only | `core` calls `label_rings`, which is Qt-free; the Qt function belongs to the GUI's `label_contours`. numba's `@njit(cache=True)`: see risks. |
| `deconvolution` | numpy | scikit-image `color` | |
| `image_loader` | numpy, tifffile; numcodecs in a guarded `try/except ImportError` (optional: reading compressed Zarr chunks then raises `RuntimeError`) | zarr (`open_image`), Pillow (`_open_plain_image`) | `open_image` imports zarr inside `try/except Exception` for tifffile's chunked reader and goes on without it; `zarr.hierarchy` is a zarr 2 name, so with zarr 3 that fast path is silently skipped (pages are read instead). Zarr v3 SpatialData stores are read by the module's own reader (`numcodecs`), not through `zarr`. tifffile imports imagecodecs when present. |
| `project_io` | numpy; numcodecs in a guarded `try/except ImportError` (optional, as in `image_loader`) | geopandas, shapely, pandas, anndata, scipy.sparse | `core.project` only |
| `cell_area` | numpy | cv2 in `_build_mask` (polygon areas only) | |
| `uber` | numpy, scikit-image `measure` | none | scipy comes with scikit-image |
| `remove_hotpixels` | numpy, scipy | none | Optional compiled `nice_filters*` library next to the module; pure NumPy fallback otherwise |
| `watershed` | numpy, scipy, scikit-image | none | |
| `clustering` | numpy | scipy.stats, scikit-learn, scanpy (leiden, louvain), phenograph | The cluster workflow's real dependencies; each is imported only by its method |
| `dimensionality_reduction` | numpy | scikit-learn, umap-learn | |
| `region_io` | none | none | |
| `model_store` | none (urllib) | stardist, cellpose, instanseg in the prefetch worker | Downloads into the install directory; not for a workflow |
| `segmentation_engine` | numpy; `from opal_studio import preload_conda_cuda11, preload_torch_cudnn` (standard library only) | scipy.ndimage (`_postprocess_labels`, `run_positivity_task`), stardist, cellpose, cellpose_omni, torch, instanseg, tensorflow, deepcell, maskrcnn, hoverfast, in the task functions | Importing it is light; running a task is not |

`opal_studio/__init__.py` runs `_add_conda_library_path()` on import: a no-op except on Windows inside a conda environment. It imports only the standard library.

## Heavy packages by path

| Path | Needs beyond numpy |
|---|---|
| `render_image`, composite or panels, `ArraySource` | Pillow |
| the same, a file or SpatialData store as the source (`open_path`) | tifffile, numcodecs (imagecodecs for compressed TIFFs). Opened in an environment with no zarr and no spatialdata: one zarr v3 store and one zlib OME-TIFF. zarr is optional for TIFFs (see `image_loader`) |
| overlays: fill | scipy, scikit-image |
| overlays: outline | scipy, scikit-image, numba (+ llvmlite) |
| `threshold_positivity`, `masks`, `preprocess` (without brightfield) | scipy, scikit-image (opencv only for a polygon area) |
| `phenotype.gate` | none |
| `cell_table` | pandas, scikit-image, anndata |
| project import and export (`core.project`) | the above, plus zarr, geopandas, shapely, pyarrow |
| clustering | scikit-learn; per method scanpy, phenograph, umap-learn |
| segmentation, AI positivity, brightfield | the GUI's TensorFlow, torch and segmentation stacks (and multiplex2brightfield) |

## Risks found (not changed)

- **numba cache.** `contours.py` uses `@njit(cache=True)`. If the install directory is read-only and no cache directory is writable (no writable home), importing `contours` raises `RuntimeError: cannot cache function '_trace_labels': no locator available`. Setting `NUMBA_CACHE_DIR` to a writable directory fixes it; with a writable home numba falls back to a user-wide cache. A cold first call compiles for about 1.5 s. Only outline overlays import `contours`.
- **Pinned versions.** `pyproject.toml` pins `numpy==1.26.4`, `numcodecs==0.12.1`, `zarr==2.18.2`, `anndata==0.10.9`, `pillow==11.3.0`. A current `spatialdata` (0.9) needs numpy 2 and zarr 3, so a light install cannot carry these pins; see [`CORE-PACKAGING-PROPOSAL.md`](CORE-PACKAGING-PROPOSAL.md).
- **NumPy 2 and the project table.** `tests/test_project_table.py::test_table_reads_back` and `::test_table_without_markers` fail with numpy 2.5, zarr 3.4 and anndata 0.13 (`project_io._read_table`: "cannot create an OBJECT array from memory buffer"; the table is logged as unreadable). They pass with Opal's pins. The cause is not isolated (zarr 3, anndata 0.13 or pandas 3). This is `project_io`, not the render path.
- **Pillow.** `ImageFont.FreeTypeFont` imports `packaging` inside `try/except ImportError`: optional. `render` output (pixels) was identical between Pillow 11.3.0 and 13.0.0 on the test image.
- **Libraries that probe for blocked packages.** anndata tries `import torch` and survives without it.

## Proposals (not done)

- Dependency declarations are the real obstacle, not imports: `pyproject.toml` pins one exact environment (numpy 1.26.4, zarr 2.18.2, ... and the GUI and TensorFlow stacks) for every user of the package. How to split it is a packaging decision, not made here; the measured proposal is in [`CORE-PACKAGING-PROPOSAL.md`](CORE-PACKAGING-PROPOSAL.md).
- `image_loader` imports tifffile at module level (numcodecs is guarded); `source` imports `image_loader` only inside functions, so an `ArraySource`-only user does not need them. No change needed.
- `contours.py`: wrapping the numba decorators so that a failed cache falls back to no caching would make a sealed environment work without `NUMBA_CACHE_DIR`. Behaviour change in a GUI-visible module; left to the maintainer.
