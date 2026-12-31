# Module Extension API v1

Surface Analyzer V5.0.6 supports optional application modules. Extensions are
separately installed executable Python packages and are not included in the
main application installer.

Install each extension at
`%LOCALAPPDATA%/SurfaceRxyZxyAnalyzer/module_extensions/<id>/`. The main app
does not remove this directory during upgrades. Only install extension packages
from sources you trust.

## Manifest and package loading

`extension.json` requires `id`, `name`, semantic `version`, `api_version` (1),
`minimum_app_version`, and `entrypoint` (`__init__.py`). An optional
`maximum_app_version` can cap compatibility. The directory name must equal the
manifest ID, and the entry point must remain inside that directory. A `disabled`
marker file disables the extension. An optional `required_capabilities`
array lists additive host capabilities. Registries that implement capabilities
reject unknown requirements during discovery. Extension factories must also
verify their required capabilities when running on an older API v1 host,
which may ignore that manifest field.

The main app imports the entry point as a package, so relative imports are
supported. Export `create_module(host)` returning an object with:

- `key`, `label`, `caption`, and `export_label`
- `icon(color) -> QIcon`
- `build_sidebar(parent) -> QWidget`
- `build_panel() -> QWidget`
- `export_actions() -> [(label, callback, ready)]`
- `status_text() -> str`
- `on_idle()`

Discovery, import, factory, and UI construction errors are isolated to that
extension and shown in **扩展管理…**. Other modules remain available.

## Stable `ModuleHost` facade

The extension may use only the host facade for application interaction; do not
access private main-window attributes. API v1 provides:

- `api_version`, `app_version`
- `capabilities` — optional immutable set of implemented capability IDs.
  Use `getattr(host, 'capabilities', ())` when checking older API v1 hosts.
- `current_xyz_selection_snapshot()` — requires `xyz_selection_v1`.
  Returns a detached `xyz` array in mm from the active mapped physical XYZ
  point table, with `frame_id` (one mapping session), source, applied column
  mapping and units, ROI, filter, deletion, and import metadata. It includes
  `point_indices` in the mapped point set and `reader_index_labels` from the
  reader table. These fields are independent of physical file line numbers.
  The snapshot supports untransformed, unsampled points selected by raw
  projection ROIs and manual deletions. A height-plane fit is optional.
  Unsupported processing, an in-flight task, or too few points raises
  `ValueError`. Check the capability even when `app_version` is V5.0.8.
- `current_height_matrix_selection_snapshot()` — optional capability
  `height_matrix_selection_v1`. Like the XYZ snapshot, also allows original
  height-matrix coordinates; sampled matrices require all rows/columns in scope
  and no ROI or point deletion. The snapshot alone is still not full resolution.
- `current_layer_snapshot()` — active single-layer X/Y/Z values in mm, source
  name/path, point count, import metadata, sample status, and metric quality.
  It raises `ValueError` when analysis is unavailable.
- `current_thickness_input_snapshots()` — optional capability
  `thickness_input_snapshots_v1`. Copies the three original membrane-thickness input records keyed
  by `stack`, `base1`, and `base2`, with XY offsets in mm relative to the fixed
  stack. Raises `ValueError` when an input is missing or the host is busy.
  The records contain unshifted coordinates and are independent of later
  edits in the thickness module.
- `confirm_estimated_metrics(action)` — apply the app's estimated-metric write
  confirmation before snapshotting.
- `run_task(name, fn, on_success, on_error=None, on_cancel=None)` — `fn` receives
  `(progress, cancel_event)` and runs on the app background worker.
- `register_task_controls(widgets)` — disable controls during background work.
  `on_idle()` is called when the task finishes.
- `settings_value(key, default)` and `set_setting(key, value)` — values are
  namespaced under `extensions/<id>/`.
- `make_canvas(figure)` — create a theme-aware `ThemedFigureCanvas`.
- `make_judgment_card(module_key, metric_labels, keys)`,
  `refresh_judgment(module_key, values)`, and
  `current_judgment(module_key, values)`.
- `judgment_lines(module_key, values)`, `judgment_summary(module_key, values)`,
  and `verdict_text` for consistent report judgment output.
- `export_origin_offset(x, y) -> (dx, dy, origin_line)`, which honors the
  single-layer active-points export-origin setting.
- `save_path(title, default_name, file_filter)`, `status(message)`, and
  `refresh_module_chrome()`.

`surface_analyzer.workers.TaskCancelled` is the stable cancellation exception.
Use `progress(percent, text)` and check cancellation cooperatively.

## Guaranteed modules

The frozen main app includes Python, NumPy, pandas, SciPy (including
`scipy.optimize.curve_fit` and `least_squares`, and `scipy.spatial.cKDTree`),
Matplotlib with QtAgg, PyQt6, and the public `surface_analyzer.workers` module.
Extensions must not assume Numba or any other optional package is installed.
Keep report figures white; screen figures should use the theme-aware canvas.

API v1 coordinates and analyzer snapshots use millimetres. Changes to the
existing contract require an API version increment. Additive optional host
interfaces use capability IDs and preserve existing calls and meanings.

Validate a package with
`python -m surface_analyzer --check-module-extension <extension-directory>`.
Build the VIG image extension installer with
`powershell -File scripts/build_module_extension.ps1`.

### Reuse thickness inputs in VIG

In the thickness page assign the three-layer total to the stack, the two-layer
total to base 1, and the top electrode thickness to base 2. Finish XY
registration if needed. In VIG select **复用膜厚三层输入与配准** and confirm
the three destination slots and the displayed offsets. A thickness subtraction
result is not required.

VIG keeps the original two-layer XY reference. It subtracts the thickness
offset of base 1 from each thickness offset before matching, including a fixed
stack offset of zero. Existing mid and low inputs and the VIG tolerance still
apply. Source and applied offsets are included in result provenance.
The linked in-memory snapshots are for interactive use until composite Recipe
can replay their alignment. Earlier hosts without the snapshot API continue
to support individually written slots.

## Plugin SDK draft 1 · AG review 8258490604

Implemented in source, Windows EXE validation pending. Gate calls on
`polynomial_fit_v1`. Use `host.TaskCancelled` for cooperative cancellation.
`host.fit_polynomial(x, y, z, order)` accepts equal-length finite 1-D arrays
in mm in one current frame. Use the same active points for orders 1–3.
Insufficient, rank-deficient or unstable input raises ValueError.
The returned dict includes powers (i,j) and coefficients for
u=(X-x_center)/x_scale and v=(Y-y_center)/y_scale in matching order.
physical_coefficients[(i,j)] multiplies X^i Y^j, centered_coefficients[(i,j)]
multiplies (X-x_center)^i (Y-y_center)^j. Both yield Z in mm. Multiply
quadratic terms by 1000 for µm/mm². Prefer host.evaluate_polynomial(model,x,y)
on paired vectors to avoid cancellation. Residual is observed minus predicted
Z, residual_rms_um and residual_pv_um are vertical, not plane-normal.
r_squared uses variation about the mean. Incremental quadratic explanation
uses 1-SSE2/SSE1 with identical points and is undefined near zero SSE1.

### Frozen requirements for subsequent slices (not implemented here)

* Standard plugins use relative imports and approved runtime packages only.
  AST checks for both extension types, --dev-plugin and JSON diagnostics
  in the windowed EXE are release gates. Test with no source or PYTHONPATH.
* Lazy modules declare lazy_load, name, category, keywords and a contained
  PNG/SVG icon. Discovery reads metadata only. Route all entry points via
  ensure_module_loaded(id). Legacy packages remain eager. Reserve single,
  gap, parallel, generic-plane-fit and aliases thickness and parallelism.
* New archives specify type module or format. Keep builtin, installer,
  manual and zip ownership separate. Hash inventories verify integrity only.
  Stage outside discovery on the same volume, journal, switch before loading
  at restart, retain backup until first successful activation, restore on
  failure. Require --safe-mode and crash marker recovery. No sandbox claims.

### Round 2 preview
The CLI checker now passes ModuleHost without a live window. Factories may
bind methods and call the numerical API but must defer UI and data access.
processed_layer_v1 adds processed_layer_snapshot() using the current layer's
active indices and analysis Z, returning read-only XYZ in mm. Compact native
matrices remain unsupported. Models include sse_mm2 and point_count and
read-only normalized coefficients. See sdk/API_REFERENCE.md and run
python sdk/build.py to assemble the offline tools including the static checker.
The check is a compatibility lint, never a security boundary.

### Round 3 preview
ModuleHost.data_revision is a session-local (data, analysis) tuple, also captured
by processed_layer_snapshot. Reject stale callbacks on the UI thread.
See sdk/QUICK_START.md for CLI modes. Modules with lazy_load=true require
category, keywords and a relative PNG/SVG icon. module_picker.py searches
metadata and pins IDs. ensure_module_loaded(key) resolves the live tab on
first activation. Legacy modules still load at startup. The static import
check is not a sandbox. Run tests/test_sdk_contract.py with extension tests.

### Round 4 preview
The GUI stages trusted single-root ZIP packages with checksums.json (SHA-256
of every other file keyed by package-relative name), explicit module or
format type, <=512 entries, <=32 MiB total expanded, <=200:1 per entry.
Dependencies are top-level import names. Close all instances before restart.
External installers and manual directories are not ZIP-managed.
plugin_install.py keeps the per-package transaction under the profile,
outside discovery. The GUI switches directories before building the main
window. A module commits after UI construction, a reader after import and
checking its read callable. A reader data error does not roll back code.
Lazy or disabled updates retain the backup until activated. Ordinary module
load failures restore the settings namespace and prior directory. Reopen
the application to refresh the registry. A GUI module crash marker offers
a safe startup on the next launch. Settings backup is in memory only and
cannot undo a process crash or arbitrary plugin file writes. Concurrent
process changes, power-loss recovery and Windows file locks need real-host
validation. Run tests/test_plugin_install.py plus SDK, theme and extension
tests. Shipped SDK icons use PNG to avoid depending on an SVG image plugin.

### Round 5 · pending activation
Disabled and unopened extensions may be removed before first activation.
A newer update can also be queued. At restart the queued payload is verified
before replacing the candidate. A failed new version restores the last
successfully activated version, if one exists. Archive extraction checks both
declared sizes and actual bytes in 64 KiB chunks. See tests/test_plugin_install.py.
