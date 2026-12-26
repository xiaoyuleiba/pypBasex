# Release notes

## 4.0.0 (2026-12-26)

### Breaking changes and migration from 3.0.0

* Removed `reconstruct`, `variance`, `uncertainty_block_size`, `output`, and
  `variance_cache_bytes` from `PBasex.transform()`, along with
  `PBasex.clear_variance_cache()`. Radial profiles and both central slices
  (`sliced`, `sliced_polar`) are now evaluated lazily and cached independently
  on first access.
* Call `u = result.compute_uncertainty(block_size=...)` to stream independent
  Poisson propagation into a separate `Uncertainty` report, and call
  `u.normalized_combination(weights)` on that report. `PBasexResult` no longer
  contains an `uncertainty` field; save new reports alongside their fits.
* Without Legendre order zero, accessing `intensity`, `beta_orders`, `beta`,
  or the corresponding uncertainty fields raises `ValueError` instead of
  returning `None`.
* `beta_orders` now includes fitted order zero. Its ratio is identically one
  (`beta[0] == 1`) with zero standard deviation and covariances (`beta_std[0]`
  and `beta_cov[0]`); update positional row indices accordingly.
* Removed `result.fitted_input` and `PBasex.project_cartesian()`. Replace
  `project_cartesian(result)` with `model.project(result)` (pass
  `use_fitting=True` for polar spline previews or linearly interpolated
  fractional Cartesian reflections), and replace `result.fitted_input` with
  `model.project(result, mode="polared")` for polar fits.
* Pass `uncertainty=u` to `tools.energy_spectrum()` and `tools.pecd.lpecd()`,
  or `uncertainty=(left_report, right_report)` to
  `tools.pecd.paired_process()`. Helpers return plain result types
  (`EnergySpectrum`, `LPECDResult`, `PECDResult`) without propagation and
  return `*WithStd` types (`EnergySpectrumWithStd`, `LPECDResultWithStd`,
  `PECDResultWithStd`, with `averaged_uncertainty` and `diff_uncertainty`)
  only when propagation is requested. Access uncertainty fields by name.

### Polar QR persistence and defaults

* `PBasexBasis.prepare()` now defaults to `compressed="auto"`. Accelerated
  polar grids with at least 16 angles and maximum order 4 or lower use
  angular QR automatically, including single-order bases; other configurations
  keep native rows. Code indexing `model.factors.u` by detector angle should
  request `compressed=False` on first preparation.
* Saving QR-compressed bases and models retains the compressed rows and
  orthonormal angular frame (basis schema 3, model schema 5). These QR
  artifacts cannot be loaded directly by `pypBasex` 2.0.1 or 3.0.0 (which
  raise `PBasexArtifactVersionError`); prepare with `compressed=False` when
  backward-compatible native artifacts (schemas 2 and 4) are required.

### Typing, documentation, and compatibility

* Added PEP 561 static typing support (`py.typed` marker and
  `Typing :: Typed` classifier) with tightened public type annotations checked
  by `ty` and `pyright`.
* Refreshed the trilingual user manual (`en`, `zh`, `ja`) and worked examples
  for the 4.0.0 API, removing internal build/migration clutter and adding
  step-by-step guidance for numerical examples and 2D visualizations.
* Existing 2.0.1 and 3.0.0 `float64` basis and model artifacts (native schemas
  2 and 4) load directly. Loading legacy 2.0.1 or 3.0.0 `PBasexResult` pickles
  omits embedded uncertainty reports, prepends order zero to `beta_orders` and
  `beta`, and leaves unavailable slices (`sliced_polar` in 2.0.1 or
  `reconstruct=False` slices) as `None`; standalone legacy `Uncertainty`
  pickles pad order zero with zeros.

## 3.0.0 (2026-12-24)

### Breaking changes and migration from 2.0.1

* `transform(variance=...)` accepts only Python booleans. Omit the argument
  or replace `None` with `False`. Replace `"poisson"` with `True` for independent
  nonnegative counts. Explicit variance maps are no longer accepted.
* For a signed image fit with `variance=False`, use `g = result.adjoint(w)`
  and `np.sum(g**2 * pixel_variance)` for the variance of a weighted harmonic
  sum under independent noise. See the [uncertainty chapter](docs/manual/en/uncertainty.rst).

### Analysis and reconstruction

* `tools.energy_spectrum()` converts radius to kinetic energy. Optional area
  and minmax normalization rescale SDs with fixed offsets and divisors.
  Fluctuations of the estimated normalization parameters are excluded.
* `tools.pecd.lpecd()` combines fitted odd orders, including gaps.
  `tools.pecd.paired_process()` normalizes independent exposures, propagates
  fluctuations of both totals and keeps cross-order covariance. Use the same
  live model and cutoff. The optional `calc_order` selects the LPECD terms.
* Results expose read-only `original`, `sampled_input` and `sliced_polar`.
  New fields are keyword-only. The positional `uncertainty` slot is unchanged.
* `project_cartesian()` supports polar spline previews with `use_fitting=True`
  and interpolates fractional Cartesian mirror columns. Use `project()` for
  direct integration at fractional reflections.

### Performance and result lifetime

* Request angular QR with `prepare(compressed=True)`. Angularly varying
  weights use native rows. `output="spectra"` defers fitted images and
  requested slices. The first fit may take longer while building the stencil.
* Set `variance_cache_bytes` on each fit to reuse a packed covariance kernel.
  Insufficient budgets stream. `clear_variance_cache()` retains the stencil.
  Each result keeps an original float64 copy costing 8 bytes per detector pixel.
  See [timings and memory measurements](docs/research/3.0-performance.md).
* Keep the model alive for pairing and adjoints without uncertainty.
  A pending fitted image retains the model. Pickle, deep copy and dataclass
  export evaluate deferred images. Pickle omits the model and its cache.
  Stored uncertainty includes the operator for subsequent adjoint queries.

### Compatibility and numerical checks

* Reuse 2.0.1 float64 basis and model artifacts directly. Saving QR data
  expands it to native rows readable in 2.0.1. Reloading uses native rows.
* Regression checks cover both artifact directions, the original paper's
  equations, signed background subtraction and paired Poisson simulations.

## 2.0.1 (2026-12-23)

### Bug fixes

* Fixed `PBasex.save()` and `PBasexBasis.save()` failing on Windows with
  `TypeError: LoadLibrary() argument 1 must be str, not None` by loading POSIX
  `libc` via `ctypes.CDLL(None)` only on `darwin` and `linux` rather than before
  platform dispatch in `_rename_noreplace`.
* Fixed artifact relative-path validation on Windows so rooted POSIX paths
  (starting with `/`) and drive-qualified paths are consistently rejected as
  non-relative paths.
* Closed temporary memory-mapped arrays explicitly in `finally` during parallel
  basis CSR assembly so temporary directories are cleanly removed on Windows if
  conversion fails.

## 2.0.0 (2026-12-22)

### Breaking changes

* Computation and persisted basis/model artifacts now require `float64`.
  Passing `dtype=numpy.float32` raises `TypeError`, and loading existing
  `float32` basis or model artifacts raises `PBasexArtifactFormatError`.
  Regenerate existing `float32` artifacts with `dtype=numpy.float64`.
  Input images passed to `PBasex.transform` may still use other real numeric
  dtypes and are converted to `float64`.
* Minimum runtime dependency floor for SciPy is raised to `scipy>=1.13`
  alongside `numpy>=2.0` and `joblib>=1.4`.

### New features

* `PBasex.transform` can propagate independent pixel variances through a fixed
  inversion without altering nominal harmonics. Use `variance="poisson"` for
  independent event counts or supply an explicit per-pixel variance array.
  `PBasexResult.uncertainty` exposes `harmonics_std`, `harmonics_cov`,
  `intensity_std`, `beta_std`, `beta_cov`, `beta_valid`, `beta_snr`,
  `adjoint()`, `linear_variance()`, `linear_covariance()`, and
  `normalized_combination()` (also available on `PBasexResult`).
* Ratio uncertainties are evaluated at finite, nonzero denominators; `beta_snr`
  reports the order-zero signal-to-noise ratio by radius for caller-selected
  thresholds.
* `uncertainty_block_size` accepts positive Python and NumPy integers.
  Invalid types raise `TypeError` and nonpositive integers raise `ValueError`.
* `PBasexBasis.save`/`load` and `PBasex.save`/`load` type annotations accept
  `str | os.PathLike[str]` (including `pathlib.Path`).

### Performance & numerical optimizations

* `PBasexBasis.prepare(acceleration=True)` (default) enables shared shifted
  radial moments, blocked matrix products, and direct CSR assembly for
  multiple polar orders in 0 through 4 with at least 16 angles. Single-order
  parallel jobs use adaptive blocks under the same conditions. Set
  `acceleration=False` on a new basis to use the standard per-order path.
  Floating-point rounding may differ at machine precision.
* `PBasex.project` reuses shifted radial moments at identical detector radii
  for direct projections with at least 64 in-disk pixels and orders in 0
  through 4. Summing over radial centers before angular evaluation can change
  floating-point rounding. Integer reflection and higher-order projections
  retain their previous paths.
* Pointwise uncertainty propagation shares detector sensitivities between
  mirrored columns on odd-width detectors centered in the column direction.
  Independent variances may differ between sides. Full-image adjoints and
  cross-radius linear statistics retain their full-detector implementation.
