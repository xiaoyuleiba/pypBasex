# Release notes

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
