"""Detector-space sensitivities for the fixed weighted inversion."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from numbers import Integral, Real
from os import cpu_count
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import spline_filter1d
from scipy.sparse import csr_matrix

from pypbasex._result_state import readonly_state
from pypbasex.basis import gaussian_radial_basis
from pypbasex.geometry import PolarSamplingGrid
from pypbasex.sampling import CartesianSamplingGrid
from pypbasex.solver import SVDFactors, _inverse_singular_values

if TYPE_CHECKING:
    from pypbasex.result import PBasexResult

Array = NDArray[np.float64]
Grid = CartesianSamplingGrid | PolarSamplingGrid


def _freeze(a: Array) -> Array:
    a.setflags(write=False)
    return a


def _values(data: ArrayLike, shape: tuple[int, ...], name: str) -> Array:
    raw = np.asarray(data)
    if raw.dtype.kind not in "iuf" or raw.shape != shape:
        raise ValueError(f"{name} must be real with shape {shape}")
    a = np.asarray(raw, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def pixel_variance(image: np.ndarray, variance: ArrayLike | None) -> Array | None:
    """Validate independent pixel variances before fitting."""
    if variance is None:
        return None
    if np.iscomplexobj(image):
        raise ValueError("image must be real")
    v = _values(variance, image.shape, "variance")
    if (v < 0).any():
        raise ValueError("variance or Poisson counts must be nonnegative")
    return _freeze(v.copy())


def _stencil(x: Array, n: int) -> tuple[np.ndarray, Array]:
    """Four cubic B-spline terms with whole-sample mirror extension."""
    i = np.floor(x).astype(int)
    t = x - i
    j = i[:, None] + np.arange(-1, 3)
    if n == 1:
        j.fill(0)
    else:
        period = 2 * (n - 1)
        j = (n - 1) - abs(j % period - (n - 1))
    weights = (
        np.column_stack(
            (
                (1 - t) ** 3,
                4 - 6 * t * t + 3 * t**3,
                1 + 3 * t + 3 * t * t - 3 * t**3,
                t**3,
            )
        )
        / 6
    )
    weights[(x < 0) | (x > n - 1)] = 0
    return j, weights


def _scatter(grid: Grid, mask: np.ndarray | None, shape: tuple[int, int]) -> csr_matrix:
    """Transpose folded interpolation on prefiltered coefficients."""
    if isinstance(grid, CartesianSamplingGrid):
        coords = (grid.rows, grid.columns, grid.reflected_columns)
        rows, left, right = (a[grid.valid] for a in coords)
    else:
        rows, left, right = (
            a.ravel() for a in (grid.rows, grid.columns_positive, grid.columns_negative)
        )
    if mask is not None:
        rows, left, right = (a[mask] for a in (rows, left, right))
    iy, wy = _stencil(rows.astype(float), shape[0])
    ix, wx = _stencil(np.concatenate((left, right)).astype(float), shape[1])
    ix = ix.reshape(2, -1, 4).transpose(1, 0, 2).reshape(-1, 8)
    wx = wx.reshape(2, -1, 4).transpose(1, 0, 2).reshape(-1, 8)
    indices = iy[:, :, None] * shape[1] + ix[:, None, :]
    data = 0.5 * wy[:, :, None] * wx[:, None, :]
    p = csr_matrix(
        (data.ravel(), indices.ravel(), np.arange(rows.size + 1) * 32),
        shape=(rows.size, np.prod(shape)),
    )
    p.sum_duplicates()
    p.eliminate_zeros()
    return p.T.tocsr()


def _filter_lines(images: Array, axis: int) -> None:
    """Filter complete lines. Never split a recursive filter at a tile edge."""
    # Inverse filter F^-1 has mirrored end rows (4,2)/6. Half endpoint
    # weights D symmetrize it, hence F.T = D F D^-1.
    edge = images.swapaxes(0, axis)
    edge[0] *= 2
    edge[-1] *= 2
    spline_filter1d(images, order=3, axis=axis, output=images, mode="constant")
    edge[0] *= 0.5
    edge[-1] *= 0.5


def _prefilter_transpose(
    images: Array, pool: ThreadPoolExecutor | None = None
) -> Array:
    """Apply F.T in place on independent stripes, synchronizing between axes."""
    for axis in (1, 0):
        if images.shape[axis] == 1:
            continue
        if pool is None:
            _filter_lines(images, axis)
        else:
            jobs = [
                pool.submit(_filter_lines, stripe, axis)
                for stripe in np.array_split(images, 16, axis=1 - axis)
            ]
            for job in jobs:
                job.result()
    return images


@dataclass(frozen=True, slots=True)
class _Adjoint:
    factors: SVDFactors
    inverse: Array
    radial: Array
    scatter: csr_matrix
    shape: tuple[int, int]

    def gradient(self, weights: ArrayLike) -> Array:
        """Map order-by-radius weights back to the original detector pixels."""
        shape = (self.factors.vh.shape[1] // self.radial.shape[0], self.radial.shape[1])
        a = _values(weights, shape, "weights")
        c = a @ self.radial.T
        return _freeze(self.apply(c.reshape(1, -1)).reshape(self.shape))

    def samples(self, coefficients: Array) -> Array:
        """Map coefficient weights (batch, basis) to (samples, batch)."""
        f = self.factors
        modes = (coefficients @ f.vh.T) * self.inverse
        samples = f.expand(f.u @ modes.T)
        samples *= f.weights[:, None]
        return samples

    def apply(self, coefficients: Array) -> Array:
        """Map coefficient weights (batch, basis) to (pixels, batch)."""
        return self.to_pixels(self.samples(coefficients))

    def to_pixels(
        self, samples: Array, pool: ThreadPoolExecutor | None = None
    ) -> Array:
        """Map (samples, batch) to (pixels, batch) in detector row order."""
        # The in-place prefilter must operate on a view of the returned array.
        pixels = np.ascontiguousarray(self.scatter @ samples)
        _prefilter_transpose(pixels.reshape(*self.shape, -1), pool)
        return pixels


def _sd(cov: Array) -> Array:
    return _freeze(np.sqrt(cov.diagonal().T))


@readonly_state
@dataclass(frozen=True, slots=True)
class Uncertainty:
    """Same-radius covariances (degree, degree, radius) and SDs (degree, radius).

    Harmonic SDs have harmonic units. Beta quantities are dimensionless
    and omit order zero. Covariances have squared units.
    beta_valid marks finite, nonzero H_0 by radius. beta_snr is
    abs(H_0) / sigma_0 and is available for caller-selected thresholds.
    """

    harmonics_std: Array
    harmonics_cov: Array
    beta_std: Array | None
    beta_cov: Array | None
    beta_valid: NDArray[np.bool_] | None
    beta_snr: Array | None
    intensity_std: Array | None
    _operator: _Adjoint = field(repr=False)
    _variance: Array | None = field(repr=False)
    _orders: np.ndarray = field(repr=False)
    _harmonics: np.ndarray = field(repr=False)

    _normalized: tuple[tuple[Array, float], ...] = field(default=(), repr=False)

    def adjoint(self, weights: ArrayLike) -> Array:
        """Return detector gradient T.T @ weights for weights shaped like H."""
        return self._operator.gradient(weights)

    def linear_variance(self, weights: ArrayLike) -> float:
        """Variance of sum(weights * H), including cross-radius terms."""
        g = self.adjoint(weights)
        return self._pixel_covariance(g, g)

    def linear_covariance(self, weights_a: ArrayLike, weights_b: ArrayLike) -> float:
        """Covariance of two weighted sums, each with weights shaped like H."""
        return self._pixel_covariance(self.adjoint(weights_a), self.adjoint(weights_b))

    def _pixel_covariance(self, a: Array, b: Array) -> float:
        if self._variance is not None:
            return float(np.sum(self._variance * a * b))
        # Each normalized exposure contributes with squared weight 1/4.
        total = 0.0
        for p, n in self._normalized:
            da = a - np.sum(p * a)
            db = b - np.sum(p * b)
            total += np.sum(p * da * db) / (4 * n)
        return float(total)

    def normalized_combination(
        self, weights: Mapping[int, Real]
    ) -> tuple[Array, Array]:
        """Evaluate a weighted sum of normalized degrees and its delta SD."""
        if self.beta_valid is None:
            raise ValueError("normalization requires order zero")
        if not isinstance(weights, Mapping):
            raise TypeError("weights must map degrees to real numbers")
        w = np.zeros(len(self._orders))
        for degree, value in weights.items():
            if (
                isinstance(degree, bool)
                or not isinstance(degree, Integral)
                or degree not in self._orders
            ):
                raise ValueError("weights require fitted integer orders")
            if not isinstance(value, Real) or not np.isfinite(float(value)):
                raise ValueError("weights must be finite real numbers")
            w[self._orders == degree] = value
        h = self._harmonics
        d = np.where(self.beta_valid, h[0], np.nan)
        ratio = w[1:] @ h[1:] / d
        grad = np.broadcast_to(w[:, None], h.shape).copy()
        grad[0] = -ratio
        grad /= d
        v = _quadratic(grad.T[:, None, :], self.harmonics_cov.transpose(2, 0, 1))
        return _freeze(w[0] + ratio), _freeze(np.sqrt(v[:, 0]))


def _quadratic(jac: Array, cov: Array) -> Array:
    """Diagonal of J C J.T with a cancellation-aware roundoff check."""
    v = np.einsum("rij,rjk,rik->ri", jac, cov, jac)
    scale = np.einsum("rij,rjk,rik->ri", abs(jac), abs(cov), abs(jac))
    if np.any(v < -64 * np.finfo(float).eps * scale):
        raise ArithmeticError("negative propagated variance")
    return np.maximum(v, 0)


def _beta_uncertainty(
    h: np.ndarray, cov: Array
) -> tuple[NDArray[np.bool_], Array, Array, Array]:
    """Propagate beta by radius for harmonics with order zero in row zero."""
    n, nr = h.shape
    h0 = h[0]
    valid = _freeze(np.isfinite(h0) & (h0 != 0))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        snr = _freeze(np.abs(h0) / np.sqrt(cov[0, 0]))
    d = np.where(valid, h0.astype(float, copy=False), np.nan)
    jac = np.broadcast_to(np.eye(n)[1:], (nr, n - 1, n)).copy()
    jac[:, :, 0] = -h[1:].T / d[:, None]
    jac /= d[:, None, None]
    blocks = cov.transpose(2, 0, 1)
    bc = (jac @ blocks @ jac.swapaxes(1, 2)).transpose(1, 2, 0)
    idx = np.arange(n - 1)
    bc[idx, idx] = _quadratic(jac, blocks).T
    bc = _freeze((bc + bc.swapaxes(0, 1)) / 2)
    return valid, snr, _sd(bc), bc


def _covariance_domain(
    op: _Adjoint, variance: Array, origin_column: float
) -> tuple[_Adjoint, Array]:
    """Return a covariance-only operator and matching pixel standard deviations.

    For a centered odd detector, mirrored pixels have the same sensitivity.
    Independent variances add even when the observed counts differ. Keep the
    full operator for arbitrary adjoint queries and cross-radius statistics.
    """
    height, width = op.shape
    middle = width // 2
    if width < 3 or width % 2 == 0 or origin_column != middle:
        return op, np.sqrt(variance)

    columns = np.arange(middle, width)
    rows = np.arange(height)[:, None] * width + columns
    scatter = op.scatter[rows.ravel()]
    # F.T = D F D^-1. The new left endpoint was an interior pixel in
    # the full line. Cancel the extra factor of two before filtering and
    # compensate for the output factor of 1/2 in the standard deviation.
    center_rows = scatter.indptr[:: columns.size]
    for start, stop in zip(
        center_rows[:-1], scatter.indptr[1 :: columns.size], strict=True
    ):
        scatter.data[start:stop] *= 0.5
    root = np.sqrt(variance[:, middle:])
    # hypot avoids overflow when two individually finite variances sum to inf.
    np.hypot(root[:, 1:], np.sqrt(variance[:, :middle][:, ::-1]), out=root[:, 1:])
    root[:, 0] *= 2
    return replace(op, scatter=scatter, shape=root.shape), root


class _OperatorCache:
    """One immutable geometry per model. Publish only complete kernels."""

    def __init__(self):
        from threading import Lock

        self.lock = Lock()
        self.scatter = None
        self.kernel = None

    def stencil(self, grid, mask, shape):
        with self.lock:
            if self.scatter is None:
                self.scatter = _scatter(grid, mask, shape)
            return self.scatter

    def covariance(self, domain, root, n, block, advance, rcond, budget):
        nr = domain.radial.shape[1]
        count = n * (n + 1) // 2
        needed = 8 * nr * count * root.size
        if needed > budget:
            return _point_covariance(domain, root, n, block, advance)
        with self.lock:
            if self.kernel is None or self.kernel[0] != rcond:
                self.kernel = None
                packed = np.empty((nr, count, root.size))
                cov = _point_covariance(domain, root, n, block, advance, packed)
                packed.setflags(write=False)
                self.kernel = (rcond, packed)
                return cov
            packed = self.kernel[1]
        i, j = np.triu_indices(n)
        cov = np.empty((n, n, nr))
        values = (packed @ np.square(root.ravel())).T
        cov[i, j] = cov[j, i] = values
        advance(nr)
        return cov


def _point_covariance(
    op: _Adjoint,
    root: Array,
    n: int,
    block: int,
    advance: Callable[[int], None],
    packed: Array | None = None,
) -> Array:
    """Use wide SVD products and independently bounded detector batches."""
    nr = op.radial.shape[1]
    cov = np.empty((n, n, nr))
    root = root.ravel()
    # U can exceed a gigabyte. Amortize each traversal over multiple
    # detector batches, targeting 64 MiB of sample-space sensitivities.
    columns = (64 << 20) // (8 * max(op.factors.weights.size, op.factors.vh.shape[1]))
    width = block * max(1, columns // (block * n))
    workers = min(6, cpu_count() or 1) if root.size >= 65536 else 1
    with ThreadPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        for start in range(0, nr, width):
            basis = op.radial[:, start : start + width].T
            # Keep orders contiguous within each radius for BLAS Gram products.
            c = np.kron(np.eye(n), basis).reshape(n, len(basis), -1)
            samples = op.samples(c.transpose(1, 0, 2).reshape(n * len(basis), -1))
            for offset in range(0, len(basis), block):
                part = samples[:, offset * n : (offset + block) * n]
                pixels = op.to_pixels(part, pool)
                if packed is not None:
                    raw = pixels.reshape(len(root), -1, n)
                    first = start + offset
                    for k, (i, j) in enumerate(zip(*np.triu_indices(n), strict=True)):
                        np.multiply(
                            raw[:, :, i].T,
                            raw[:, :, j].T,
                            out=packed[first : first + raw.shape[1], k],
                        )
                pixels *= root[:, None]
                rows = pixels.reshape(len(root), -1, n).transpose(1, 2, 0)
                index = start + offset
                cov[:, :, index : index + len(rows)] = (
                    rows @ rows.swapaxes(1, 2)
                ).transpose(1, 2, 0)
                advance(len(rows))
                del rows, pixels, part
            del samples
    return cov


def _make_adjoint(
    result: PBasexResult,
    grid: Grid,
    mask: np.ndarray | None,
    factors: SVDFactors,
    fwhm: float,
    rcond: float,
    cache: _OperatorCache,
) -> _Adjoint:
    """Use the fit's sampling, weights and singular-value cutoff without noise."""
    radial = gaussian_radial_basis(
        result.radii, result.radial_centers, fwhm=fwhm, dtype=result.harmonics.dtype
    )
    return _Adjoint(
        factors,
        _inverse_singular_values(factors, rcond),
        radial,
        cache.stencil(grid, mask, result.image_shape),
        result.image_shape,
    )


def propagate(
    result: PBasexResult,
    grid: Grid,
    mask: np.ndarray | None,
    factors: SVDFactors,
    fwhm: float,
    rcond: float,
    variance: Array,
    block: int,
    *,
    advance: Callable[[int], None],
    cache: _OperatorCache | None = None,
    cache_bytes: int = 0,
) -> Uncertainty:
    """Accumulate Gram matrices in float64 and report completed output radii."""
    if cache is None:
        cache = _OperatorCache()
    h = result.harmonics
    op = _make_adjoint(result, grid, mask, factors, fwhm, rcond, cache)
    domain, root = _covariance_domain(op, variance, result.origin[1])
    cov = cache.covariance(domain, root, h.shape[0], block, advance, rcond, cache_bytes)
    return _from_covariance(result, cov, op, variance)


def _from_covariance(
    result: PBasexResult,
    cov: Array,
    op: _Adjoint,
    variance: Array | None,
    normalized: tuple[tuple[Array, float], ...] = (),
) -> Uncertainty:
    """Build radial uncertainties from same-radius harmonic covariance."""
    h = result.harmonics
    std = _sd(cov)
    valid = snr = bc = bs = intensity = None
    if result.beta is not None:
        valid, snr, bs, bc = _beta_uncertainty(h, cov)
        intensity = _freeze(4 * np.pi * result.radii.astype(float) ** 2 * std[0])
    return Uncertainty(
        std,
        _freeze(cov),
        bs,
        bc,
        valid,
        snr,
        intensity,
        op,
        variance,
        result.legendre_orders,
        h,
        normalized,
    )
