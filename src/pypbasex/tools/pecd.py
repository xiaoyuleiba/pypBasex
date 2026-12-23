"""Combine independent circular-polarization measurements on a common grid."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import comb
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from pypbasex.result import PBasexResult
from pypbasex.uncertainty import (
    _beta_uncertainty,
    _freeze,
    _from_covariance,
    _quadratic,
)


class LPECDResult(NamedTuple):
    """Dimensionless radial values, optional SD and the odd degrees used.

    calc_order is a read-only vector in the requested order, or all fitted
    odd degrees in fit order when no selection was supplied.
    """

    lpecd: NDArray[np.float64]
    lpecd_std: NDArray[np.float64] | None
    calc_order: NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class PECDResult:
    """Half-sum and half-difference detector images and their radial spectra.

    The totals are sums before normalization. Each normalized image sums
    to one. Images use (row, column). Spectra use (order, radius in pixels), with
    even_orders indexing even_harmonics, even_beta_orders indexing even_beta
    and odd_orders indexing both odd arrays. Only fitted orders are included.
    lpecd_result contains the weighted sum of selected odd beta and its optional
    standard deviation, each of shape (rmax + 1,).
    odd_beta_cov uses (odd order, odd order, radius in pixels).
    With no odd orders, the empty sum and its propagated SD are zero.
    """

    lcp_normalized: NDArray[np.float64]
    rcp_normalized: NDArray[np.float64]
    lcp_total: float
    rcp_total: float
    averaged_image: NDArray[np.float64]
    diff_image: NDArray[np.float64]
    averaged_result: PBasexResult
    diff_result: PBasexResult
    even_orders: NDArray[np.int64]
    odd_orders: NDArray[np.int64]
    even_beta_orders: NDArray[np.int64]
    even_harmonics: NDArray[np.floating]
    odd_harmonics: NDArray[np.floating]
    even_beta: NDArray[np.floating]
    odd_beta: NDArray[np.floating]
    lpecd_result: LPECDResult
    even_harmonics_std: NDArray[np.float64] | None = None
    odd_harmonics_std: NDArray[np.float64] | None = None
    even_beta_std: NDArray[np.float64] | None = None
    odd_beta_std: NDArray[np.float64] | None = None

    odd_beta_cov: NDArray[np.float64] | None = None


def _weight(degree: int) -> float:
    """Evaluate the odd degree 2k+1 directly using the central binomial coefficient."""
    k = degree // 2
    return 2 * (-1) ** k * comb(2 * k, k) / ((k + 1) * 4**k)


_CalcOrder = Sequence[int] | NDArray[np.integer] | None


def _selected_rows(orders: NDArray, calc_order: _CalcOrder) -> NDArray[np.intp]:
    """Map requested odd degrees to row indices in the supplied beta array."""
    if calc_order is None:
        return np.flatnonzero(orders % 2)
    elif isinstance(calc_order, np.ndarray):
        if calc_order.ndim != 1:
            raise ValueError("calc_order must be one-dimensional")
    elif not isinstance(calc_order, Sequence):
        raise TypeError("calc_order must be a sequence of integers")
    if len(calc_order) == 0:
        raise ValueError("calc_order must be nonempty")
    if any(
        isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in calc_order
    ):
        raise TypeError("calc_order must contain only integers")
    requested = [int(i) for i in calc_order]
    if len(set(requested)) != len(requested):
        raise ValueError("calc_order must contain distinct orders")
    index = {int(order): i for i, order in enumerate(orders) if order % 2}
    missing = [i for i in requested if i not in index]
    if missing:
        raise ValueError(
            f"calc_order must be a subset of fitted odd orders, invalid: {missing}"
        )
    return np.array([index[i] for i in requested])


def _combine(
    orders: NDArray, beta: NDArray, cov: NDArray | None, rows: NDArray[np.intp]
) -> LPECDResult:
    selected = _freeze(orders[rows])
    weights = np.array([_weight(int(order)) for order in selected])
    values = _freeze(weights @ beta[rows])
    if cov is None:
        return LPECDResult(values, None, selected)
    cov = cov[np.ix_(rows, rows)]
    jac = np.broadcast_to(weights, (beta.shape[1], 1, weights.size))
    var = _quadratic(jac, cov.transpose(2, 0, 1))
    return LPECDResult(values, _freeze(np.sqrt(var[:, 0])), selected)


def lpecd(
    result: PBasexResult,
    calc_order: _CalcOrder = None,
    variance: bool = False,
) -> LPECDResult:
    """Combine a nonempty subset of distinct fitted odd beta orders in any order.

    Use the beta values of a single PBasexResult normalized by its H0.
    Omit calc_order or pass None to include all fitted odd orders.
    Return (lpecd, lpecd_std, calc_order). Values and SD use the pixel radius grid,
    shape (rmax + 1,). The SD is None unless variance=True, which requires
    the input beta covariance at each radius.
    """
    if type(variance) is not bool:
        raise TypeError("variance must be a Boolean")
    if not isinstance(result, PBasexResult):
        raise TypeError("lpecd requires a PBasexResult")
    orders, beta = result.beta_orders, result.beta
    cov = (
        result.uncertainty.beta_cov
        if variance and result.uncertainty is not None
        else None
    )
    if orders is None or not np.any(orders % 2):
        raise ValueError("lpecd requires order zero and at least one odd order")
    if variance and cov is None:
        raise ValueError("variance=True requires uncertainty on result")

    return _combine(orders, beta, cov, _selected_rows(orders, calc_order))


def _normalized_covariance(result: PBasexResult, total: float) -> NDArray:
    """Push (diag(p) - p p.T) / total through the fixed linear inversion."""
    raw = result.uncertainty.harmonics_cov
    if np.count_nonzero(result.original) == 1:
        return np.zeros_like(raw)
    h = result.harmonics.astype(float) / total
    cov = (raw / total - h[:, None] * h[None, :]) / total
    i = np.arange(len(h))
    cov[i, i] = np.maximum(cov[i, i], 0)
    return cov


def paired_process(
    lcp_result: PBasexResult,
    rcp_result: PBasexResult,
    variance: bool = False,
    calc_order: _CalcOrder = None,
) -> PECDResult:
    """Invert (LCP + RCP)/2 and (LCP - RCP)/2 with the original model and rcond.

    calc_order selects odd degrees only for the nested LPECDResult.
    None includes all fitted odd degrees. Other fields always retain all rows.
    Both legendre_orders arrays must match exactly and include zero.
    Gaps are allowed. Odd beta divides the
    difference harmonics by the average H_0. At zero H_0, beta is zero and
    its SD is NaN, following transform. True requires two independent
    exposures with propagated uncertainty. Each input is divided by its full detector sum.
    """
    if type(variance) is not bool:
        raise TypeError("variance must be a Boolean")
    left, right = lcp_result, rcp_result
    if not isinstance(left, PBasexResult) or not isinstance(right, PBasexResult):
        raise TypeError("paired_process requires two PBasexResult inputs")
    if not np.array_equal(left.legendre_orders, right.legendre_orders):
        raise ValueError(
            "paired_process requires identical legendre_orders, "
            f"got {left.legendre_orders.tolist()} and {right.legendre_orders.tolist()}"
        )
    lu, ru = left.uncertainty, right.uncertainty
    if variance and (lu is None or ru is None):
        raise ValueError("variance=True requires uncertainty on both results")
    model = left._model
    if (
        model is None
        or right._model is None
        or left.original is None
        or right.original is None
    ):
        raise ValueError(
            "paired_process requires the live transform model for both results"
        )
    if model is not right._model or left._rcond != right._rcond:
        raise ValueError("paired_process requires the same model and rcond")
    orders = model.legendre_orders
    if orders[0] != 0:
        raise ValueError("paired_process requires Legendre order zero")

    odd_rows = np.flatnonzero(orders % 2 == 1)
    odd_orders = _freeze(orders[odd_rows])
    selected = _selected_rows(odd_orders, calc_order)

    nl = left.original.sum(dtype=float)
    nr = right.original.sum(dtype=float)
    if not (np.isfinite(nl) and np.isfinite(nr) and nl > 0 and nr > 0):
        raise ValueError("each original must have a finite positive total")
    lcp = _freeze(left.original.astype(float, copy=False) / nl)
    rcp = _freeze(right.original.astype(float, copy=False) / nr)
    avg = model.transform((lcp + rcp) / 2, rcond=left._rcond)
    diff = model.transform((lcp - rcp) / 2, rcond=left._rcond)
    even_rows = np.flatnonzero(orders % 2 == 0)
    beta_rows = np.flatnonzero(avg.beta_orders % 2 == 0)
    even = _freeze(avg.harmonics[even_rows])
    odd = _freeze(diff.harmonics[odd_rows])
    odd_beta = np.divide(odd, even[0], out=np.zeros_like(odd), where=even[0] != 0)

    beta_cov = None
    even_std = odd_std = even_beta_std = odd_beta_std = None
    if variance:
        # Both images share a covariance. Reuse the two input inversions.
        cl = _normalized_covariance(left, nl)
        cr = _normalized_covariance(right, nr)
        combined = (cl + cr) / 4
        sources = ((lcp, nl), (rcp, nr))
        au = _from_covariance(avg, combined, lu._operator, None, sources)
        du = _from_covariance(diff, combined, lu._operator, None, sources)
        object.__setattr__(avg, "uncertainty", au)
        object.__setattr__(diff, "uncertainty", du)
        even_std = _freeze(au.harmonics_std[even_rows])
        odd_std = _freeze(du.harmonics_std[odd_rows])
        even_beta_std = _freeze(au.beta_std[beta_rows])
        # Joint covariance of average H0 and all fitted odd difference rows.
        # The marginal covariance is shared, while Cov(A,D) = (CL - CR)/4.
        rows = np.r_[0, odd_rows]
        cov = combined[np.ix_(rows, rows)]
        cov[0, 1:] = cov[1:, 0] = (cl[0, odd_rows] - cr[0, odd_rows]) / 4
        _, _, odd_beta_std, beta_cov = _beta_uncertainty(np.vstack((even[0], odd)), cov)

    return PECDResult(
        lcp_normalized=lcp,
        rcp_normalized=rcp,
        lcp_total=float(nl),
        rcp_total=float(nr),
        averaged_image=avg.original,
        diff_image=diff.original,
        averaged_result=avg,
        diff_result=diff,
        even_orders=_freeze(orders[even_rows]),
        odd_orders=odd_orders,
        even_beta_orders=_freeze(avg.beta_orders[beta_rows]),
        even_harmonics=even,
        odd_harmonics=odd,
        even_beta=_freeze(avg.beta[beta_rows]),
        odd_beta=_freeze(odd_beta),
        lpecd_result=_combine(odd_orders, odd_beta, beta_cov, selected),
        odd_beta_cov=beta_cov,
        even_harmonics_std=even_std,
        odd_harmonics_std=odd_std,
        even_beta_std=even_beta_std,
        odd_beta_std=odd_beta_std,
    )
