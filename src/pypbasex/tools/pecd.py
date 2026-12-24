"""Combine independent circular-polarization measurements on a common grid."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from math import comb
from typing import NamedTuple, cast, overload

import numpy as np
from numpy.typing import NDArray

from pypbasex.result import PBasexResult
from pypbasex.uncertainty import (
    Uncertainty,
    _beta_uncertainty,
    _freeze,
    _from_covariance,
    _quadratic,
    _validate_report,
)


class LPECDResult(NamedTuple):
    """Dimensionless radial LPECD and selected odd Legendre orders."""

    lpecd: NDArray[np.float64]
    calc_order: NDArray[np.int64]


class LPECDResultWithStd(NamedTuple):
    """Dimensionless radial LPECD, its standard deviation and selected orders."""

    lpecd: NDArray[np.float64]
    lpecd_std: NDArray[np.float64]
    calc_order: NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class _PairData:
    """Half-sum and half-difference detector images and their radial spectra.

    The totals are sums before normalization. Each normalized image sums
    to one. Images use (row, column). Spectra use (order, radius in pixels), with
    even_orders indexing even_harmonics, even_beta_orders indexing even_beta
    and odd_orders indexing both odd arrays. Only fitted orders are included.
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
    even_harmonics: NDArray[np.float64]
    odd_harmonics: NDArray[np.float64]
    even_beta: NDArray[np.float64]
    odd_beta: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PECDResult(_PairData):
    """Normalized half-sum and half-difference spectra without propagation."""

    lpecd_result: LPECDResult


@dataclass(frozen=True, slots=True)
class PECDResultWithStd(_PairData):
    """Paired spectra with same-radius covariance and propagated reports."""

    lpecd_result: LPECDResultWithStd
    even_harmonics_std: NDArray[np.float64]
    odd_harmonics_std: NDArray[np.float64]
    even_beta_std: NDArray[np.float64]
    odd_beta_std: NDArray[np.float64]
    odd_beta_cov: NDArray[np.float64]
    averaged_uncertainty: Uncertainty
    diff_uncertainty: Uncertainty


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


@overload
def _combine(
    orders: NDArray, beta: NDArray, cov: None, rows: NDArray[np.intp]
) -> LPECDResult: ...


@overload
def _combine(
    orders: NDArray, beta: NDArray, cov: NDArray, rows: NDArray[np.intp]
) -> LPECDResultWithStd: ...


def _combine(
    orders: NDArray, beta: NDArray, cov: NDArray | None, rows: NDArray[np.intp]
) -> LPECDResult | LPECDResultWithStd:
    selected = _freeze(orders[rows])
    weights = np.array([_weight(int(order)) for order in selected])
    values = _freeze(weights @ beta[rows])
    if cov is None:
        return LPECDResult(values, selected)
    cov = cov[np.ix_(rows, rows)]
    jac = np.broadcast_to(weights, (beta.shape[1], 1, weights.size))
    var = _quadratic(jac, cov.transpose(2, 0, 1))
    return LPECDResultWithStd(values, _freeze(np.sqrt(var[:, 0])), selected)


@overload
def lpecd(
    result: PBasexResult,
    calc_order: _CalcOrder = None,
    *,
    uncertainty: Uncertainty,
) -> LPECDResultWithStd: ...


@overload
def lpecd(
    result: PBasexResult,
    calc_order: _CalcOrder = None,
    *,
    uncertainty: None = None,
) -> LPECDResult: ...


def lpecd(
    result: PBasexResult,
    calc_order: _CalcOrder = None,
    *,
    uncertainty: Uncertainty | None = None,
) -> LPECDResult | LPECDResultWithStd:
    """Combine a nonempty subset of distinct fitted odd beta orders in any order.

    Use the beta values of a single PBasexResult normalized by its H0.
    Omit calc_order or pass None to include all fitted odd orders.
    Return (lpecd, calc_order) or (lpecd, lpecd_std, calc_order) with uncertainty.
    Values and SD use the pixel radius grid,
    shape (rmax + 1,). Pass result.compute_uncertainty()
    to propagate the same-radius beta covariance.
    """
    if not isinstance(result, PBasexResult):
        raise TypeError("lpecd requires a PBasexResult")
    orders = result.legendre_orders
    if uncertainty is not None:
        _validate_report(result, uncertainty)
    cov = None if uncertainty is None else uncertainty.beta_cov
    if orders[0] != 0 or not np.any(orders % 2):
        raise ValueError("lpecd requires order zero and at least one odd order")

    return _combine(orders, result.beta, cov, _selected_rows(orders, calc_order))


def _normalized_covariance(
    result: PBasexResult, total: float, report: Uncertainty
) -> NDArray:
    """Push (diag(p) - p p.T) / total through the fixed linear inversion."""
    raw = report.harmonics_cov
    if np.count_nonzero(cast(NDArray, result.original)) == 1:
        return np.zeros_like(raw)
    h = result.harmonics.astype(float) / total
    cov = (raw / total - h[:, None] * h[None, :]) / total
    i = np.arange(len(h))
    cov[i, i] = np.maximum(cov[i, i], 0)
    return cov


@overload
def paired_process(
    lcp_result: PBasexResult,
    rcp_result: PBasexResult,
    *,
    uncertainty: tuple[Uncertainty, Uncertainty],
    calc_order: _CalcOrder = None,
) -> PECDResultWithStd: ...


@overload
def paired_process(
    lcp_result: PBasexResult,
    rcp_result: PBasexResult,
    *,
    uncertainty: None = None,
    calc_order: _CalcOrder = None,
) -> PECDResult: ...


def paired_process(
    lcp_result: PBasexResult,
    rcp_result: PBasexResult,
    *,
    uncertainty: tuple[Uncertainty, Uncertainty] | None = None,
    calc_order: _CalcOrder = None,
) -> PECDResult | PECDResultWithStd:
    """Invert (LCP + RCP)/2 and (LCP - RCP)/2 with the original model and rcond.

    calc_order selects odd degrees only for the nested LPECDResult.
    None includes all fitted odd degrees. Other fields always retain all rows.
    Both legendre_orders arrays must match exactly and include zero.
    Gaps are allowed. Odd beta divides the
    difference harmonics by the average H_0. At zero H_0, beta is zero and
    its SD is NaN, following transform. Pass (lcp_report, rcp_report) for two independent
    exposures to propagate uncertainty. Each input is divided by its full detector sum.
    """
    left, right = lcp_result, rcp_result
    if not isinstance(left, PBasexResult) or not isinstance(right, PBasexResult):
        raise TypeError("paired_process requires two PBasexResult inputs")
    if not np.array_equal(left.legendre_orders, right.legendre_orders):
        raise ValueError(
            "paired_process requires identical legendre_orders, "
            f"got {left.legendre_orders.tolist()} and {right.legendre_orders.tolist()}"
        )
    if uncertainty is not None:
        if not isinstance(uncertainty, tuple) or len(uncertainty) != 2:
            raise TypeError("uncertainty must be a pair of LCP and RCP reports")
        lu, ru = uncertainty
        _validate_report(left, lu)
        _validate_report(right, ru)
        if lu._variance is None or ru._variance is None:
            raise ValueError("paired_process requires raw exposure reports")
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
    # Normalized combinations do not have independent Poisson pixels.
    for derived in (avg, diff):
        object.__setattr__(derived, "_paired", True)
    even_rows = np.flatnonzero(orders % 2 == 0)
    beta_rows = even_rows[1:]
    even = _freeze(avg.harmonics[even_rows])
    odd = _freeze(diff.harmonics[odd_rows])
    odd_beta = np.divide(odd, even[0], out=np.zeros_like(odd), where=even[0] != 0)

    common = _PairData(
        lcp_normalized=lcp,
        rcp_normalized=rcp,
        lcp_total=float(nl),
        rcp_total=float(nr),
        averaged_image=cast(NDArray[np.float64], avg.original),
        diff_image=cast(NDArray[np.float64], diff.original),
        averaged_result=avg,
        diff_result=diff,
        even_orders=_freeze(orders[even_rows]),
        odd_orders=odd_orders,
        even_beta_orders=_freeze(avg.beta_orders[beta_rows]),
        even_harmonics=even,
        odd_harmonics=odd,
        even_beta=_freeze(avg.beta[beta_rows]),
        odd_beta=_freeze(odd_beta),
    )
    data = {f.name: getattr(common, f.name) for f in fields(common)}
    if uncertainty is None:
        return PECDResult(
            **data, lpecd_result=_combine(odd_orders, odd_beta, None, selected)
        )

    lu, ru = uncertainty
    # Both images share a covariance. Reuse the two input inversions.
    cl = _normalized_covariance(left, nl, lu)
    cr = _normalized_covariance(right, nr, ru)
    combined = (cl + cr) / 4
    sources = ((lcp, nl), (rcp, nr))
    au = _from_covariance(avg, combined, lu._operator, None, sources)
    du = _from_covariance(diff, combined, lu._operator, None, sources)
    even_std = _freeze(au.harmonics_std[even_rows])
    odd_std = _freeze(du.harmonics_std[odd_rows])
    even_beta_std = _freeze(au.beta_std[beta_rows])
    # Joint covariance of average H0 and all fitted odd difference rows.
    # The marginal covariance is shared, while Cov(A,D) = (CL - CR)/4.
    rows = np.r_[0, odd_rows]
    cov = combined[np.ix_(rows, rows)]
    cov[0, 1:] = cov[1:, 0] = (cl[0, odd_rows] - cr[0, odd_rows]) / 4
    _, _, odd_beta_std, beta_cov = _beta_uncertainty(np.vstack((even[0], odd)), cov)

    return PECDResultWithStd(
        **data,
        averaged_uncertainty=au,
        diff_uncertainty=du,
        lpecd_result=_combine(odd_orders, odd_beta, beta_cov, selected),
        odd_beta_cov=beta_cov,
        even_harmonics_std=even_std,
        odd_harmonics_std=odd_std,
        even_beta_std=even_beta_std,
        odd_beta_std=odd_beta_std,
    )
