"""Convert a radial pBasex yield to a kinetic energy density."""

from __future__ import annotations

from typing import Literal, NamedTuple, overload

import numpy as np
from numpy.typing import NDArray

from pypbasex._validation import RealScalar, positive_real
from pypbasex.result import PBasexResult
from pypbasex.uncertainty import Uncertainty, _validate_report


class EnergySpectrum(NamedTuple):
    """Kinetic energy and yield per unit energy on the original radial grid."""

    pKE: NDArray[np.float64]
    spectrum: NDArray[np.float64]


class EnergySpectrumWithStd(NamedTuple):
    """Energy spectrum with pointwise standard deviations in spectrum units."""

    pKE: NDArray[np.float64]
    spectrum: NDArray[np.float64]
    std: NDArray[np.float64]


@overload
def energy_spectrum(
    result: PBasexResult,
    k: RealScalar,
    *,
    uncertainty: None = None,
    normalization: Literal["minmax", "area"] | None = None,
) -> EnergySpectrum: ...


@overload
def energy_spectrum(
    result: PBasexResult,
    k: RealScalar,
    *,
    uncertainty: Uncertainty,
    normalization: Literal["minmax", "area"] | None = None,
) -> EnergySpectrumWithStd: ...


def energy_spectrum(
    result: PBasexResult,
    k: RealScalar,
    *,
    uncertainty: Uncertainty | None = None,
    normalization: Literal["minmax", "area"] | None = None,
) -> EnergySpectrum | EnergySpectrumWithStd:
    """Convert an order-zero fit using pKE = k * r**2 for radius r in pixels.

    Supply a finite positive k in eV/px**2 for energies in eV and yield per eV.
    Each read-only array has shape (rmax + 1,) in increasing radius order.
    The energy grid is nonuniform. The raw density and its SD are zero at r = 0
    for finite harmonics. Pass the report from result.compute_uncertainty()
    to include std. The calibration is treated as exact.

    None preserves the raw density. "minmax" maps its extrema to 0 and 1.
    "area" divides by the trapezoidal integral over pKE. A zero or nonfinite
    divisor raises ValueError. The offset and divisor are treated as fixed
    when scaling std. For (S - b) / D the reported SD is sigma_S / abs(D).
    It excludes fluctuations of the estimated minimum, range or area and
    their covariance with S. A minmax peak may therefore have nonzero SD.
    """
    if normalization is not None:
        if not isinstance(normalization, str):
            raise TypeError("normalization must be a string or None")
        if normalization not in ("minmax", "area"):
            raise ValueError("normalization must be 'minmax', 'area' or None")
    if uncertainty is not None:
        _validate_report(result, uncertainty)
    k = positive_real(k, name="k")
    if result.legendre_orders[0] != 0:
        raise ValueError("energy_spectrum requires Legendre order zero")

    r = result.radii
    energy = k * r**2
    # Cancel r analytically in intensity / (2*k*r) to include the origin.
    factor = 2 * np.pi * r / k
    spectrum = factor * result.harmonics[0]
    scale = 1.0
    if normalization is not None:
        if normalization == "minmax":
            spectrum -= spectrum.min()
            scale = spectrum.max()
        else:
            scale = np.trapezoid(spectrum, x=energy)
        if not np.isfinite(scale) or scale == 0:
            raise ValueError(
                f"{normalization} normalization requires a finite nonzero divisor"
            )
        spectrum /= scale

    energy.setflags(write=False)
    spectrum.setflags(write=False)
    if uncertainty is None:
        return EnergySpectrum(energy, spectrum)

    std = factor * uncertainty.harmonics_std[0]
    if normalization is not None:
        std /= abs(scale)
    std.setflags(write=False)
    return EnergySpectrumWithStd(energy, spectrum, std)
