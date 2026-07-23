"""Tests for PBasexBasis configuration, state, and immutability."""

import numpy as np
import pytest

from pypbasex.basis_model import PBasexBasis, _BasisState
from pypbasex.errors import PBasexBasisNotPreparedError
from pypbasex.geometry import DetectorGeometry


class TestPBasexBasisConstruction:
    """Tests for PBasexBasis construction and lifecycle."""

    def test_constructor_validates_and_freezes_configuration(self) -> None:
        """Construct with full args, verify attrs and CONFIGURED state."""
        basis = PBasexBasis(
            image_shape=(100, 100),
            legendre_orders=[0, 2, 4],
            sampling="polar",
            dtype=np.float64,
            fwhm=2.0,
            radial_step=2,
            n_theta=90,
            projection_step=0.1,
            projection_cutoff=10.0,
        )
        assert basis.image_shape == (100, 100)
        np.testing.assert_array_equal(basis.legendre_orders, [0, 2, 4])
        assert basis.sampling == "polar"
        assert basis.dtype == np.float64
        assert basis._state is _BasisState.CONFIGURED

    def test_constructor_rejects_invalid_sampling(self) -> None:
        """sampling='invalid' raises ValueError."""
        with pytest.raises(ValueError, match="sampling"):
            PBasexBasis((100, 100), sampling="invalid")

    def test_constructor_rejects_bool_for_int_params(self) -> None:
        """n_theta=True raises TypeError."""
        with pytest.raises(TypeError, match="n_theta"):
            PBasexBasis((100, 100), n_theta=True)

    def test_constructor_rejects_float16_dtype(self) -> None:
        """dtype=np.float16 raises TypeError."""
        with pytest.raises(TypeError, match="dtype"):
            PBasexBasis((100, 100), dtype=np.float16)

    def test_constructor_accepts_defaults(self) -> None:
        """PBasexBasis((100, 100)) works with all defaults."""
        basis = PBasexBasis((100, 100))
        assert basis.image_shape == (100, 100)
        np.testing.assert_array_equal(basis.legendre_orders, [0, 2])
        assert basis.sampling == "polar"

    def test_image_shape_accepts_sequence(self) -> None:
        """[5, 5] works (not just tuple)."""
        basis = PBasexBasis([5, 5])
        assert basis.image_shape == (5, 5)

    def test_configured_basis_is_immutable(self) -> None:
        """Attribute assignment after construction raises AttributeError."""
        basis = PBasexBasis((100, 100))
        with pytest.raises(AttributeError, match="immutable"):
            basis.sampling = "cartesian"

    def test_factorize_on_configured_raises_not_prepared(self) -> None:
        """factorize() on CONFIGURED basis raises PBasexBasisNotPreparedError."""
        basis = PBasexBasis((100, 100))
        with pytest.raises(PBasexBasisNotPreparedError, match="prepare"):
            basis.factorize()

    def test_save_on_configured_raises_not_prepared(self) -> None:
        """save(path) on CONFIGURED basis raises PBasexBasisNotPreparedError."""
        basis = PBasexBasis((100, 100))
        with pytest.raises(PBasexBasisNotPreparedError, match="prepare"):
            basis.save("/tmp/test_basis")

    def test_constructor_stores_canonical_legendre_orders(self) -> None:
        """[2, 0, 2] is canonicalized to [0, 2]."""
        basis = PBasexBasis((100, 100), legendre_orders=[2, 0, 2])
        np.testing.assert_array_equal(basis.legendre_orders, [0, 2])

    def test_constructor_creates_detector_geometry(self) -> None:
        """geometry attribute is a DetectorGeometry instance."""
        basis = PBasexBasis((100, 100))
        assert isinstance(basis.geometry, DetectorGeometry)

    def test_constructor_computes_radial_centers(self) -> None:
        """radial_centers computed from rmax and radial_step."""
        basis = PBasexBasis((100, 100), rmax=20, radial_step=5)
        np.testing.assert_array_equal(
            basis.radial_centers,
            [0.0, 5.0, 10.0, 15.0, 20.0],
        )
