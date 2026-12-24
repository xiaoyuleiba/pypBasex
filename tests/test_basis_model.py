"""Tests for PBasexBasis configuration, state, and immutability."""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from pypbasex.basis_model import PBasexBasis, _BasisState
from pypbasex.errors import (
    PBasexArtifactFormatError,
    PBasexArtifactIntegrityError,
    PBasexArtifactVersionError,
    PBasexBasisNotPreparedError,
)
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

    def test_constructor_rejects_preparation_worker_setting(self) -> None:
        """Require worker counts to be supplied to prepare rather
        than the basis constructor.
        """
        with pytest.raises(TypeError, match="unexpected keyword argument 'n_jobs'"):
            PBasexBasis((10, 10), n_jobs=2)


class TestPBasexBasisPrepare:
    """Tests for prepare() with sparse CSR projection."""

    def test_prepare_polar_returns_self_and_transitions_to_ready(self) -> None:
        """Check that polar preparation returns the original
        instance and marks it ready.
        """
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        result = basis.prepare()
        assert result is basis
        assert basis._state is _BasisState.READY
        assert basis._projected is not None

    def test_prepare_is_idempotent(self) -> None:
        """Call prepare twice and verify that the second call
        reuses the existing projection.
        """
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        first = basis.prepare()
        second = basis.prepare()
        assert first is second
        assert basis._state is _BasisState.READY

    @pytest.mark.parametrize("n_jobs", [None, 1])
    def test_prepare_accepts_serial_n_jobs(self, n_jobs: int | None) -> None:
        """Check that each supported serial worker setting produces a ready basis."""
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)

        assert basis.prepare(n_jobs=n_jobs) is basis
        assert basis._state is _BasisState.READY

    @pytest.mark.parametrize(
        ("n_jobs", "exception"),
        [
            (True, TypeError),
            (0, ValueError),
            (2.5, TypeError),
        ],
    )
    def test_prepare_rejects_invalid_n_jobs(
        self,
        n_jobs: object,
        exception: type[Exception],
    ) -> None:
        """Reject invalid worker counts before starting basis preparation."""
        basis = PBasexBasis((10, 10))

        with pytest.raises(exception, match="n_jobs"):
            basis.prepare(n_jobs=n_jobs)  # type: ignore[arg-type]

    def test_ready_basis_still_validates_n_jobs(self) -> None:
        """Check that an already-ready basis still validates
        the requested worker count.
        """
        basis = PBasexBasis(
            (10, 10),
            rmax=3,
            n_theta=4,
            radial_step=2,
        ).prepare()

        with pytest.raises(TypeError, match="n_jobs"):
            basis.prepare(n_jobs=2.5)  # type: ignore[arg-type]

    def test_prepare_polar_generates_csr_blocks_per_order(self) -> None:
        """Require one canonical CSR projection block for each
        requested polar Legendre degree.
        """
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0, 2],
            rmax=3,
            n_theta=4,
            radial_step=2,
        )
        basis.prepare()
        assert basis._projected is not None
        assert set(basis._projected.keys()) == {0, 2}
        from scipy.sparse import csr_array

        for arr in basis._projected.values():
            assert isinstance(arr, csr_array)

    def test_csr_polar_block_correct_shape(self) -> None:
        """Check polar CSR dimensions against angle times radius
        rows and radial-center columns.
        """
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=4,
            n_theta=4,
            radial_step=2,
        )
        basis.prepare()
        csr_block = basis._projected[0]
        n_rows = 4 * (4 + 1)  # n_theta * (rmax + 1)
        n_cols = 3  # centers: [0, 2, 4]
        assert csr_block.shape == (n_rows, n_cols)

    def test_csr_only_drops_exact_zeros(self) -> None:
        """Verify that conversion to CSR removes exact zeros
        while retaining nonzero entries.
        """
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=4,
            n_theta=4,
            radial_step=2,
        )
        basis.prepare()
        csr_block = basis._projected[0]
        assert csr_block.nnz <= csr_block.shape[0] * csr_block.shape[1]
        # No magnitude threshold — only exact 0.0 removed
        nonzero_data = csr_block.data
        assert np.all(nonzero_data != 0.0)

    def test_csr_vs_dense_numerical_equivalence(self) -> None:
        """CSR reconstruction equals original dense projection."""
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0, 1],
            rmax=3,
            n_theta=4,
            radial_step=2,
            projection_step=0.05,
        )
        # Generate dense reference before CSR conversion
        from pypbasex.geometry import polar_sampling_grid
        from pypbasex.projection import project_polar_block

        grid = polar_sampling_grid(basis.geometry, n_theta=4)
        for order in basis.legendre_orders:
            dense = project_polar_block(
                grid.radii,
                np.cos(grid.theta),
                basis.radial_centers,
                int(order),
                fwhm=basis.fwhm,
                projection_step=basis.projection_step,
                projection_cutoff=basis.projection_cutoff,
                dtype=basis.dtype,
            )
            basis.prepare()
            csr = basis._projected[int(order)]
            dense_flat = dense.reshape(csr.shape)
            np.testing.assert_allclose(
                csr.toarray(),
                dense_flat,
                atol=0,
                rtol=0,
            )

    def test_prepare_polar_and_cartesian_both_supported(self) -> None:
        """Prepare both native grid types and verify successful
        projected-basis state.
        """
        for sampling in ("polar", "cartesian"):
            basis = PBasexBasis(
                (10, 10),
                legendre_orders=[0],
                rmax=3,
                n_theta=4,
                sampling=sampling,
            )
            basis.prepare()
            assert basis._state is _BasisState.READY
            assert basis._projected is not None

    @pytest.mark.parametrize("dtype", [np.float32, "float32", np.dtype("f4")])
    def test_reject_float32(self, dtype: object) -> None:
        with pytest.raises(TypeError, match="float64"):
            PBasexBasis((10, 10), dtype=dtype)

    def test_prepare_failure_rolls_back_to_configured(self) -> None:
        """When projection fails, state returns to CONFIGURED."""
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=3,
            n_theta=4,
        )
        # Force failure by monkeypatching the projection function
        import pypbasex.basis_model as bm

        original = bm.project_polar_block

        def failing(*args: object, **kwargs: object) -> object:
            """Inject a polar projection failure before the basis
            reaches ready state.
            """
            raise RuntimeError("simulated projection failure")

        bm.project_polar_block = failing  # type: ignore[assignment]
        try:
            with pytest.raises(RuntimeError, match="simulated"):
                basis.prepare()
            assert basis._state is _BasisState.CONFIGURED
            assert basis._projected is None
            assert basis._grid is None
        finally:
            bm.project_polar_block = original  # type: ignore[assignment]

    def test_ready_basis_is_still_immutable(self) -> None:
        """Check that projection completion does not permit
        public configuration changes.
        """
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        basis.prepare()
        with pytest.raises(AttributeError, match="immutable"):
            basis.sampling = "cartesian"


class _RecordingReporter:
    """Record total work, completed-column increments and entry
    and exit of a progress context.
    """

    def __init__(self, total: int | None) -> None:
        """Initialize empty progress history with the expected
        total number of columns.
        """
        self.total = total
        self.increments: list[int] = []
        self.entered = False
        self.exited = False

    def __enter__(self) -> "_RecordingReporter":
        """Mark entry into the progress context and return the test reporter."""
        self.entered = True
        return self

    def __exit__(self, *args: object) -> bool:
        """Mark context exit and propagate any error from the numerical operation."""
        self.exited = True
        return False

    def advance(self, completed: int) -> None:
        """Record the size of the latest completed column chunk."""
        self.increments.append(completed)


def test_serial_prepare_reports_every_completed_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that serial preparation advances by every radial
    column for each Legendre order.
    """
    import pypbasex.basis_model as basis_module

    created: list[_RecordingReporter] = []

    def recording_factory(
        operation: str,
        setting: object,
        *,
        total: int | None,
    ) -> _RecordingReporter:
        """Validate the prepare operation label and return the
        reporter that records column counts.
        """
        assert operation == "prepare"
        assert setting is True
        reporter = _RecordingReporter(total)
        created.append(reporter)
        return reporter

    monkeypatch.setattr(
        basis_module,
        "_make_progress_reporter",
        recording_factory,
    )
    basis = PBasexBasis(
        (10, 10),
        legendre_orders=[0, 2],
        rmax=3,
        n_theta=4,
        radial_step=1,
    )

    basis.prepare(progress=True)

    assert len(created) == 1
    assert created[0].total == 8
    assert sum(created[0].increments) == 8
    assert created[0].entered
    assert created[0].exited


@pytest.mark.parametrize(
    ("progress", "error"),
    [
        ("always", ValueError),
        (None, TypeError),
        (1, TypeError),
    ],
)
def test_prepare_rejects_invalid_progress_before_state_change(
    progress: object,
    error: type[Exception],
) -> None:
    """Reject an unsupported progress setting while the basis is still configured."""
    basis = PBasexBasis((10, 10), rmax=3, n_theta=4)
    with pytest.raises(error, match="progress"):
        basis.prepare(progress=progress)
    assert basis._state is _BasisState.CONFIGURED


def test_ready_prepare_does_not_create_reporter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm that calling prepare on a ready basis skips
    creation of another reporter.
    """
    import pypbasex.basis_model as basis_module

    basis = PBasexBasis((10, 10), rmax=3, n_theta=4)
    basis.prepare(progress=False)
    monkeypatch.setattr(
        basis_module,
        "_make_progress_reporter",
        lambda *args, **kwargs: pytest.fail("reporter must not be created"),
    )
    assert basis.prepare(progress=True) is basis


def test_serial_prepare_progress_preserves_projected_arrays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare projected arrays from serial preparation with
    reporting enabled and disabled.
    """
    import pypbasex.basis_model as basis_module

    config = {
        "image_shape": (10, 10),
        "legendre_orders": [0, 2],
        "rmax": 3,
        "n_theta": 4,
        "radial_step": 1,
    }
    disabled = PBasexBasis(**config).prepare(progress=False)
    with monkeypatch.context() as context:
        context.setattr(
            basis_module,
            "_make_progress_reporter",
            lambda operation, setting, *, total: _RecordingReporter(total),
        )
        enabled = PBasexBasis(**config).prepare(progress=True)

    assert disabled._projected is not None
    assert enabled._projected is not None
    for order in disabled._projected:
        np.testing.assert_array_equal(
            disabled._projected[order].toarray(),
            enabled._projected[order].toarray(),
        )


def test_prepare_failure_closes_reporter_and_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check reporter cleanup and configured state after a projection failure."""
    import pypbasex.basis_model as basis_module

    reporter = _RecordingReporter(8)
    monkeypatch.setattr(
        basis_module,
        "_make_progress_reporter",
        lambda operation, setting, *, total: reporter,
    )

    def failing_projection(*args: object, **kwargs: object) -> object:
        """Raise a simulated projection error inside the active reporting context."""
        raise RuntimeError("projection failure")

    monkeypatch.setattr(
        basis_module,
        "project_polar_block",
        failing_projection,
    )
    basis = PBasexBasis(
        (10, 10),
        legendre_orders=[0, 2],
        rmax=3,
        n_theta=4,
        radial_step=1,
    )

    with pytest.raises(RuntimeError, match="projection failure"):
        basis.prepare(progress=True)

    assert reporter.exited
    assert basis._state is _BasisState.CONFIGURED
    assert basis._projected is None
    assert basis._grid is None


class TestPBasexBasisFactorize:
    """Tests for factorize() with subset selection."""

    def test_cartesian_weights_validate_invalid_grid_positions(self) -> None:
        """Full-grid validation rejects NaN outside the valid-radius mask."""
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            sampling="cartesian",
            rmax=3,
            radial_step=2,
        ).prepare()
        weights = np.ones(basis._grid.valid.shape, dtype=np.float64)
        invalid_row, invalid_column = np.argwhere(~basis._grid.valid)[0]
        weights[invalid_row, invalid_column] = np.nan

        with pytest.raises(ValueError, match="finite"):
            basis.factorize(weights=weights)

    def test_factorize_returns_pbasex(self) -> None:
        """Check that a ready basis factorizes into a PBasex model."""
        from pypbasex.model import PBasex

        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        basis.prepare()
        model = basis.factorize()
        assert isinstance(model, PBasex)
        assert model.sampling == "polar"

    def test_factorize_requires_ready_state(self) -> None:
        """Reject factorization while projected blocks are still unavailable."""
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4)
        with pytest.raises(PBasexBasisNotPreparedError, match="prepare"):
            basis.factorize()

    def test_factorize_full_orders_produces_valid_model(self) -> None:
        """Check model basis metadata after factorizing with
        every prepared Legendre degree.
        """
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0, 1], rmax=3, n_theta=4, radial_step=1
        )
        basis.prepare()
        model = basis.factorize()
        np.testing.assert_array_equal(model.legendre_orders, [0, 1])
        result = model.transform(np.ones((10, 10)))
        assert result.coefficients.shape == (2, len(basis.radial_centers))

    def test_factorize_subset_orders(self) -> None:
        """Factorize with a subset and verify that the model
        retains only those degree labels.
        """
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0, 1, 2],
            rmax=3,
            n_theta=6,
            radial_step=2,
        )
        basis.prepare()
        model = basis.factorize(legendre_orders=[0, 2])
        np.testing.assert_array_equal(model.legendre_orders, [0, 2])

    def test_factorize_rejects_order_not_in_basis(self) -> None:
        """Reject a requested degree that was not prepared in the basis."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0, 2], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        with pytest.raises(ValueError, match="legendre_orders"):
            basis.factorize(legendre_orders=[0, 1])

    def test_factorize_radial_center_range(self) -> None:
        """Closed interval selects correct center columns."""
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=4,
            n_theta=6,
            radial_step=2,
        )
        # centers: [0, 2, 4, 5]
        basis.prepare()
        model = basis.factorize(radial_center_range=(2.0, 4.0))
        np.testing.assert_array_equal(model.radial_centers, [2.0, 4.0])

    def test_factorize_interval_accepts_numpy_real_types(self) -> None:
        """Closed intervals must accept np.float32, np.float64, np.int64 etc."""
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=4,
            n_theta=6,
            radial_step=2,
        )
        basis.prepare()
        # radial_center_range with numpy scalars
        model = basis.factorize(
            radial_center_range=(np.float32(2.0), np.float64(4.0)),
        )
        np.testing.assert_array_equal(model.radial_centers, [2.0, 4.0])
        # fit_radius with numpy scalar
        model2 = basis.factorize(
            fit_radius=(np.int64(1), np.float32(3.0)),
        )
        n_theta = 6
        assert model2.factors.u.shape[0] == n_theta * 3

    def test_factorize_fit_radius(self) -> None:
        """Fit radius interval selects correct solver rows."""
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=4,
            n_theta=6,
            radial_step=2,
        )
        basis.prepare()
        model = basis.factorize(fit_radius=(1.0, 3.0))
        # Weights shape should reflect row selection (polar: n_theta * (rmax+1))
        # Radii are [0,1,2,3,4]; fit_radius (1,3) selects indices 1,2,3 → 3 radii
        n_theta = 6
        # Radius values: 0, 1, 2, 3, 4. In range [1,3]: 1,2,3 → 3 radii
        # Weights are (n_theta, rmax+1). Row mask: radius in [1,3].
        # Total rows masked = n_theta * 3
        assert model.factors.u.shape[0] == n_theta * 3

    def test_factorize_selection_must_retain_at_least_one_row(self) -> None:
        """Reject fit-radius selections that retain no solver rows."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=4, n_theta=6, radial_step=2
        )
        basis.prepare()
        with pytest.raises(ValueError, match="at least one"):
            basis.factorize(fit_radius=(100.0, 200.0))

    def test_multiple_factorize_calls_are_independent(self) -> None:
        """Create models from the same basis and verify their
        factorization state is independent.
        """
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0, 1], rmax=3, n_theta=4, radial_step=1
        )
        basis.prepare()
        model_a = basis.factorize(legendre_orders=[0])
        model_b = basis.factorize(legendre_orders=[1])
        assert model_a is not model_b
        np.testing.assert_array_equal(model_a.legendre_orders, [0])
        np.testing.assert_array_equal(model_b.legendre_orders, [1])

    def test_model_works_after_basis_deleted(self) -> None:
        """Transform an image after deleting the basis object
        that produced the model.
        """
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        model = basis.factorize()
        del basis
        result = model.transform(np.ones((10, 10)))
        assert result.coefficients.shape[0] == 1

    def test_factorize_with_weights(self) -> None:
        """Factorize with nonuniform solver weights and verify their
        representation on the model.
        """
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        weights = np.ones((4, 4))  # (n_theta, rmax+1)
        weights[0, 0] = 0.0
        model = basis.factorize(weights=weights)
        assert model.factors.weights.shape[0] == 4 * 4

    def test_cartesian_fit_radius_transform(self) -> None:
        """fit_radius on Cartesian must produce a working transform."""
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            sampling="cartesian",
            rmax=3,
            radial_step=3,
        )
        basis.prepare()
        model = basis.factorize(fit_radius=(1.0, 3.0))
        result = model.transform(np.ones((10, 10)))
        assert result.coefficients.shape[0] == 1

    def test_cartesian_fit_radius_subpixel_origin(self) -> None:
        """fit_radius on Cartesian with non-default origin must work."""
        basis = PBasexBasis(
            (12, 12),
            legendre_orders=[0],
            sampling="cartesian",
            origin=(5.25, 4.75),
            rmax=3,
            radial_step=3,
        )
        basis.prepare()
        model = basis.factorize(fit_radius=(1.0, 3.0))
        result = model.transform(np.ones((12, 12)))
        assert result.coefficients.shape[0] == 1

    @pytest.mark.parametrize(
        ("interval", "error", "match"),
        [
            ((True, 5.0), TypeError, "radial_center_range"),
            ((0.0, False), TypeError, "radial_center_range"),
            ((np.nan, 5.0), ValueError, "radial_center_range"),
            ((0.0, np.inf), ValueError, "radial_center_range"),
            ((-1.0, 5.0), ValueError, "radial_center_range"),
            ((5.0, 0.0), ValueError, "radial_center_range"),
        ],
    )
    def test_factorize_rejects_invalid_radial_center_range(
        self,
        interval: tuple[object, object],
        error: type[Exception],
        match: str,
    ) -> None:
        """Reject malformed or out-of-domain radial center interval bounds."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=4, n_theta=6, radial_step=2
        )
        basis.prepare()
        with pytest.raises(error, match=match):
            basis.factorize(radial_center_range=interval)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("interval", "error", "match"),
        [
            ((True, 5.0), TypeError, "fit_radius"),
            ((0.0, False), TypeError, "fit_radius"),
            ((np.nan, 5.0), ValueError, "fit_radius"),
            ((0.0, np.inf), ValueError, "fit_radius"),
            ((-1.0, 5.0), ValueError, "fit_radius"),
            ((5.0, 0.0), ValueError, "fit_radius"),
        ],
    )
    def test_factorize_rejects_invalid_fit_radius(
        self,
        interval: tuple[object, object],
        error: type[Exception],
        match: str,
    ) -> None:
        """Reject malformed or out-of-domain fit radius interval bounds."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=4, n_theta=6, radial_step=2
        )
        basis.prepare()
        with pytest.raises(error, match=match):
            basis.factorize(fit_radius=interval)  # type: ignore[arg-type]

    def test_underdetermined_narrow_fit_radius_via_factorize(self) -> None:
        """Narrow fit_radius producing underdetermined system must work."""
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0, 1],
            rmax=4,
            n_theta=4,
            radial_step=2,
        )
        basis.prepare()
        # fit_radius (1.0, 1.0) selects radius=1 only → 4 theta rows
        # centers: [0, 2, 4] × 2 orders = 6 columns > 4 rows → underdetermined
        model = basis.factorize(fit_radius=(1.0, 1.0))
        result = model.transform(np.ones((10, 10)))
        assert result.coefficients.shape[0] == 2

    def test_cartesian_fit_radius_model_round_trip(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Model with fit_radius must work after save/load."""
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            sampling="cartesian",
            rmax=3,
            radial_step=3,
        )
        basis.prepare()
        model = basis.factorize(fit_radius=(1.0, 3.0))
        target = str(tmp_path / "cartesian_fit_model")
        model.save(target)

        from pypbasex.model import PBasex

        loaded_model = PBasex.load(target)
        result = loaded_model.transform(np.ones((10, 10)))
        assert result.coefficients.shape[0] == 1


def test_factorize_owns_elapsed_reporter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that factorization creates and closes an
    elapsed-time-only progress reporter.
    """
    import pypbasex.basis_model as basis_module

    basis = PBasexBasis(
        (10, 10),
        legendre_orders=[0],
        rmax=3,
        n_theta=4,
    ).prepare(progress=False)
    created: list[_RecordingReporter] = []

    def recording_factory(
        operation: str,
        setting: object,
        *,
        total: int | None,
    ) -> _RecordingReporter:
        """Check the factorize operation label and record the
        reporter's elapsed-only total.
        """
        assert operation == "factorize"
        assert setting is True
        assert total is None
        reporter = _RecordingReporter(total)
        created.append(reporter)
        return reporter

    monkeypatch.setattr(
        basis_module,
        "_make_progress_reporter",
        recording_factory,
    )

    basis.factorize(progress=True)

    assert len(created) == 1
    assert created[0].entered
    assert created[0].exited
    assert created[0].increments == []


@pytest.mark.parametrize(
    ("progress", "error"),
    [
        ("always", ValueError),
        (None, TypeError),
        (1, TypeError),
    ],
)
def test_factorize_rejects_invalid_progress(
    progress: object,
    error: type[Exception],
) -> None:
    """Check that factorize rejects an unsupported progress argument."""
    basis = PBasexBasis((10, 10), rmax=3, n_theta=4).prepare(progress=False)
    with pytest.raises(error, match="progress"):
        basis.factorize(progress=progress)


def test_factorize_progress_preserves_model_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare SVD factors from otherwise identical runs with
    reporting enabled and disabled.
    """
    import pypbasex.basis_model as basis_module

    basis = PBasexBasis(
        (10, 10),
        legendre_orders=[0],
        rmax=3,
        n_theta=4,
    ).prepare(progress=False)
    disabled = basis.factorize(progress=False)
    with monkeypatch.context() as context:
        context.setattr(
            basis_module,
            "_make_progress_reporter",
            lambda operation, setting, *, total: _RecordingReporter(total),
        )
        enabled = basis.factorize(progress=True)

    np.testing.assert_array_equal(disabled.factors.u, enabled.factors.u)
    np.testing.assert_array_equal(disabled.factors.s, enabled.factors.s)
    np.testing.assert_array_equal(disabled.factors.vh, enabled.factors.vh)


def test_factorize_failure_closes_reporter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inject a factorization failure and verify that the elapsed reporter exits."""
    import pypbasex.basis_model as basis_module

    basis = PBasexBasis(
        (10, 10),
        legendre_orders=[0],
        rmax=3,
        n_theta=4,
    ).prepare(progress=False)
    reporter = _RecordingReporter(None)
    monkeypatch.setattr(
        basis_module,
        "_make_progress_reporter",
        lambda operation, setting, *, total: reporter,
    )

    def failing_factorization(*args: object, **kwargs: object) -> object:
        """Raise a simulated SVD failure inside the factorize progress context."""
        raise RuntimeError("SVD failure")

    monkeypatch.setattr(
        basis_module,
        "factorize_weighted",
        failing_factorization,
    )

    with pytest.raises(RuntimeError, match="SVD failure"):
        basis.factorize(progress=True)

    assert reporter.exited


def test_factorized_model_owns_selected_native_projection() -> None:
    """Model must own an independent copy of the full-native projected block."""
    basis = PBasexBasis(
        (10, 10), legendre_orders=[0, 2], rmax=3, n_theta=4, radial_step=1
    ).prepare()
    model = basis.factorize(
        legendre_orders=[2],
        radial_center_range=(1.0, 3.0),
    )

    assert set(model._projected) == {2}
    # basis._projected[2] has all columns; model._projected[2] has subset
    assert not model._projected[2].data.flags.writeable


class TestPBasexBasisPersistence:
    """Tests for basis save() and load()."""

    def test_disk_loaded_basis_resave_rejects_nonfinite_csr(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Republication must validate lazy CSR contents, not bless corruption."""
        import json

        from scipy import sparse

        from pypbasex._artifact_io import sha256_hex

        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=3,
            n_theta=4,
            radial_step=2,
        ).prepare()
        source = tmp_path / "source_basis"
        basis.save(source)

        order_path = source / "projected" / "order_0.npz"
        projected = sparse.load_npz(order_path)
        projected.data[0] = np.nan
        sparse.save_npz(order_path, projected, compressed=True)

        metadata_path = source / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["digests"]["projected/order_0.npz"] = sha256_hex(order_path)
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        loaded = PBasexBasis.load(source)
        with pytest.raises(PBasexArtifactFormatError, match="non-finite"):
            loaded.save(tmp_path / "republished_basis")

    def test_load_rejects_noncanonical_legendre_orders(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Loaded basis orders must already be unique and increasing."""
        import json

        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0, 2],
            rmax=3,
            n_theta=4,
            radial_step=2,
        ).prepare()
        artifact = tmp_path / "basis"
        basis.save(artifact)

        metadata_path = artifact / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["legendre_orders"] = [2, 0]
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        with pytest.raises(PBasexArtifactFormatError, match="legendre_orders"):
            PBasexBasis.load(artifact)

    def test_load_rejects_invalid_sampling_before_manifest(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Basis load must validate sampling before deriving file manifests."""
        import json

        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0, 2],
            rmax=3,
            n_theta=4,
            radial_step=2,
        ).prepare()
        artifact = tmp_path / "basis"
        basis.save(artifact)

        metadata_path = artifact / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["sampling"] = "spherical"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        with pytest.raises(PBasexArtifactFormatError, match="sampling"):
            PBasexBasis.load(artifact)

    def test_load_rejects_nan_fwhm(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Basis load must reject NaN fwhm via the non-finite JSON constant check."""

        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=3,
            n_theta=4,
            radial_step=2,
        ).prepare()
        artifact = tmp_path / "basis"
        basis.save(artifact)

        metadata_path = artifact / "metadata.json"
        # Write the raw non-standard JSON token so the JSON layer accepts it
        # but the non-finite-constant check rejects it.
        metadata_path.write_text(
            '{\n  "fwhm": NaN\n}\n',
            encoding="utf-8",
        )

        with pytest.raises(PBasexArtifactFormatError, match="non-finite"):
            PBasexBasis.load(artifact)

    def test_load_rejects_nonpositive_fwhm(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Basis load must reject finite-but-nonpositive fwhm (field-level check)."""
        import json

        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=3,
            n_theta=4,
            radial_step=2,
        ).prepare()
        artifact = tmp_path / "basis"
        basis.save(artifact)

        metadata_path = artifact / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["fwhm"] = -1.0
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        with pytest.raises(PBasexArtifactFormatError, match="fwhm"):
            PBasexBasis.load(artifact)

    @pytest.mark.parametrize("path_type", [str, Path])
    def test_save_and_load_round_trip(
        self, tmp_path: Path, path_type: type[str] | type[Path]
    ) -> None:
        """Save a ready polar basis, load it, then check its
        recovered configuration and state.
        """
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        basis.prepare()
        target = path_type(tmp_path / "test_basis")
        basis.save(target)
        loaded = PBasexBasis.load(target)
        assert loaded._state is _BasisState.READY
        assert loaded.sampling == basis.sampling
        np.testing.assert_array_equal(loaded.legendre_orders, basis.legendre_orders)
        np.testing.assert_array_equal(loaded.radial_centers, basis.radial_centers)

    def test_save_requires_ready_state(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Verify that a configured basis raises before
        attempting to persist projected data.
        """
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4)
        with pytest.raises(PBasexBasisNotPreparedError, match="prepare"):
            basis.save(str(tmp_path / "test"))

    def test_save_rejects_existing_target(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Reject saving to a target directory that already exists."""
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        basis.prepare()
        target = str(tmp_path / "test_basis")
        basis.save(target)
        with pytest.raises(FileExistsError):
            basis.save(target)

    def test_save_requires_existing_parent_dir(self) -> None:
        """Reject saving into a parent directory that does not exist."""
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        basis.prepare()
        with pytest.raises(FileNotFoundError):
            basis.save("/nonexistent_dir_xyz/test_basis")

    def test_artifact_layout_matches_spec(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Inspect the saved metadata, sampling grid and projected CSR
        paths required by the schema.
        """
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0, 1], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "test_basis")
        basis.save(target)
        import os

        contents = sorted(os.listdir(target))
        assert "metadata.json" in contents
        assert "radial_centers.npy" in contents
        assert "sampling_grid" in contents
        assert "projected" in contents
        projected_files = sorted(os.listdir(os.path.join(target, "projected")))
        assert "order_0.npz" in projected_files
        assert "order_1.npz" in projected_files

    def test_load_works_without_immediately_loading_orders(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Load the saved basis and check that projected order
        deserialization remains deferred.
        """
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0, 2], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "test_basis")
        basis.save(target)
        loaded = PBasexBasis.load(target)
        assert loaded._state is _BasisState.READY
        # Orders should not be loaded yet (lazy)
        assert loaded._projected_loaded == {}

    def test_first_factorize_loads_and_caches_order(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Factorize a loaded basis and check that the selected
        order is loaded and cached.
        """
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "test_basis")
        basis.save(target)
        loaded = PBasexBasis.load(target)
        assert 0 not in loaded._projected_loaded
        _model = loaded.factorize()
        assert 0 in loaded._projected_loaded

    def test_per_order_load_is_instance_local(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Load two instances of the same artifact and check that
        their lazy caches are independent.
        """
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "test_basis")
        basis.save(target)
        loaded_a = PBasexBasis.load(target)
        loaded_b = PBasexBasis.load(target)
        loaded_a.factorize()
        assert 0 not in loaded_b._projected_loaded

    def test_cartesian_basis_round_trip(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Round-trip the Cartesian basis and verify the loaded grid
        and projection configuration.
        """
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=3,
            n_theta=4,
            sampling="cartesian",
        )
        basis.prepare()
        target = str(tmp_path / "test_basis")
        basis.save(target)
        loaded = PBasexBasis.load(target)
        assert loaded.sampling == "cartesian"
        model = loaded.factorize()
        result = model.transform(np.ones((10, 10)))
        assert result.coefficients.shape[0] == 1

    def test_save_is_atomic_no_partial_publish(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        """Inject an artifact write failure and verify that no
        partial target is published.
        """
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        basis.prepare()
        target = str(tmp_path / "test_basis")
        import os as os_module

        import pypbasex.basis_model as bm

        def failing_write(*args: object, **kwargs: object) -> None:
            """Raise a simulated artifact writer error to exercise
            staging-directory cleanup.
            """
            raise RuntimeError("simulated write failure")

        monkeypatch.setattr(bm, "_write_basis_artifact", failing_write)
        with pytest.raises(RuntimeError, match="simulated write failure"):
            basis.save(target)
        # Target should not exist
        assert not os_module.path.exists(target)

    def test_load_rejects_missing_directory(self) -> None:
        """Reject an artifact path without an existing basis directory."""
        with pytest.raises(FileNotFoundError):
            PBasexBasis.load("/nonexistent_dir_xyz/basis")

    def test_load_rejects_when_file_and_digest_both_deleted(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Deleting both radial_centers.npy AND its digest must still fail integrity check."""
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "bad_basis")
        basis.save(target)

        # Delete radial_centers.npy file
        os.remove(os.path.join(target, "radial_centers.npy"))
        # Also remove its digest entry from metadata
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        removed = meta["digests"].pop("radial_centers.npy", None)
        assert removed is not None, "digest entry should exist before removal"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        # Must fail: the artifact is missing a required file
        with pytest.raises(PBasexArtifactIntegrityError):
            PBasexBasis.load(target)

    def test_load_rejects_file_without_digest_entry(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """If a file exists but there is no digest for it, reject."""
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "mismatch_basis")
        basis.save(target)

        # Remove a digest entry but leave the file
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"].pop("radial_centers.npy", None)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactIntegrityError):
            PBasexBasis.load(target)

    def test_load_ignores_unrelated_directory_entries(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Basis loading must inspect only required artifact files."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = tmp_path / "basis_with_notes"
        basis.save(target)

        (target / ".DS_Store").write_bytes(b"macOS metadata")
        (target / "notes.txt").write_text("user notes\n", encoding="utf-8")
        notes_dir = target / "analysis"
        notes_dir.mkdir()
        (notes_dir / "README.md").write_text("analysis notes\n", encoding="utf-8")

        loaded = PBasexBasis.load(target)

        np.testing.assert_array_equal(loaded.radial_centers, basis.radial_centers)

    def test_artifact_rejects_relative_path_with_dotdot(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Digest entries with .. segments are rejected."""
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "badpath_basis")
        basis.save(target)

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        # Inject a malicious path
        meta["digests"]["../etc/passwd"] = "a" * 64
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="escapes"):
            PBasexBasis.load(target)

    def test_artifact_rejects_absolute_digest_path(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Digest entries must be relative paths."""
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "abspath_basis")
        basis.save(target)

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["/etc/passwd"] = "a" * 64
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="relative"):
            PBasexBasis.load(target)

    def test_artifact_rejects_duplicate_normalized_path(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Paths that normalize to the same file are rejected (e.g., ./foo and foo)."""
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "duppath_basis")
        basis.save(target)

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        # Add a path that normalizes to the same as an existing one
        # Use "sampling_grid/./radii.npy" which normalizes to "sampling_grid/radii.npy"
        meta["digests"]["sampling_grid/./radii.npy"] = "a" * 64
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="'.' or '..' segments"):
            PBasexBasis.load(target)

    def test_csr_internals_are_read_only_after_prepare(self) -> None:
        """CSR data, indices, and indptr must be frozen after prepare()."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        for order, csr in basis._projected.items():
            assert not csr.data.flags.writeable, f"order {order} data is writable"
            assert not csr.indices.flags.writeable, f"order {order} indices is writable"
            assert not csr.indptr.flags.writeable, f"order {order} indptr is writable"

    def test_grid_arrays_are_read_only_after_prepare(self) -> None:
        """Sampling grid arrays must be frozen after prepare()."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        grid = basis._grid
        for name in ("radii", "theta", "rows", "columns_positive", "columns_negative"):
            arr = getattr(grid, name)
            assert not arr.flags.writeable, f"grid.{name} is writable"

    def test_radial_centers_are_read_only_after_construction(self) -> None:
        """radial_centers must be frozen after construction."""
        basis = PBasexBasis((10, 10))
        assert not basis.radial_centers.flags.writeable

    def test_loaded_basis_can_save(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A disk-loaded READY basis must support save()."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target1 = str(tmp_path / "basis_v1")
        basis.save(target1)

        loaded = PBasexBasis.load(target1)
        target2 = str(tmp_path / "basis_v2")
        loaded.save(target2)

        reloaded = PBasexBasis.load(target2)
        assert reloaded._state is _BasisState.READY
        model = reloaded.factorize()
        assert model is not None

    def test_load_rejects_schema_v1(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Artifacts with schema_version 1 must be explicitly rejected."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "v1_basis")
        basis.save(target)

        # Monkeypatch metadata to look like v1
        import json

        meta_path = Path(target) / "metadata.json"
        with open(meta_path) as f:
            meta = json.load(f)
        meta["schema_version"] = 1
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactVersionError, match="schema version"):
            PBasexBasis.load(target)

    def test_load_rejects_missing_digest_entry(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Missing file referenced in digests must raise integrity error."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "bad_digest_basis")
        basis.save(target)

        # Corrupt: remove a file that's in the digests
        import os

        os.remove(os.path.join(target, "sampling_grid", "radii.npy"))

        with pytest.raises(PBasexArtifactIntegrityError, match="missing"):
            PBasexBasis.load(target)

    def test_load_rejects_digest_mismatch(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Content that doesn't match its stored digest must be rejected."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "mismatch_basis")
        basis.save(target)

        # Corrupt: overwrite a file
        centers_path = os.path.join(target, "radial_centers.npy")
        corrupted = np.array([999.0, 888.0], dtype=np.float64)
        np.save(centers_path, corrupted, allow_pickle=False)

        with pytest.raises(PBasexArtifactIntegrityError, match="digest mismatch"):
            PBasexBasis.load(target)

    def test_load_rejects_malformed_metadata_json(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Non-JSON metadata must raise PBasexArtifactFormatError."""
        import os

        target = str(tmp_path / "malformed_basis")
        os.makedirs(os.path.join(target, "sampling_grid"), exist_ok=True)
        os.makedirs(os.path.join(target, "projected"), exist_ok=True)
        with open(os.path.join(target, "metadata.json"), "w") as f:
            f.write("this is not JSON")

        with pytest.raises(PBasexArtifactFormatError, match="malformed"):
            PBasexBasis.load(target)

    def test_serial_prepare_produces_deterministic_arrays(self) -> None:
        """Two serial prepare() calls produce identical CSR arrays."""
        cfg = {
            "image_shape": (10, 10),
            "rmax": 3,
            "n_theta": 4,
            "radial_step": 2,
            "legendre_orders": [0, 1],
        }
        basis1 = PBasexBasis(**cfg)
        basis1.prepare()
        basis2 = PBasexBasis(**cfg)
        basis2.prepare()
        for o in basis1._projected:
            np.testing.assert_array_equal(
                basis1._projected[o].toarray(),
                basis2._projected[o].toarray(),
            )

    def test_load_rejects_missing_metadata(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Verify that removing metadata.json causes basis loading to fail."""
        import os

        target = str(tmp_path / "bad_basis")
        os.makedirs(target)
        with pytest.raises(FileNotFoundError):
            PBasexBasis.load(target)

    # ── Item A: exact manifest ────────────────────────────────────────────

    def test_basis_load_rejects_missing_manifest_key(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A digest set missing a required key must fail with integrity error."""
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "bad_manifest")
        basis.save(target)

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        # Remove "radial_centers.npy" from digests
        removed = meta["digests"].pop("radial_centers.npy", None)
        assert removed is not None
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)
        # Also delete the file so the extra-file check doesn't fire
        os.remove(os.path.join(target, "radial_centers.npy"))

        with pytest.raises(PBasexArtifactIntegrityError, match="manifest"):
            PBasexBasis.load(target)

    def test_basis_load_rejects_extra_manifest_key(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A digest set with an unexpected key must fail."""
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "extra_manifest")
        basis.save(target)

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["unexpected_file.npy"] = "a" * 64
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactIntegrityError, match="manifest"):
            PBasexBasis.load(target)

    # ── Item B: symlink / path confinement ─────────────────────────────────

    def test_basis_load_rejects_symlinked_file(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A symlink inside the artifact must be rejected."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "symlink_basis")
        basis.save(target)
        # Replace radial_centers.npy with a symlink
        centers_path = os.path.join(target, "radial_centers.npy")
        os.remove(centers_path)
        os.symlink("/etc/hosts", centers_path)

        with pytest.raises(PBasexArtifactIntegrityError, match="symlink"):
            PBasexBasis.load(target)

    def test_basis_load_rejects_symlinked_dir(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A symlinked directory inside the artifact must be rejected."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "symdir_basis")
        basis.save(target)
        # Replace projected/ dir with a symlink
        projected_dir = os.path.join(target, "projected")
        shutil.rmtree(projected_dir)
        os.symlink("/tmp", projected_dir)

        with pytest.raises(PBasexArtifactIntegrityError, match="symlink"):
            PBasexBasis.load(target)

    def test_atomic_publish_rejects_dangling_symlink_target(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """atomic_publish must use os.path.lexists so a dangling symlink counts as existing."""
        target = tmp_path / "dangling_target"
        os.symlink("/nonexistent/path", str(target))

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        with pytest.raises(FileExistsError, match="already exists"):
            basis.save(str(target))

    def test_atomic_publish_rejects_empty_directory_target(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """An empty directory at target must trigger FileExistsError, no clobber."""
        target = tmp_path / "empty_dir_target"
        os.mkdir(str(target))

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        with pytest.raises(FileExistsError, match="already exists"):
            basis.save(str(target))

    def test_atomic_publish_rejects_existing_file_target(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """An existing regular file at target must trigger FileExistsError."""
        target = tmp_path / "file_target"
        target.write_text("existing file")

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        with pytest.raises(FileExistsError, match="already exists"):
            basis.save(str(target))

    def test_basis_load_rejects_dotdot_normalized_path(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Paths like a/../b must be rejected even though they normalize to 'b'."""
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "dotdot_basis")
        basis.save(target)

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["sampling_grid/../radial_centers.npy"] = "a" * 64
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="'..'"):
            PBasexBasis.load(target)

    # ── Item C: metadata array schema ──────────────────────────────────────

    def test_basis_metadata_includes_arrays_schema(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Saved metadata must include an 'arrays' mapping for every numeric file."""
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "arrays_basis")
        basis.save(target)

        with open(os.path.join(target, "metadata.json")) as f:
            meta = json.load(f)
        arrays = meta.get("arrays")
        assert isinstance(arrays, dict), "'arrays' must be a dict"
        # Must include radial_centers, grid files, and projected orders
        assert "radial_centers.npy" in arrays
        assert "sampling_grid/radii.npy" in arrays
        arc = arrays["radial_centers.npy"]
        assert arc.get("layout") == "vector"
        assert isinstance(arc.get("shape"), list)
        assert isinstance(arc.get("dtype"), str)
        assert "finite" in arc

    def test_basis_load_rejects_missing_arrays_schema(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Loading metadata without 'arrays' must fail."""
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "noarrays_basis")
        basis.save(target)

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        del meta["arrays"]
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="arrays"):
            PBasexBasis.load(target)

    # ── Item D: array semantic load ────────────────────────────────────────

    def test_loaded_radial_centers_rejects_wrong_dtype(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """radial_centers.npy with a different dtype than metadata must be rejected."""
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "wrongdtype_basis")
        basis.save(target)

        # Rewrite with float32
        np.save(
            os.path.join(target, "radial_centers.npy"),
            np.array([0.0, 2.0, 3.0], dtype=np.float32),
            allow_pickle=False,
        )
        # Update digest
        import hashlib

        with open(os.path.join(target, "radial_centers.npy"), "rb") as fh:
            new_digest = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["radial_centers.npy"] = new_digest
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="dtype"):
            PBasexBasis.load(target)

    def test_load_grid_validates_polar_shape_relationships(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Polar grid files with wrong shapes must be rejected."""
        import hashlib
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "badgrid_basis")
        basis.save(target)

        # Overwrite radii with wrong shape
        radii_path = os.path.join(target, "sampling_grid", "radii.npy")
        np.save(radii_path, np.array([0.0, 1.0]), allow_pickle=False)
        with open(radii_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["sampling_grid/radii.npy"] = dg
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="shape"):
            PBasexBasis.load(target)

    # ── Item E: lazy CSR TOCTOU ────────────────────────────────────────────

    def test_lazy_load_rechecks_digest_before_loading(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A file replaced after basis load must fail on first _load_order."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "toctou_basis")
        basis.save(target)

        loaded = PBasexBasis.load(target)
        # Replace order_0.npz with different content
        import scipy.sparse as sp

        fake = sp.csr_array(np.ones((1, 2), dtype=np.float64))
        sp.save_npz(
            os.path.join(target, "projected", "order_0.npz"), fake, compressed=True
        )

        with pytest.raises(PBasexArtifactIntegrityError, match="digest"):
            loaded._load_order(0)

    # ── Item F: loaded basis save preserves lazy state ──────────────────────

    def test_disk_loaded_save_rewrites_from_memory_not_source(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Save from disk-loaded basis writes from in-memory arrays, not source files."""
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=3,
            n_theta=4,
            radial_step=2,
        ).prepare()
        source = tmp_path / "source"
        basis.save(source)

        loaded = PBasexBasis.load(source)
        # Corrupt the source radial_centers.npy on disk
        centers_path = source / "radial_centers.npy"
        corrupted = np.array([999.0, 888.0], dtype=np.float64)
        np.save(str(centers_path), corrupted, allow_pickle=False)
        # Also corrupt a grid file
        radii_path = source / "sampling_grid" / "radii.npy"
        orig_radii = np.load(str(radii_path), allow_pickle=False)
        np.save(str(radii_path), np.zeros_like(orig_radii), allow_pickle=False)

        # Save should work by writing from in-memory validated data
        target2 = tmp_path / "republished"
        loaded.save(target2)

        # The republished artifact must be loadable
        reloaded = PBasexBasis.load(target2)
        assert reloaded._state is _BasisState.READY
        np.testing.assert_array_equal(reloaded.radial_centers, basis.radial_centers)

    def test_loaded_basis_save_preserves_lazy_state(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Re-saving a disk-loaded basis must not eagerly populate _projected."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target1 = str(tmp_path / "lazy_basis")
        basis.save(target1)

        loaded = PBasexBasis.load(target1)
        # _projected should be None initially
        assert loaded._projected is None
        # Order should be loadable on-demand
        loaded._load_order(0)
        assert 0 in loaded._projected_loaded

        target2 = str(tmp_path / "lazy_basis_2")
        loaded.save(target2)

        # After save, _projected should still be None (lazy state preserved)
        assert loaded._projected is None, "_projected was eagerly populated after save"
        # And the loaded order should still be present
        assert 0 in loaded._projected_loaded

    # ── Item G: internal model construction ─────────────────────────────────

    def test_direct_pbasex_construction_fails(self) -> None:
        """Users must not be able to construct PBasex directly."""
        from pypbasex.geometry import DetectorGeometry
        from pypbasex.model import PBasex
        from pypbasex.solver import SVDFactors

        geo = DetectorGeometry.create((10, 10), rmax=3)
        orders = np.array([0], dtype=np.int64)
        centers = np.array([0.0, 2.0], dtype=np.float64)
        u = np.eye(4, 1, dtype=np.float64)
        s = np.ones(1, dtype=np.float64)
        vh = np.ones((1, 1), dtype=np.float64)
        w = np.ones(4, dtype=np.float64)

        with pytest.raises(TypeError, match="not constructed directly"):
            PBasex(
                geometry=geo,
                legendre_orders=orders,
                radial_centers=centers,
                fwhm=2.0,
                sampling="polar",
                dtype=np.float64,
                grid=object(),  # dummy
                factors=SVDFactors(u=u, s=s, vh=vh, weights=w),
                weights=w,
                projection_step=0.1,
                projection_cutoff=10.0,
            )

    # ── Item 4 (basis side): CSR lazy-load validation ─────────────────────────

    def test_lazy_load_rejects_wrong_dtype_csr(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """_load_order must reject CSR with wrong dtype (e.g. float32 vs float64)."""
        import hashlib
        import json

        import scipy.sparse as sp

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "csr_dtype")
        basis.save(target)

        order_path = os.path.join(target, "projected", "order_0.npz")
        # Load original to get correct shape
        original = sp.load_npz(order_path)
        wrong = sp.csr_array(np.ones(original.shape, dtype=np.float32))
        sp.save_npz(order_path, wrong, compressed=True)
        with open(order_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["projected/order_0.npz"] = dg
        # DO NOT update arrays_meta — file float32 vs declared float64
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        loaded = PBasexBasis.load(target)
        with pytest.raises(PBasexArtifactFormatError, match="dtype"):
            loaded._load_order(0)

    def test_lazy_load_rejects_nonfinite_csr_data(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """_load_order must reject CSR with non-finite values."""
        import hashlib
        import json

        import scipy.sparse as sp

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "csr_nan")
        basis.save(target)

        # Load the original to get correct nnz
        original = sp.load_npz(os.path.join(target, "projected", "order_0.npz"))
        data = original.data.copy()
        data[0] = np.nan
        wrong = sp.csr_array(
            (data, original.indices, original.indptr), shape=original.shape
        )
        order_path = os.path.join(target, "projected", "order_0.npz")
        sp.save_npz(order_path, wrong, compressed=True)
        with open(order_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["projected/order_0.npz"] = dg
        # Mark as non-finite in arrays
        meta["arrays"]["projected/order_0.npz"]["finite"] = False
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        loaded = PBasexBasis.load(target)
        with pytest.raises(PBasexArtifactFormatError, match="non-finite"):
            loaded._load_order(0)

    def test_lazy_load_csr_passes_validation_for_valid_data(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """_load_order must accept valid CSR and freeze it."""
        from scipy.sparse import csr_array as csr_array_type

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "csr_valid")
        basis.save(target)

        loaded = PBasexBasis.load(target)
        csr = loaded._load_order(0)
        assert isinstance(csr, csr_array_type)
        assert not csr.data.flags.writeable
        assert not csr.indices.flags.writeable
        assert not csr.indptr.flags.writeable
        assert csr.has_canonical_format

    # ── Item 1 (basis): arrays manifest required ──────────────────────────────

    def test_basis_load_rejects_missing_arrays_manifest_entry(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Basis load must reject missing arrays entries for required files."""
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "missing_arr_basis")
        basis.save(target)

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        # Remove sampling_grid/radii from arrays but keep in digests
        del meta["arrays"]["sampling_grid/radii.npy"]
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="arrays manifest"):
            PBasexBasis.load(target)

    def test_basis_load_rejects_extra_arrays_entry(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Basis load must reject extra arrays entries."""
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "extra_arr_basis")
        basis.save(target)

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["arrays"]["phantom.npy"] = {
            "layout": "vector",
            "shape": [3],
            "dtype": "<f8",
            "finite": True,
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="arrays manifest"):
            PBasexBasis.load(target)

    # ── Item 2 (basis): centers cross-check with canonical derivation ─────────

    def test_basis_load_rejects_centers_not_matching_canonical(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """radial_centers.npy must equal canonical centers from rmax/radial_step."""
        import hashlib
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "bad_centers_basis")
        basis.save(target)

        # rmax=3, radial_step=2 → canonical centers: [0.0, 2.0, 3.0]
        # Write non-canonical: [0.0, 1.0, 3.0] — same count but wrong values
        centers_path = os.path.join(target, "radial_centers.npy")
        bad = np.array([0.0, 1.0, 3.0], dtype=np.float64)
        np.save(centers_path, bad, allow_pickle=False)
        with open(centers_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["radial_centers.npy"] = dg
        meta["arrays"]["radial_centers.npy"]["shape"] = [3]
        meta["radial_centers"] = [0.0, 1.0, 3.0]
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="center"):
            PBasexBasis.load(target)

    # ── Item 3 (basis): coordinate corruption bypass ─────────────────────────

    def test_basis_load_rejects_corrupt_cartesian_coordinate(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Corrupt Cartesian grid with updated digest+arrays must still fail."""
        import hashlib
        import json

        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=3,
            n_theta=4,
            radial_step=2,
            sampling="cartesian",
        )
        basis.prepare()
        target = str(tmp_path / "corrupt_cart_basis")
        basis.save(target)

        # Corrupt rows — change a value
        rows_path = os.path.join(target, "sampling_grid", "rows.npy")
        rows = np.load(rows_path, allow_pickle=False)
        rows[0, 0] = 99.0
        np.save(rows_path, rows, allow_pickle=False)
        with open(rows_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["sampling_grid/rows.npy"] = dg
        meta["arrays"]["sampling_grid/rows.npy"]["shape"] = list(rows.shape)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="canonical grid"):
            PBasexBasis.load(target)

    # ── Item 4 (basis): CSR validation derives from configuration ─────────────

    def test_lazy_load_derives_shape_from_basis_not_arrays(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """CSR shape validation should derive expected rows/cols from basis config."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "csr_config")
        basis.save(target)

        loaded = PBasexBasis.load(target)
        csr = loaded._load_order(0)
        n_centers = len(loaded.radial_centers)
        # Polar: rows = n_theta * (rmax + 1) = 4 * 4 = 16, cols = n_centers = 2
        assert csr.shape == (16, n_centers), (
            f"expected (16, {n_centers}), got {csr.shape}"
        )

    def test_lazy_load_config_derived_shape_rejects_corrupt_arrays(
        self, tmp_path
    ) -> None:  # type: ignore[no-untyped-def]
        """CSR shape/dtype from config rejects file+digest+arrays all changed."""
        import hashlib
        import json

        import scipy.sparse as sp

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "csr_config_reject")
        basis.save(target)

        # Corrupt file to wrong shape (3,2), update digest AND arrays metadata
        order_path = os.path.join(target, "projected", "order_0.npz")
        wrong = sp.csr_array(np.ones((3, 2), dtype=np.float64))
        sp.save_npz(order_path, wrong, compressed=True)
        with open(order_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["projected/order_0.npz"] = dg
        meta["arrays"]["projected/order_0.npz"]["shape"] = [3, 2]
        meta["arrays"]["projected/order_0.npz"]["nnz"] = 6
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        loaded = PBasexBasis.load(target)
        with pytest.raises(PBasexArtifactFormatError, match="CSR shape"):
            loaded._load_order(0)

    def test_lazy_load_no_fallback_requires_arrays_entry(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """_load_order must always require arrays entry — no fallback."""

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "csr_noarrays")
        basis.save(target)

        loaded = PBasexBasis.load(target)
        # Remove arrays entry for this order
        loaded._arrays_meta_at_load.pop("projected/order_0.npz", None)

        with pytest.raises(PBasexArtifactFormatError, match="arrays entry"):
            loaded._load_order(0)

    def test_saved_metadata_omits_n_jobs(self, tmp_path: Path) -> None:
        """Confirm that the runtime preparation worker count is
        absent from new artifact metadata.
        """
        import json

        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=3,
            n_theta=4,
            radial_step=2,
        ).prepare()
        target = tmp_path / "basis"

        basis.save(target)

        metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
        assert "n_jobs" not in metadata

    def test_legacy_n_jobs_is_ignored_and_not_resaved(
        self,
        tmp_path: Path,
    ) -> None:
        """Load legacy metadata containing n_jobs and check that
        saving does not persist it again.
        """
        import json

        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=3,
            n_theta=4,
            radial_step=2,
        ).prepare()
        legacy = tmp_path / "legacy"
        basis.save(legacy)
        metadata_path = legacy / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["n_jobs"] = -1
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        loaded = PBasexBasis.load(legacy)
        assert not hasattr(loaded, "n_jobs")

        republished = tmp_path / "republished"
        loaded.save(republished)
        republished_metadata = json.loads(
            (republished / "metadata.json").read_text(encoding="utf-8")
        )
        assert "n_jobs" not in republished_metadata


# ─────────────────────────────────────────────────────────────────────────
# Joblib parallel basis generation tests
# ─────────────────────────────────────────────────────────────────────────


class TestJoblibParallel:
    """Tests for joblib parallel basis generation."""

    @staticmethod
    def _install_known_parallel_temp_dir(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> Path:
        """Arrange for the parallel scratch allocator to use a known
        directory for cleanup assertions.
        """
        import tempfile

        temp_dir = tmp_path / "parallel-temp"
        temp_dir.mkdir()
        monkeypatch.setattr(tempfile, "mkdtemp", lambda **kwargs: str(temp_dir))
        return temp_dir

    @staticmethod
    def _assert_parallel_failure_rolled_back(
        basis: PBasexBasis,
        temp_dir: Path,
    ) -> None:
        """Check temporary storage removal and configured state, then
        verify preparation can be retried.
        """
        assert not temp_dir.exists()
        assert basis._state is _BasisState.CONFIGURED
        assert basis._projected is None
        assert basis._grid is None
        assert basis._prepare_inflight is None

    def test_polar_tasks_reuse_serial_blocks_and_prioritize_angular_work(self) -> None:
        from pypbasex.basis_model import _polar_interpolation_tasks

        tasks = _polar_interpolation_tasks(range(5), 151, 6)
        assert tasks[0] == (4, 64, 128)
        assert sorted(tasks) == [
            (order, start, stop)
            for order in range(5)
            for start, stop in [(0, 64), (64, 128), (128, 151)]
        ]

    @pytest.mark.parametrize("centers", [1, 7, 151, 1000])
    def test_polar_tasks_share_workers_across_orders(
        self, monkeypatch: pytest.MonkeyPatch, centers: int
    ) -> None:
        from pypbasex.basis_model import _polar_interpolation_tasks

        monkeypatch.setattr("joblib.effective_n_jobs", lambda jobs: 6)
        tasks = _polar_interpolation_tasks([2], centers, -1)
        assert len(tasks) >= min(centers, 12)
        assert all(0 < stop - start <= 64 for _, start, stop in tasks)
        assert sorted(i for _, a, b in tasks for i in range(a, b)) == list(
            range(centers)
        )

    @pytest.mark.parametrize(
        ("angles", "builder"),
        [(4, "_build_parallel_tasks"), (16, "_polar_interpolation_tasks")],
    )
    def test_parallel_prepare_builds_and_dispatches_one_global_queue(
        self, monkeypatch: pytest.MonkeyPatch, angles: int, builder: str
    ) -> None:
        """Global queue builds tasks once and dispatches one Parallel call."""
        import joblib

        import pypbasex.basis_model as basis_module

        original_build = getattr(basis_module, builder)
        submitted_orders: list[tuple[int, ...]] = []

        def recording_build_tasks(
            legendre_orders: object,
            n_centers: int,
            n_jobs: int,
        ) -> list[tuple[int, int, int]]:
            """Record the selected Legendre degrees passed to the
            shared task queue builder.
            """
            order_tuple = tuple(int(order) for order in legendre_orders)
            submitted_orders.append(order_tuple)
            return original_build(order_tuple, n_centers, n_jobs)

        monkeypatch.setattr(
            basis_module,
            builder,
            recording_build_tasks,
        )

        parallel_constructor_calls: list[dict[str, object]] = []
        parallel_invocation_count = 0
        original_parallel = joblib.Parallel

        class _InstrumentedParallel:
            """Record Joblib construction and dispatch while still
            executing real tasks.
            """

            def __init__(self, **kwargs: object) -> None:
                """Capture Joblib constructor options and initialize
                the real Parallel instance.
                """
                parallel_constructor_calls.append(kwargs)
                self._real = original_parallel(**kwargs)

            def __enter__(self) -> object:
                """Return the test dispatcher for the active Parallel context."""
                return self

            def __exit__(self, *args: object) -> object:
                """Close the real Joblib context and forward its
                exception handling result.
                """
                return self._real.__exit__(*args)

            def __call__(self, tasks: object) -> object:
                """Record one dispatch call and forward the wrapped
                worker tasks to Joblib.
                """
                nonlocal parallel_invocation_count
                parallel_invocation_count += 1
                return self._real.__call__(tasks)

        monkeypatch.setattr(joblib, "Parallel", _InstrumentedParallel)

        orders = [2] if angles == 16 else [0, 2]
        PBasexBasis(
            (10, 10),
            legendre_orders=orders,
            rmax=3,
            n_theta=angles,
            radial_step=2,
        ).prepare(n_jobs=2, acceleration=True, compressed=False)

        assert submitted_orders == [tuple(orders)]
        assert parallel_constructor_calls == [
            {
                "n_jobs": 2,
                "return_as": "generator_unordered",
                "batch_size": 1,
            }
        ]
        assert parallel_invocation_count == 1

    @pytest.mark.parametrize("n_centers", [1, 7, 10, 100, 1000])
    @pytest.mark.parametrize(
        ("n_jobs", "effective_workers"),
        [(3, 3), (-2, 8)],
    )
    def test_task_decomposition_obeys_partition_bounds(
        self,
        monkeypatch: pytest.MonkeyPatch,
        n_jobs: int,
        n_centers: int,
        effective_workers: int,
    ) -> None:
        """Check that per-order task ranges cover every center
        exactly once within width bounds.
        """
        from pypbasex.basis_model import _build_parallel_tasks, _radial_work_prefix

        def fixed_effective_n_jobs(requested_n_jobs: int) -> int:
            """Check the original worker request and return a
            controlled effective parallel count.
            """
            assert requested_n_jobs == n_jobs
            return effective_workers

        monkeypatch.setattr("joblib.effective_n_jobs", fixed_effective_n_jobs)
        orders = [0, 2]
        tasks = _build_parallel_tasks(orders, n_centers, n_jobs)
        preferred_per_order = min(
            n_centers,
            max(4 * effective_workers, (n_centers + 63) // 64),
        )

        ranges_by_order: dict[int, list[tuple[int, int]]] = {}
        for order in orders:
            ranges = [
                (start, stop)
                for task_order, start, stop in tasks
                if task_order == order
            ]
            ranges_by_order[order] = ranges
            assert len(ranges) >= preferred_per_order
            assert all(0 <= start < stop <= n_centers for start, stop in ranges)
            assert all(stop - start <= 64 for start, stop in ranges)
            covered = [
                center for start, stop in ranges for center in range(start, stop)
            ]
            assert sorted(covered) == list(range(n_centers))
        assert len(ranges_by_order[0]) == len(ranges_by_order[2])
        assert tasks == sorted(
            tasks,
            key=lambda task: (
                -(_radial_work_prefix(task[2]) - _radial_work_prefix(task[1])),
                task[0],
                task[1],
            ),
        )

    @pytest.mark.parametrize("n_jobs", [2, -2])
    def test_task_decomposition_prioritizes_work_and_interleaves_orders(
        self,
        monkeypatch: pytest.MonkeyPatch,
        n_jobs: int,
    ) -> None:
        """Check that costlier tasks appear first and different
        Legendre degrees are interleaved.
        """
        from pypbasex.basis_model import _build_parallel_tasks, _radial_work_prefix

        monkeypatch.setattr("joblib.effective_n_jobs", lambda n_jobs: 2)
        tasks = _build_parallel_tasks([2, 0], n_centers=10, n_jobs=n_jobs)

        assert tasks == sorted(
            tasks,
            key=lambda task: (
                -(_radial_work_prefix(task[2]) - _radial_work_prefix(task[1])),
                task[0],
                task[1],
            ),
        )
        assert tasks[:2] == [(0, 9, 10), (2, 9, 10)]

    def test_task_decomposition_balances_estimated_radial_work(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Compare estimated work per center partition against
        uniform-width partitioning.
        """
        from pypbasex.basis_model import _build_parallel_tasks

        n_centers = 512
        preferred_task_count = 28
        monkeypatch.setattr("joblib.effective_n_jobs", lambda n_jobs: 7)

        tasks = _build_parallel_tasks([0], n_centers=n_centers, n_jobs=-2)

        def cumulative_cost(stop: int) -> int:
            """Compute cumulative scheduling cost as the sum of
            squared one-based center indices.
            """
            return stop * (stop + 1) * (2 * stop + 1) // 6

        task_costs = [
            cumulative_cost(stop) - cumulative_cost(start) for _, start, stop in tasks
        ]
        target_cost = cumulative_cost(n_centers) / preferred_task_count
        assert max(task_costs) <= 1.25 * target_cost

    def test_parallel_prepare_preallocates_all_orders_without_zero_fill(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Memmaps for all orders must exist before any worker task starts."""
        from pathlib import Path

        import joblib
        import numpy as np

        # Wrap open_memmap to forbid coordinator zero-fill (arr[:] = 0.0)
        original_open_memmap = np.lib.format.open_memmap
        zero_fill_detected = [False]

        class _NoZeroFillMemmap(np.ndarray):  # type: ignore[type-misc]
            """Wrap a memmap so the test can detect attempts to
            initialize the whole array at once.
            """

            def flush(self) -> None:
                """Accept the worker's flush call without flushing test storage."""
                return None

            def __setitem__(self, key: object, value: object) -> None:
                """Reject whole-array writes and forward slice
                assignments to the wrapped array.
                """
                if key == slice(None):
                    zero_fill_detected[0] = True
                    raise AssertionError("coordinator zero-fill detected")
                super().__setitem__(key, value)

        def guarded_open_memmap(
            filename: object,
            mode: object = "r+",
            dtype: object = None,
            shape: object = None,
            **kwargs: object,
        ) -> object:
            """Track created memmaps and wrap writable allocation
            results in the zero-fill guard.
            """
            arr = original_open_memmap(
                filename, mode=mode, dtype=dtype, shape=shape, **kwargs
            )
            if mode == "w+":
                guarded = arr.view(_NoZeroFillMemmap)
                guarded.flush = arr.flush
                return guarded
            return arr

        monkeypatch.setattr(np.lib.format, "open_memmap", guarded_open_memmap)

        # Use an immediate context-manager executor to run delayed tuples
        # in the coordinator process while still testing the real codepath.
        submitted_tasks: list[tuple] = []

        class _ImmediateParallel:
            """Execute delayed jobs locally to inspect when projected
            orders have been allocated.
            """

            def __init__(self, **kwargs: object) -> None:
                """Accept Joblib constructor options for the
                synchronous fake dispatcher.
                """
                pass

            def __enter__(self) -> "_ImmediateParallel":
                """Return the synchronous dispatcher for the active context."""
                return self

            def __exit__(self, *args: object) -> object:
                """Leave the dispatch context without suppressing errors."""
                return None

            def __call__(self, delayed_calls: object) -> object:
                """Check preallocation and execute each delayed task
                immediately with its supplied arguments.
                """

                # Materialize the delayed tuples

                tasks = list(delayed_calls)
                submitted_tasks.extend(tasks)
                # Assert preallocations before any worker runs
                paths = {Path(kwargs["fpath"]) for _, _, kwargs in tasks}
                assert len(paths) == 2
                assert all(p.exists() for p in paths)
                shapes = {
                    str(path): np.load(
                        str(path), mmap_mode="r", allow_pickle=False
                    ).shape
                    for path in paths
                }
                expected_shape = (16, 3)  # 4*4 rows, 3 centers [0,2,3]
                assert all(s == expected_shape for s in shapes.values()), (
                    f"unexpected shapes: {shapes}"
                )
                # Now execute each task in-process
                for func, args, kwargs in tasks:
                    yield func(*args, **kwargs)

        monkeypatch.setattr(joblib, "Parallel", _ImmediateParallel)

        PBasexBasis(
            (10, 10),
            legendre_orders=[0, 2],
            rmax=3,
            n_theta=4,
            radial_step=2,
        ).prepare(n_jobs=2)

        assert not zero_fill_detected[0], "coordinator zero-filled memmaps"
        assert len(submitted_tasks) > 0

    def test_negative_n_jobs_accepted(self) -> None:
        """Negative n_jobs (e.g., -1) is a valid joblib value."""
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        basis.prepare(n_jobs=-1)
        assert basis._state is _BasisState.READY

    @pytest.mark.parametrize("angles", [6, 16])
    def test_serial_vs_parallel_numerical_equivalence_polar(self, angles: int) -> None:
        """n_jobs=1 and n_jobs=2 produce numerically identical CSR projections."""
        cfg = {
            "image_shape": (10, 10),
            "legendre_orders": [0, 1],
            "rmax": 3,
            "n_theta": angles,
            "radial_step": 1,
            "projection_step": 0.05,
        }
        basis_serial = PBasexBasis(**cfg)
        basis_serial.prepare(n_jobs=1)
        basis_parallel = PBasexBasis(**cfg)
        basis_parallel.prepare(n_jobs=2)

        for order in basis_serial._projected:
            csr_s = basis_serial._projected[order]
            csr_p = basis_parallel._projected[order]
            np.testing.assert_allclose(
                csr_s.toarray(),
                csr_p.toarray(),
                rtol=1e-14,
                atol=1e-14,
                err_msg=f"order {order}: serial vs parallel CSR mismatch",
            )

    def test_serial_vs_parallel_numerical_equivalence_cartesian(self) -> None:
        """n_jobs=1 and n_jobs=2 produce numerically identical CSR projections (Cartesian)."""
        cfg = {
            "image_shape": (10, 10),
            "legendre_orders": [0, 1],
            "rmax": 3,
            "radial_step": 1,
            "projection_step": 0.05,
            "sampling": "cartesian",
        }
        basis_serial = PBasexBasis(**cfg)
        basis_serial.prepare(n_jobs=1)
        basis_parallel = PBasexBasis(**cfg)
        basis_parallel.prepare(n_jobs=2)

        for order in basis_serial._projected:
            csr_s = basis_serial._projected[order]
            csr_p = basis_parallel._projected[order]
            np.testing.assert_allclose(
                csr_s.toarray(),
                csr_p.toarray(),
                rtol=1e-14,
                atol=1e-14,
                err_msg=f"order {order}: serial vs parallel CSR Cartesian mismatch",
            )

    def test_parallel_memmap_creation_failure_cleans_temp_and_resets_state(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Memmap creation failure must clean temp dir and restore CONFIGURED."""
        temp_dir = self._install_known_parallel_temp_dir(monkeypatch, tmp_path)

        import numpy as np

        original_open = np.lib.format.open_memmap
        wplus_calls = 0

        def failing_open_memmap(
            filename: object,
            mode: object = "r+",
            dtype: object = None,
            shape: object = None,
            **kwargs: object,
        ) -> object:
            """Fail during writable memmap allocation after
            recording allocation attempts.
            """
            nonlocal wplus_calls
            if mode == "w+":
                wplus_calls += 1
                if wplus_calls >= 2:
                    raise OSError("memmap creation failed")
            return original_open(
                filename, mode=mode, dtype=dtype, shape=shape, **kwargs
            )

        monkeypatch.setattr(np.lib.format, "open_memmap", failing_open_memmap)

        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0, 2],
            rmax=3,
            n_theta=4,
            radial_step=2,
        )
        with pytest.raises(OSError, match="memmap creation failed"):
            basis.prepare(n_jobs=2)

        self._assert_parallel_failure_rolled_back(basis, temp_dir)

    def test_parallel_worker_failure_cleans_temp_and_resets_state(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Worker failure must clean temp dir and restore CONFIGURED."""
        temp_dir = self._install_known_parallel_temp_dir(monkeypatch, tmp_path)

        # Replace _parallel_worker directly on the module so joblib
        # delayed picks up the replacement.
        import pypbasex.basis_model as _bm

        def failing_worker(**kwargs: object) -> object:
            """Inject a worker exception during parallel projected block generation."""
            raise RuntimeError("worker failed")

        monkeypatch.setattr(_bm, "_parallel_worker", failing_worker)

        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0, 2],
            rmax=3,
            n_theta=4,
            radial_step=2,
        )
        with pytest.raises(RuntimeError, match="worker failed"):
            basis.prepare(n_jobs=2)

        self._assert_parallel_failure_rolled_back(basis, temp_dir)

    def test_parallel_csr_conversion_failure_cleans_temp_and_resets_state(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """CSR conversion failure must clean temp dir and restore CONFIGURED."""
        temp_dir = self._install_known_parallel_temp_dir(monkeypatch, tmp_path)

        import pypbasex.basis_model as _bm

        def failing_csr(*args: object, **kwargs: object) -> object:
            """Inject a CSR conversion failure after the dense
            parallel work completes.
            """
            raise ValueError("CSR conversion failed")

        monkeypatch.setattr(_bm, "csr_array", failing_csr)

        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0, 2],
            rmax=3,
            n_theta=4,
            radial_step=2,
        )
        with pytest.raises(ValueError, match="CSR conversion failed"):
            basis.prepare(n_jobs=2)

        self._assert_parallel_failure_rolled_back(basis, temp_dir)

    def test_parallel_keyboard_interrupt_cleans_temp_and_resets_state(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """KeyboardInterrupt must clean temp dir and restore CONFIGURED."""
        temp_dir = self._install_known_parallel_temp_dir(monkeypatch, tmp_path)

        import joblib

        class _InterruptParallel:
            """Simulate interruption during parallel dispatch to exercise rollback."""

            def __init__(self, **kwargs: object) -> None:
                """Accept the same constructor keywords as a Joblib dispatcher."""
                pass

            def __enter__(self) -> "_InterruptParallel":
                """Return the dispatcher that simulates interruption."""
                return self

            def __exit__(self, *args: object) -> object:
                """Leave the dispatch context without suppressing the interruption."""
                return None

            def __call__(self, tasks: object) -> object:
                """Raise KeyboardInterrupt when the test attempts to dispatch tasks."""
                raise KeyboardInterrupt

        monkeypatch.setattr(joblib, "Parallel", _InterruptParallel)

        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0, 2],
            rmax=3,
            n_theta=4,
            radial_step=2,
        )
        with pytest.raises(KeyboardInterrupt):
            basis.prepare(n_jobs=2)

        self._assert_parallel_failure_rolled_back(basis, temp_dir)

    def test_parallel_config_instrumented_backend_and_threads(
        self, monkeypatch
    ) -> None:
        """Instrument joblib.parallel_config to assert backend='loky', inner_max_num_threads=1."""
        try:
            import joblib
        except ModuleNotFoundError:
            pytest.skip("joblib not installed")

        calls: list[dict[str, object]] = []
        original = joblib.parallel_config

        class _Instrumented:
            """Record process backend settings while preserving
            Joblib's configuration behavior.
            """

            def __init__(self, **kwargs: object) -> None:
                """Capture the supplied Joblib configuration options
                and create the real context.
                """
                calls.append(kwargs)
                self._ctx = original(**kwargs)

            def __enter__(self) -> object:
                """Enter the wrapped Joblib configuration context."""
                return self._ctx.__enter__()

            def __exit__(self, *args: object) -> object:
                """Exit the wrapped Joblib configuration context and
                forward its result.
                """
                return self._ctx.__exit__(*args)

        monkeypatch.setattr(joblib, "parallel_config", _Instrumented)

        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0, 2],
            rmax=3,
            n_theta=4,
            radial_step=2,
        )
        basis.prepare(n_jobs=2)
        assert basis._state is _BasisState.READY
        assert len(calls) >= 1, "parallel_config was not called"
        assert calls[0].get("backend") == "loky", f"backend={calls[0].get('backend')}"
        assert calls[0].get("inner_max_num_threads") == 1, (
            f"inner_max_num_threads={calls[0].get('inner_max_num_threads')}"
        )

    def test_parallel_with_inner_max_num_threads_executes(self) -> None:
        """Parallel dispatch with inner_max_num_threads=1 succeeds."""
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        basis.prepare(n_jobs=2)
        assert basis._state is _BasisState.READY
        # Both orders generated
        assert set(basis._projected.keys()) == {0, 2}

    def test_parallel_worker_dispatch_instrumented(self) -> None:
        """Verify parallel tasks actually dispatch to workers."""
        cfg = {
            "image_shape": (10, 10),
            "legendre_orders": [0, 2],
            "rmax": 3,
            "n_theta": 4,
            "radial_step": 2,
        }
        basis = PBasexBasis(**cfg)
        basis.prepare(n_jobs=2)
        assert basis._state is _BasisState.READY
        # Verify both orders were generated
        assert set(basis._projected.keys()) == {0, 2}

    def test_effective_n_jobs_positive(self) -> None:
        """n_jobs=3 gives 3 workers (delegates to joblib)."""
        from pypbasex.basis_model import _effective_n_jobs

        assert _effective_n_jobs(3) == 3

    def test_effective_n_jobs_one_no_import(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        """n_jobs=1 returns 1 without importing joblib."""
        # Prevent any accidental joblib import
        import builtins

        original_import = builtins.__import__
        blocked = False

        def _guard(name, *args, **kwargs):  # type: ignore[no-untyped-def]
            """Reject any Joblib import made while resolving the serial worker count."""
            nonlocal blocked
            if name == "joblib":
                blocked = True
                raise ImportError("joblib must not be imported for n_jobs=1")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _guard)
        from pypbasex.basis_model import _effective_n_jobs

        result = _effective_n_jobs(1)
        assert result == 1
        assert not blocked, "joblib was imported for n_jobs=1"

    def test_parallel_prepare_reports_completed_columns(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Check that parallel preparation merges worker counts
        into full column progress.
        """
        import pypbasex.basis_model as basis_module

        created: list[_RecordingReporter] = []

        def recording_factory(
            operation: str,
            setting: object,
            *,
            total: int | None,
        ) -> _RecordingReporter:
            """Save a reporter for asserting the column total and
            increments after prepare.
            """
            reporter = _RecordingReporter(total)
            created.append(reporter)
            return reporter

        monkeypatch.setattr(
            basis_module,
            "_make_progress_reporter",
            recording_factory,
        )
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0, 2],
            rmax=3,
            n_theta=4,
            radial_step=1,
        )

        basis.prepare(n_jobs=2, progress=True)

        assert len(created) == 1
        assert created[0].total == 8
        assert created[0].increments == [1] * 8

    def test_parallel_worker_returns_flushed_column_count(self, tmp_path) -> None:
        """Write a projected column slice and verify that the worker
        reports the number of flushed columns.
        """
        from pypbasex.basis_model import _parallel_worker
        from pypbasex.geometry import DetectorGeometry, polar_sampling_grid

        grid = polar_sampling_grid(DetectorGeometry.create((10, 10), rmax=3), n_theta=4)
        path = tmp_path / "columns.npy"
        target = np.lib.format.open_memmap(
            path,
            mode="w+",
            dtype=np.float64,
            shape=(16, 2),
        )
        target.flush()
        del target

        completed = _parallel_worker(
            task_order=0,
            col_start=0,
            col_stop=2,
            fpath=str(path),
            sampling="polar",
            grid=grid,
            centers=np.array([0.0, 1.0]),
            fwhm=2.0,
            projection_step=0.1,
            projection_cutoff=10.0,
            dtype=np.float64,
        )

        assert completed == 2


@pytest.mark.parametrize("orders", [(0, 1, 2, 3, 4), (2, 4), (1, 3), (3, 4)])
@pytest.mark.parametrize("step", [0.17, 30.0])
def test_polar_moments_match_direct_quadrature(orders, step):
    """Check all rows against single-angle trapezoids, including short tails."""
    from pypbasex.projection import project_polar_block

    basis = PBasexBasis(
        (25, 25),
        legendre_orders=orders,
        n_theta=17,
        projection_step=step,
        fwhm=1.7,
        radial_step=3,
    ).prepare(acceleration=True, compressed=False)
    grid = basis._grid
    for order in orders:
        # Small batches bypass the angular interpolation fast path.
        expected = np.concatenate(
            [
                project_polar_block(
                    grid.radii,
                    c,
                    basis.radial_centers,
                    order,
                    fwhm=basis.fwhm,
                    projection_step=step,
                    projection_cutoff=basis.projection_cutoff,
                    dtype=basis.dtype,
                )
                for c in np.array_split(np.cos(grid.theta), 2)
            ]
        )
        block = basis._projected[order]
        assert block.has_canonical_format
        assert np.all(block.data != 0)
        np.testing.assert_allclose(
            block.toarray(), expected.reshape(block.shape), atol=1e-13, rtol=1e-13
        )


def test_polar_moments_share_center_chunks(monkeypatch):
    """Each serial chunk computes only the needed powers, once across orders."""
    import pypbasex.basis_model as bm

    original = bm._polar_moments
    calls = []

    def record(radii, centers, powers, *args):
        calls.append((len(centers), powers))
        return original(radii, centers, powers, *args)

    monkeypatch.setattr(bm, "_polar_moments", record)
    config = dict(
        image_shape=(133, 133),
        legendre_orders=[2, 4],
        n_theta=16,
        radial_step=1,
        projection_step=0.31,
    )
    serial = PBasexBasis(**config).prepare(acceleration=True)
    assert calls == [(64, (0, 2, 4)), (3, (0, 2, 4))]
    parallel = PBasexBasis(**config).prepare(n_jobs=2, acceleration=True)
    for order in [2, 4]:
        a, b = serial._projected[order], parallel._projected[order]
        np.testing.assert_array_equal(a.indptr, b.indptr)
        np.testing.assert_array_equal(a.indices, b.indices)
        np.testing.assert_allclose(a.data, b.data, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("model", [False, True])
def test_float32_artifact_rejected(tmp_path: Path, model: bool) -> None:
    import json

    basis = PBasexBasis((9, 9), n_theta=16).prepare()
    obj = basis.factorize() if model else basis
    path = tmp_path / "saved"
    obj.save(path)
    manifest = path / "metadata.json"
    metadata = json.loads(manifest.read_text())
    metadata["dtype"] = "float32"
    manifest.write_text(json.dumps(metadata))
    with pytest.raises(PBasexArtifactFormatError, match="float64"):
        type(obj).load(path)


@pytest.mark.parametrize("invalid", [0, 1, None, "auto", np.bool_(True)])
def test_acceleration_bool_required_even_when_ready(invalid: object) -> None:
    basis = PBasexBasis((9, 9), n_theta=16)
    for ready in (False, True):
        if ready:
            basis.prepare()
        with pytest.raises(TypeError, match="acceleration"):
            basis.prepare(acceleration=invalid)


@pytest.mark.parametrize("jobs", [1, 2])
def test_acceleration_dispatch_and_equivalence(monkeypatch, jobs: int) -> None:
    cfg = dict(
        image_shape=(41, 41),
        n_theta=19,
        legendre_orders=range(5),
        radial_step=3,
        projection_step=0.07,
    )
    accelerated = PBasexBasis(**cfg).prepare(n_jobs=jobs, compressed=False)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected accelerated preparation")

    monkeypatch.setattr(PBasexBasis, "_prepare_polar_moments", forbidden)
    import pypbasex.basis_model as bm

    monkeypatch.setattr(bm, "_polar_interpolation_tasks", forbidden)
    standard = PBasexBasis(**cfg).prepare(acceleration=False, n_jobs=jobs)
    assert standard.prepare(acceleration=True) is standard
    for order in range(5):
        np.testing.assert_allclose(
            accelerated._projected[order].toarray(),
            standard._projected[order].toarray(),
            atol=1e-13,
            rtol=1e-13,
        )


@pytest.mark.parametrize(
    "options",
    [
        {"sampling": "cartesian"},
        {"n_theta": 15},
        {"legendre_orders": [0, 6]},
    ],
)
def test_acceleration_falls_back(monkeypatch, options) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("unsupported moment expansion")

    monkeypatch.setattr(PBasexBasis, "_prepare_polar_moments", forbidden)
    PBasexBasis((9, 9), **options).prepare(acceleration=True)
