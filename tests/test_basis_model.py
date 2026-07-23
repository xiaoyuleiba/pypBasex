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


class TestPBasexBasisPrepare:
    """Tests for prepare() with sparse CSR projection."""

    def test_prepare_polar_returns_self_and_transitions_to_ready(self) -> None:
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        result = basis.prepare()
        assert result is basis
        assert basis._state is _BasisState.READY
        assert basis._projected is not None

    def test_prepare_is_idempotent(self) -> None:
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        first = basis.prepare()
        second = basis.prepare()
        assert first is second
        assert basis._state is _BasisState.READY

    def test_prepare_polar_generates_csr_blocks_per_order(self) -> None:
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

    def test_prepare_preserves_float32(self) -> None:
        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=3,
            n_theta=4,
            dtype=np.float32,
        )
        basis.prepare()
        assert basis._projected[0].dtype == np.float32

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
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        basis.prepare()
        with pytest.raises(AttributeError, match="immutable"):
            basis.sampling = "cartesian"


class TestPBasexBasisFactorize:
    """Tests for factorize() with subset selection."""

    def test_factorize_returns_pbasex(self) -> None:
        from pypbasex.model import PBasex

        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        basis.prepare()
        model = basis.factorize()
        assert isinstance(model, PBasex)
        assert model.sampling == "polar"

    def test_factorize_requires_ready_state(self) -> None:
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4)
        with pytest.raises(PBasexBasisNotPreparedError, match="prepare"):
            basis.factorize()

    def test_factorize_full_orders_produces_valid_model(self) -> None:
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0, 1], rmax=3, n_theta=4, radial_step=1
        )
        basis.prepare()
        model = basis.factorize()
        np.testing.assert_array_equal(model.legendre_orders, [0, 1])
        result = model.transform(np.ones((10, 10)))
        assert result.coefficients.shape == (2, len(basis.radial_centers))

    def test_factorize_subset_orders(self) -> None:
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
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=4, n_theta=6, radial_step=2
        )
        basis.prepare()
        with pytest.raises(ValueError, match="at least one"):
            basis.factorize(fit_radius=(100.0, 200.0))

    def test_multiple_factorize_calls_are_independent(self) -> None:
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
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        model = basis.factorize()
        del basis
        result = model.transform(np.ones((10, 10)))
        assert result.coefficients.shape[0] == 1

    def test_factorize_with_weights(self) -> None:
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


class TestPBasexBasisPersistence:
    """Tests for basis save() and load()."""

    def test_save_and_load_round_trip(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        basis.prepare()
        target = str(tmp_path / "test_basis")
        basis.save(target)
        loaded = PBasexBasis.load(target)
        assert loaded._state is _BasisState.READY
        assert loaded.sampling == basis.sampling
        np.testing.assert_array_equal(loaded.legendre_orders, basis.legendre_orders)
        np.testing.assert_array_equal(loaded.radial_centers, basis.radial_centers)

    def test_save_requires_ready_state(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4)
        with pytest.raises(PBasexBasisNotPreparedError, match="prepare"):
            basis.save(str(tmp_path / "test"))

    def test_save_rejects_existing_target(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        basis.prepare()
        target = str(tmp_path / "test_basis")
        basis.save(target)
        with pytest.raises(FileExistsError):
            basis.save(target)

    def test_save_requires_existing_parent_dir(self) -> None:
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        basis.prepare()
        with pytest.raises(FileNotFoundError):
            basis.save("/nonexistent_dir_xyz/test_basis")

    def test_artifact_layout_matches_spec(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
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
        basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
        basis.prepare()
        target = str(tmp_path / "test_basis")
        import os as os_module

        import pypbasex.basis_model as bm

        def failing_write(*args: object, **kwargs: object) -> None:
            raise RuntimeError("simulated write failure")

        monkeypatch.setattr(bm, "_write_basis_artifact", failing_write)
        with pytest.raises(RuntimeError, match="simulated write failure"):
            basis.save(target)
        # Target should not exist
        assert not os_module.path.exists(target)

    def test_load_rejects_missing_directory(self) -> None:
        with pytest.raises(FileNotFoundError):
            PBasexBasis.load("/nonexistent_dir_xyz/basis")

    def test_load_rejects_missing_metadata(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import os

        target = str(tmp_path / "bad_basis")
        os.makedirs(target)
        with pytest.raises(RuntimeError):
            PBasexBasis.load(target)
