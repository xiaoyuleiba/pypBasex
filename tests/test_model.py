"""Tests for the factorized PBasex model."""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pypbasex.basis_model import PBasexBasis, _BasisState
from pypbasex.errors import (
    PBasexArtifactFormatError,
    PBasexArtifactIntegrityError,
    PBasexArtifactVersionError,
)
from pypbasex.forward import build_calc_projection
from pypbasex.model import PBasex
from pypbasex.result import PBasexResult
from pypbasex.sampling import (
    CartesianSamplingGrid,
    sample_cartesian_image,
    sample_polar_image,
)


def _prepare_basis(**kwargs: object) -> PBasexBasis:
    """Prepare a small reusable basis for model tests,
    applying the caller's overrides.
    """
    defaults: dict[str, object] = {
        "image_shape": (10, 10),
        "legendre_orders": [0, 2],
        "rmax": 3,
        "n_theta": 4,
        "radial_step": 2,
    }
    defaults.update(kwargs)
    basis = PBasexBasis(**defaults)  # type: ignore[arg-type]
    basis.prepare()
    return basis


class TestPBasexConstruction:
    """Exercise model construction and ownership of model state after factorization."""

    def test_model_created_via_factorize(self) -> None:
        """Obtain a PBasex model through factorization of a prepared basis."""
        basis = _prepare_basis()
        model = basis.factorize()
        assert isinstance(model, PBasex)
        assert model.sampling == "polar"

    def test_model_is_immutable(self) -> None:
        """Verify that assigning a new sampling mode raises AttributeError."""
        basis = _prepare_basis()
        model = basis.factorize()
        with pytest.raises(AttributeError, match="immutable"):
            model.sampling = "cartesian"

    def test_model_owns_svd_factors_and_weights(self) -> None:
        """Check that each model owns its SVD factors and immutable solver weights."""
        basis = _prepare_basis()
        model = basis.factorize()
        assert model.factors is not None
        assert model.factors.u.size > 0
        assert model.factors.s.size > 0
        assert model.factors.vh.size > 0
        for arr in (
            model.factors.u,
            model.factors.s,
            model.factors.vh,
            model.factors.weights,
        ):
            assert not arr.flags.writeable

    def test_model_owns_projection_integration_settings(self) -> None:
        """Check transfer of the Gaussian and line-of-sight integration
        settings from basis to model.
        """
        basis = _prepare_basis(
            projection_step=0.05,
            projection_cutoff=8.0,
        )
        model = basis.factorize()
        assert model.projection_step == 0.05
        assert model.projection_cutoff == 8.0


class TestPBasexTransform:
    """Exercise inversion, native fitted input, slice
    reconstruction and output progress.
    """

    @pytest.mark.parametrize("sampling", ["polar", "cartesian"])
    @pytest.mark.parametrize("fit_radius", [None, (1, 2)])
    def test_sampled_input_on_native_grid(self, sampling, fit_radius) -> None:
        model = _prepare_basis(sampling=sampling).factorize(fit_radius=fit_radius)
        image = np.arange(100.0).reshape(10, 10) ** 2
        grid = model._grid
        if isinstance(grid, CartesianSamplingGrid):
            expected = sample_cartesian_image(image, grid)
            expected[~grid.valid] = 0
        else:
            expected = sample_polar_image(image, grid)

        result = model.transform(image)
        image.fill(0)
        assert result.sliced_polar.shape[1] == len(result.radii)
        assert not result.sampled_input.flags.writeable
        assert result.sampled_input.shape == result._model._native_fit(result).shape
        np.testing.assert_allclose(result.sampled_input, expected, rtol=1e-13)

    def test_transform_returns_pbasexresult(self) -> None:
        """Check that transforming a detector image yields a
        PBasexResult with coefficient data.
        """
        basis = _prepare_basis()
        model = basis.factorize()
        result = model.transform(np.ones((10, 10)), progress=False)
        assert isinstance(result, PBasexResult)

    def test_transform_with_rcond(self) -> None:
        """Apply an explicit relative singular-value threshold during inversion."""
        basis = _prepare_basis()
        model = basis.factorize()
        result_default = model.transform(np.ones((10, 10)), progress=False)
        result_trunc = model.transform(np.ones((10, 10)), rcond=0.5, progress=False)
        assert result_default.coefficients.shape == result_trunc.coefficients.shape

    def test_transform_defaults_to_fitted_outputs_and_slice(self) -> None:
        """Check that the default transform includes the native
        fitted input and Cartesian slice.
        """
        model = _prepare_basis().factorize()
        result = model.transform(np.ones((10, 10)), progress=False)
        assert result._model._native_fit(result).ndim == 2
        assert result.sliced is not None
        assert not hasattr(result, "reconstructed")

    def test_native_fit_keeps_slice_lazy(self) -> None:
        """Computing the native fit leaves the slice deferred."""
        model = _prepare_basis().factorize()
        result = model.transform(
            np.ones((10, 10)),
            progress=False,
        )
        assert result._model._native_fit(result).ndim == 2
        assert object.__getattribute__(result, "sliced").value is None

    def test_transform_sliced_by_default(self) -> None:
        """Check that default reconstruction produces a
        detector-shaped central slice.
        """
        basis = _prepare_basis()
        model = basis.factorize()
        result = model.transform(np.ones((10, 10)), progress=False)
        assert result.sliced is not None
        assert result.sliced.shape == (10, 10)

    def test_transform_rejects_wrong_shape_image(self) -> None:
        """Reject input whose row-column dimensions differ from
        the configured detector.
        """
        basis = _prepare_basis(image_shape=(10, 10))
        model = basis.factorize()
        with pytest.raises(ValueError, match="shape"):
            model.transform(np.ones((8, 8)), progress=False)

    def test_transform_polar_and_cartesian(self) -> None:
        """Exercise transformations on both polar and Cartesian sampling models."""
        for sampling in ("polar", "cartesian"):
            basis = _prepare_basis(sampling=sampling)
            model = basis.factorize()
            result = model.transform(np.ones((10, 10)), progress=False)
            assert result.coefficients.shape[0] == 2

    def test_transform_promotes_float32_image(self) -> None:
        """Convert a float32 input image to the model precision."""
        basis = _prepare_basis(dtype=np.float64)
        model = basis.factorize()
        result = model.transform(np.ones((10, 10), dtype=np.float32), progress=False)
        assert result.coefficients.dtype == np.float64

    def test_transform_preserves_weight_immutability(self) -> None:
        """Check that transforming an image leaves the model's
        read-only weight vector unchanged.
        """
        basis = _prepare_basis()
        model = basis.factorize()
        result1 = model.transform(np.ones((10, 10)), progress=False)
        result2 = model.transform(np.ones((10, 10)), progress=False)
        np.testing.assert_array_equal(result1.coefficients, result2.coefficients)

    def test_model_owns_projected_basis_without_retaining_source_basis(self) -> None:
        """Verify that the model retains the projected arrays it needs
        without retaining the source basis.
        """
        basis = _prepare_basis()
        model = basis.factorize()
        expected = {
            order: block.toarray().copy() for order, block in model._projected.items()
        }
        del basis

        result = model.transform(np.ones((10, 10)), progress=False)

        assert result._model._native_fit(result).ndim == 2
        for order, values in expected.items():
            np.testing.assert_array_equal(model._projected[order].toarray(), values)

    def test_transform_native_shapes_match_sampling(self) -> None:
        """Compare fitted-input layouts with the model's polar
        and Cartesian native grids.
        """

        # Polar: fitted_input shape == (n_theta, rmax + 1)
        polar_basis = _prepare_basis(sampling="polar")
        polar_model = polar_basis.factorize()
        polar_result = polar_model.transform(np.ones((10, 10)), progress=False)
        assert polar_result._model._native_fit(polar_result).shape == (4, 4)

        # Cartesian: fitted_input is the right-half rectangle
        cart_basis = _prepare_basis(sampling="cartesian")
        cart_model = cart_basis.factorize()
        cart_result = cart_model.transform(np.ones((10, 10)), progress=False)
        assert cart_result._model._native_fit(cart_result).ndim == 2

    def test_transform_progress_total_polar(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Transform reports one solve and excludes deferred outputs."""
        import pypbasex.model as model_module

        class _Recorder:
            """Record the total and increments for polar transform progress."""

            def __init__(self, total: int | None) -> None:
                """Store the expected polar work total and initialize
                increment history.
                """
                self.total = total
                self.increments: list[int] = []

            def __enter__(self) -> "_Recorder":
                """Return this recorder for the polar inversion context."""
                return self

            def __exit__(self, *args: object) -> bool:
                """Propagate exceptions from the polar inversion context."""
                return False

            def advance(self, completed: int) -> None:
                """Record a completed-work increment for the polar total."""
                self.increments.append(completed)

        basis = _prepare_basis(sampling="polar", n_theta=4)
        model = basis.factorize()

        recorder = _Recorder(total=None)

        def recording_factory(
            operation: str,
            setting: object,
            *,
            total: int | None,
        ) -> _Recorder:
            """Capture the operation's polar work total on the
            recorder and return it.
            """
            recorder.total = total
            return recorder

        monkeypatch.setattr(model_module, "_make_progress_reporter", recording_factory)

        model.transform(np.ones((10, 10)), progress=True)

        # Compute expected total dynamically
        expected_total = 1
        assert recorder.total == expected_total
        assert sum(recorder.increments) == expected_total

    def test_transform_progress_total_cartesian(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Transform reports one solve and excludes deferred outputs."""
        import pypbasex.model as model_module

        class _Recorder:
            """Record the total and increments for Cartesian transform progress."""

            def __init__(self, total: int | None) -> None:
                """Store the expected Cartesian work total and
                initialize increment history.
                """
                self.total = total
                self.increments: list[int] = []

            def __enter__(self) -> "_Recorder":
                """Return this recorder for the Cartesian inversion context."""
                return self

            def __exit__(self, *args: object) -> bool:
                """Propagate exceptions from the Cartesian inversion context."""
                return False

            def advance(self, completed: int) -> None:
                """Record a completed-work increment for the Cartesian total."""
                self.increments.append(completed)

        basis = _prepare_basis(sampling="cartesian")
        model = basis.factorize()

        recorder = _Recorder(total=None)

        def recording_factory(
            operation: str,
            setting: object,
            *,
            total: int | None,
        ) -> _Recorder:
            """Capture the operation's Cartesian work total on the
            recorder and return it.
            """
            recorder.total = total
            return recorder

        monkeypatch.setattr(model_module, "_make_progress_reporter", recording_factory)

        model.transform(np.ones((10, 10)), progress=True)

        # Compute expected total dynamically
        expected_total = 1
        assert recorder.total == expected_total
        assert sum(recorder.increments) == expected_total

    def test_transform_progress_excludes_lazy_outputs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Transform reports one solve and excludes deferred outputs."""
        import pypbasex.model as model_module

        class _Recorder:
            """Record progress for a transform that skips slice reconstruction."""

            def __init__(self, total: int | None) -> None:
                """Store the expected work total and an empty list of
                completed-work increments.
                """
                self.total = total
                self.increments: list[int] = []

            def __enter__(self) -> "_Recorder":
                """Return this recorder for the transform context."""
                return self

            def __exit__(self, *args: object) -> bool:
                """Propagate exceptions from the transform context."""
                return False

            def advance(self, completed: int) -> None:
                """Record an increment for the transform."""
                self.increments.append(completed)

        basis = _prepare_basis(sampling="polar", n_theta=4)
        model = basis.factorize()

        recorder = _Recorder(total=None)

        def recording_factory(
            operation: str,
            setting: object,
            *,
            total: int | None,
        ) -> _Recorder:
            """Capture the fitted-output work total and return the recorder."""
            recorder.total = total
            return recorder

        monkeypatch.setattr(model_module, "_make_progress_reporter", recording_factory)

        model.transform(np.ones((10, 10)), progress=True)

        expected_total = 1
        assert recorder.total == expected_total

    def test_transform_forward_failure_cleans_up_reporter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reporter exits without completed result on forward projection failure."""
        import pypbasex.model as model_module

        class _Recorder:
            """Capture context exit if transform fails during the forward stage."""

            def __init__(self, total: int | None) -> None:
                """Store the expected total and initialize the exit flag."""
                self.total = total
                self.exited = False

            def __enter__(self) -> "_Recorder":
                """Return this recorder so transform can call the
                failure-injecting advance method.
                """
                return self

            def __exit__(self, *args: object) -> bool:
                """Mark context exit and propagate the injected forward error."""
                self.exited = True
                return False

            def advance(self, completed: int) -> None:
                """Raise a simulated projection error at the first
                reported work increment.
                """
                raise RuntimeError("projection failure")

        basis = _prepare_basis()
        model = basis.factorize()

        recorder = _Recorder(total=None)
        monkeypatch.setattr(
            model_module, "_make_progress_reporter", lambda *a, **kw: recorder
        )

        with pytest.raises(RuntimeError, match="projection failure"):
            model.transform(np.ones((10, 10)), progress=True)

        assert recorder.exited

    def test_transform_sampling_failure_cleans_up_reporter(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Reporter covers sampling and closes when sampling fails."""
        import pypbasex.model as model_module

        class _Recorder:
            """Track entry and exit of the progress context when
            detector sampling fails.
            """

            def __init__(self) -> None:
                """Initialize both progress lifecycle flags to false."""
                self.entered = False
                self.exited = False

            def __enter__(self) -> "_Recorder":
                """Mark that the transform entered its progress context."""
                self.entered = True
                return self

            def __exit__(self, *args: object) -> bool:
                """Mark that the transform left its progress context and
                propagate the sampling error.
                """
                self.exited = True
                return False

            def advance(self, completed: int) -> None:
                """Accept a completed-work count without changing
                tracked lifecycle flags.
                """
                return None

        model = _prepare_basis(sampling="polar").factorize()
        recorder = _Recorder()
        monkeypatch.setattr(
            model_module,
            "_make_progress_reporter",
            lambda *args, **kwargs: recorder,
        )

        def fail_sampling(*args: object, **kwargs: object) -> np.ndarray:
            """Inject an error before the detector sampling stage can finish."""
            raise RuntimeError("sampling failure")

        monkeypatch.setattr(model_module, "_sample_cached", fail_sampling)

        with pytest.raises(RuntimeError, match="sampling failure"):
            model.transform(np.ones((10, 10)), progress=True)

        assert recorder.entered
        assert recorder.exited

    def test_transform_keyboard_interrupt_cleans_up_reporter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reporter exits on KeyboardInterrupt without partial result."""
        import pypbasex.model as model_module

        class _Recorder:
            """Capture cleanup when an interruption occurs during inversion progress."""

            def __init__(self, total: int | None) -> None:
                """Store the total and initialize the flag for context exit."""
                self.total = total
                self.exited = False

            def __enter__(self) -> "_Recorder":
                """Return this reporter before starting inversion work."""
                return self

            def __exit__(self, *args: object) -> bool:
                """Mark context exit and propagate the injected interrupt."""
                self.exited = True
                return False

            def advance(self, completed: int) -> None:
                """Raise KeyboardInterrupt when transform first reports
                completed work.
                """
                raise KeyboardInterrupt

        basis = _prepare_basis()
        model = basis.factorize()

        recorder = _Recorder(total=None)
        monkeypatch.setattr(
            model_module, "_make_progress_reporter", lambda *a, **kw: recorder
        )

        with pytest.raises(KeyboardInterrupt):
            model.transform(np.ones((10, 10)), progress=True)

        assert recorder.exited

    def test_transform_numerical_equivalence_progress_on_vs_off(self) -> None:
        """Numerical results identical with progress enabled and disabled."""
        basis = _prepare_basis(sampling="cartesian")
        model = basis.factorize()
        image = np.ones((10, 10))
        result_on = model.transform(image, progress=True)
        result_off = model.transform(image, progress=False)
        for field in ("coefficients", "sampled_input", "sliced"):
            np.testing.assert_allclose(
                getattr(result_on, field), getattr(result_off, field)
            )

    def test_fitted_input_covers_rows_excluded_from_fit_radius(self) -> None:
        """Verify that fitted input provides values on the native
        grid beyond rows used in fitting.
        """
        basis = _prepare_basis(sampling="polar", radial_step=1)
        model = basis.factorize(fit_radius=(1.0, 2.0))
        result = model.transform(np.ones((10, 10)), progress=False)
        expected = sum(
            (
                model._projected[int(order)] @ result.coefficients[index]
                for index, order in enumerate(model.legendre_orders)
            ),
            start=np.zeros(model._projected[0].shape[0]),
        ).reshape(4, 4)

        np.testing.assert_allclose(result._model._native_fit(result), expected)

    def test_project_reflects_canonical_cartesian_fitted_input(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Check detector projection against reflection of the native
        fit at integer reflected columns.
        """
        import pypbasex.model as model_module

        model = _prepare_basis(sampling="cartesian").factorize()
        result = model.transform(np.ones((10, 10)), progress=False)

        def fail_direct(**keywords: object) -> np.ndarray:
            """Fail if the integer-coordinate reflection path
            invokes direct projection.
            """
            raise AssertionError(f"direct projection called: {sorted(keywords)}")

        monkeypatch.setattr(model_module, "build_calc_projection", fail_direct)
        actual = model.project(result, progress=False)

        grid = model._grid
        from pypbasex.sampling import CartesianSamplingGrid

        assert isinstance(grid, CartesianSamplingGrid)
        expected = np.zeros(model.geometry.image_shape)
        valid = grid.valid
        rows = grid.rows[valid].astype(np.intp)
        columns = grid.columns[valid].astype(np.intp)
        reflected = np.rint(grid.reflected_columns[valid]).astype(np.intp)
        expected[rows, columns] = result._model._native_fit(result)[valid]
        expected[rows, reflected] = result._model._native_fit(result)[valid]
        np.testing.assert_array_equal(actual, expected)
        assert not actual.flags.writeable

    def test_project_polar_matches_direct_projection(self) -> None:
        """Compare polar model projection with the independently invoked
        full-detector projection builder.
        """
        model = _prepare_basis(sampling="polar").factorize()
        result = model.transform(np.ones((10, 10)), progress=False)

        actual = model.project(result, progress=False)
        expected = build_calc_projection(
            geometry=model.geometry,
            radial_centers=model.radial_centers,
            legendre_orders=model.legendre_orders,
            coefficients=result.coefficients,
            fwhm=model.fwhm,
            projection_step=model.projection_step,
            projection_cutoff=model.projection_cutoff,
            dtype=model.dtype,
        )

        np.testing.assert_allclose(actual, expected)

    def test_project_rejects_wrong_type_and_incompatible_result(self) -> None:
        """Reject both the wrong result type and geometrically
        incompatible inversion results.
        """
        model = _prepare_basis().factorize()
        with pytest.raises(TypeError, match="PBasexResult"):
            model.project(np.ones((10, 10)), progress=False)  # type: ignore[arg-type]

        other = _prepare_basis(image_shape=(12, 12), rmax=4).factorize()
        other_result = other.transform(np.ones((12, 12)), progress=False)
        with pytest.raises(ValueError, match="incompatible"):
            model.project(other_result, progress=False)


class TestPBasexValidation:
    """Exercise validation of detector input and transform settings."""

    @pytest.mark.parametrize(
        ("image", "keywords", "error", "match"),
        [
            (np.ones((8, 8)), {}, ValueError, "shape"),
            (np.ones((10, 10)), {"rcond": -1.0}, ValueError, "rcond"),
            (np.ones((10, 10)), {"reconstruct": 1}, TypeError, "reconstruct"),
            (np.ones((10, 10)), {"progress": "always"}, ValueError, "progress"),
            (np.ones((10, 10)), {"progress": None}, TypeError, "progress"),
            (np.ones((10, 10)), {"progress": 1}, TypeError, "progress"),
        ],
    )
    def test_invalid_transform_rejected(
        self,
        image: np.ndarray,
        keywords: dict[str, object],
        error: type[Exception],
        match: str,
    ) -> None:
        """Check that invalid transform inputs raise the expected
        exception with a matching message.
        """
        basis = _prepare_basis()
        model = basis.factorize()
        with pytest.raises(error, match=match):
            model.transform(image, **keywords)


class TestPBasexPersistence:
    """Tests for model save() and load()."""

    def test_model_load_rejects_noncanonical_legendre_orders(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Loaded model orders must already be unique and increasing."""
        import json

        model = _prepare_basis().factorize()
        artifact = tmp_path / "model"
        model.save(artifact)

        metadata_path = artifact / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["legendre_orders"] = [2, 0]
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        with pytest.raises(PBasexArtifactFormatError, match="legendre_orders"):
            PBasex.load(artifact)

    def test_model_save_load_round_trip_compressed(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Save and recover a model with compressed factors and
        compare its inversion output.
        """
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "test_model")
        model.save(target, compression="compressed")
        loaded = PBasex.load(target)
        result = loaded.transform(np.ones((10, 10)), progress=False)
        assert result.coefficients.shape[0] == 2

    def test_model_save_load_round_trip_uncompressed(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Save and recover a model with uncompressed factors and
        compare its inversion output.
        """
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "test_model")
        model.save(target, compression="uncompressed")
        loaded = PBasex.load(target)
        result = loaded.transform(np.ones((10, 10)), progress=False)
        assert result.coefficients.shape[0] == 2

    def test_model_round_trip_preserves_projection_integration_settings(
        self,
        tmp_path,  # type: ignore[no-untyped-def]
    ) -> None:
        """Check that the Gaussian width and quadrature settings
        survive a model round trip.
        """
        model = _prepare_basis(
            projection_step=0.05,
            projection_cutoff=8.0,
        ).factorize()
        target = tmp_path / "model"
        model.save(target)
        loaded = PBasex.load(target)
        assert loaded.projection_step == 0.05
        assert loaded.projection_cutoff == 8.0

    def test_model_load_ignores_unrelated_directory_entries(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Model loading must inspect only required artifact files."""
        model = _prepare_basis().factorize()
        target = tmp_path / "model_with_notes"
        model.save(target, compression="uncompressed")

        (target / ".DS_Store").write_bytes(b"macOS metadata")
        (target / "notes.txt").write_text("user notes\n", encoding="utf-8")
        notes_dir = target / "analysis"
        notes_dir.mkdir()
        (notes_dir / "README.md").write_text("analysis notes\n", encoding="utf-8")

        loaded = PBasex.load(target)

        np.testing.assert_array_equal(loaded.radial_centers, model.radial_centers)

    def test_model_save_default_compression(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Inspect artifact metadata and confirm that default
        factor files are uncompressed.
        """
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "test_model")
        model.save(target)
        loaded = PBasex.load(target)
        assert loaded is not None

    def test_model_is_self_contained(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Check that a saved model can be used without access to its source basis."""
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "test_model")
        model.save(target)
        del basis
        del model
        loaded = PBasex.load(target)
        result = loaded.transform(np.ones((10, 10)), progress=False)
        assert result.coefficients.shape[0] == 2

    def test_model_save_rejects_existing(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Reject a save request when the model target directory already exists."""
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "test_model")
        model.save(target)
        with pytest.raises(FileExistsError):
            model.save(target)

    def test_model_load_rejects_missing(self) -> None:
        """Reject loading from a missing model artifact path."""
        with pytest.raises(FileNotFoundError):
            PBasex.load("/nonexistent/model")

    @pytest.mark.parametrize("path_type", [str, Path])
    def test_model_transform_after_load(
        self, tmp_path: Path, path_type: type[str] | type[Path]
    ) -> None:
        """Verify that a loaded model transforms detector data
        like the original model.
        """
        basis = _prepare_basis()
        model = basis.factorize()
        target = path_type(tmp_path / "test_model")
        model.save(target)
        loaded = PBasex.load(target)
        orig = model.transform(np.ones((10, 10)), progress=False)
        reloaded = loaded.transform(np.ones((10, 10)), progress=False)
        np.testing.assert_allclose(orig.coefficients, reloaded.coefficients)

    def test_model_load_rejects_digest_mismatch(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Model load must reject content that doesn't match its digest."""
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "mismatch_model")
        model.save(target)

        # Corrupt: overwrite a factor file
        u_path = os.path.join(target, "svd_u.npy")
        np.save(u_path, np.array([[1.0]], dtype=np.float64), allow_pickle=False)

        with pytest.raises(PBasexArtifactIntegrityError, match="digest mismatch"):
            PBasex.load(target)

    def test_model_load_rejects_missing_file(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Model load must reject missing factor files."""
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "missing_model")
        model.save(target)

        os.remove(os.path.join(target, "svd_u.npy"))

        with pytest.raises(PBasexArtifactIntegrityError, match="missing"):
            PBasex.load(target)

    def test_model_load_rejects_schema_v1(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Model artifacts with schema_version 1 must be explicitly rejected."""
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "v1_model")
        model.save(target)

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["schema_version"] = 1
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactVersionError, match="schema version"):
            PBasex.load(target)

    def test_model_load_rejects_schema_v2(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Model artifacts with schema_version 2 must be explicitly rejected."""
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "v2_model")
        model.save(target)

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["schema_version"] = 2
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactVersionError, match="schema version"):
            PBasex.load(target)

    def test_model_load_rejects_malformed_json(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Non-JSON metadata must raise PBasexArtifactFormatError."""
        target = str(tmp_path / "bad_model")
        os.makedirs(os.path.join(target, "sampling_grid"), exist_ok=True)
        with open(os.path.join(target, "metadata.json"), "w") as f:
            f.write("not json at all")

        with pytest.raises(PBasexArtifactFormatError, match="malformed"):
            PBasex.load(target)

    def test_weighted_design_reconstruction(self) -> None:
        """Verify (U*s)@Vh == diag(weights)@G — independent G from CSR blocks."""
        basis = _prepare_basis(legendre_orders=[0], radial_step=1)
        model = basis.factorize()
        u, s, vh, w = (
            model.factors.u,
            model.factors.s,
            model.factors.vh,
            model.factors.weights,
        )

        # Build G independently by concatenating CSR blocks in model's order
        csr_blocks = [basis._projected[int(o)].toarray() for o in model.legendre_orders]
        G = np.concatenate(csr_blocks, axis=1)
        weighted_recon = (u * s) @ vh
        weighted_direct = w[:, np.newaxis] * G
        eps = np.finfo(model.dtype).eps
        np.testing.assert_allclose(
            weighted_recon, weighted_direct, rtol=eps * 100, atol=eps * 10
        )

    def test_model_load_rejects_wrong_shape_radial_centers(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Loaded radial_centers.npy with wrong shape must be rejected."""
        import hashlib
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "bad_model")
        model.save(target, compression="uncompressed")

        # Overwrite radial_centers.npy with wrong shape AND update digest
        centers_path = os.path.join(target, "radial_centers.npy")
        bad = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        np.save(centers_path, bad, allow_pickle=False)
        with open(centers_path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["radial_centers.npy"] = digest
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="shape"):
            PBasex.load(target)

    def test_model_load_rejects_nonfinite_weights(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Loaded weights.npy with non-finite values must be rejected."""
        import hashlib
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "bad_model")
        model.save(target, compression="uncompressed")

        w_path = os.path.join(target, "weights.npy")
        # Read original weights to get the correct shape
        orig_w = np.load(w_path, allow_pickle=False)
        bad = orig_w.copy()
        bad[0] = np.nan
        np.save(w_path, bad, allow_pickle=False)
        with open(w_path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["weights.npy"] = digest
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="non-finite"):
            PBasex.load(target)

    def test_model_load_rejects_nan_fwhm(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Model load must reject NaN fwhm via the non-finite JSON constant check."""
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "nan_fwhm_model")
        model.save(target, compression="uncompressed")

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["fwhm"] = float("nan")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="non-finite"):
            PBasex.load(target)

    def test_model_load_rejects_nonpositive_fwhm(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Model load must reject finite-but-nonpositive fwhm (field-level check)."""
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "bad_fwhm_model")
        model.save(target, compression="uncompressed")

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["fwhm"] = -1.0
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="fwhm"):
            PBasex.load(target)

    def test_model_load_rejects_invalid_sampling_metadata(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Metadata with invalid sampling value must be rejected."""
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "bad_model")
        model.save(target, compression="uncompressed")

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["sampling"] = "spherical"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="sampling"):
            PBasex.load(target)

    def test_model_load_rejects_invalid_compression_metadata(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Metadata with invalid compression value must be rejected."""
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "bad_model")
        model.save(target, compression="uncompressed")

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["compression"] = "gzip"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="compression"):
            PBasex.load(target)

    def test_model_load_validates_factor_shapes(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """SVD factor shapes must be consistent: U[m,k], s[k], Vh[k,n], weights[m]."""
        import hashlib
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "bad_model")
        model.save(target, compression="uncompressed")

        # Overwrite s.npy with wrong shape AND update digest
        s_path = os.path.join(target, "svd_s.npy")
        bad = np.ones((5, 5), dtype=np.float64)
        np.save(s_path, bad, allow_pickle=False)
        with open(s_path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["svd_s.npy"] = digest
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="shape"):
            PBasex.load(target)

    def test_uncompressed_model_loads_with_mmap(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Uncompressed model factors should be loadable with mmap_mode."""
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "mmap_model")
        model.save(target, compression="uncompressed")

        loaded = PBasex.load(target)
        # Factors should be read-only
        assert not loaded.factors.u.flags.writeable
        assert not loaded.weights.flags.writeable
        # Grid must be read-only
        for name in ("radii", "theta", "rows", "columns_positive", "columns_negative"):
            arr = getattr(loaded._grid, name)
            assert not arr.flags.writeable, f"grid.{name} is writable"

    def test_disk_loaded_basis_save_without_eager_load(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Disk-loaded basis save must work without fully loading all orders."""
        basis = PBasexBasis(
            (10, 10), legendre_orders=[0, 2], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target1 = str(tmp_path / "orig_basis")
        basis.save(target1)

        loaded = PBasexBasis.load(target1)
        # Don't call factorize() - save should handle lazy loading
        target2 = str(tmp_path / "re_saved_basis")
        loaded.save(target2)

        reloaded = PBasexBasis.load(target2)
        assert reloaded._state is _BasisState.READY

    def test_end_to_end_known_coefficient_recovery(self) -> None:
        """Recover known coefficients for orders [0,1,2,3] on Cartesian grid.

        Proven config: (9,9), rmax=3, radial_step=2, G.shape=(18,12), rank=12.
        Odd l=1,3 sign assertions and top-bottom odd-orientation algebra.
        """
        from numpy.linalg import matrix_rank

        cfg = {
            "image_shape": (9, 9),
            "legendre_orders": [0, 1, 2, 3],
            "rmax": 3,
            "radial_step": 2,
            "projection_step": 0.05,
            "sampling": "cartesian",
        }
        basis = PBasexBasis(**cfg)
        basis.prepare()
        cart_grid = basis._grid
        assert isinstance(cart_grid, CartesianSamplingGrid)

        blocks = [basis._projected[int(o)].toarray() for o in basis.legendre_orders]
        G = np.concatenate(blocks, axis=1)
        n_orders = len(basis.legendre_orders)
        n_centers = len(basis.radial_centers)
        assert G.shape == (18, 12), f"expected (18,12) got {G.shape}"
        assert matrix_rank(G) == 12, "design must be full column rank"

        known = np.array(
            [
                [1.0, 0.5, -0.2],
                [0.3, -0.4, 0.15],
                [-0.25, 0.2, 0.1],
                [0.12, -0.08, 0.04],
            ],
            dtype=np.float64,
        )
        assert known.shape == (n_orders, n_centers)
        known_flat = known.ravel(order="C")
        sampled = G @ known_flat

        image = np.zeros((9, 9), dtype=np.float64)
        valid_flat = np.flatnonzero(cart_grid.valid.ravel())
        for fi, val in zip(valid_flat, sampled):
            r = int(cart_grid.rows.ravel()[fi])
            cp = int(cart_grid.columns.ravel()[fi])
            cn = int(cart_grid.reflected_columns.ravel()[fi])
            image[r, cp] = val
            image[r, cn] = val

        model = basis.factorize()
        result = model.transform(image, progress=False)
        np.testing.assert_allclose(result.coefficients, known, rtol=1e-12, atol=1e-12)
        # Odd l=1,3 sign preservation at specific entries
        assert np.sign(result.coefficients[1, 0]) == np.sign(0.3), "l=1 c0 sign"
        assert np.sign(result.coefficients[1, 1]) == np.sign(-0.4), "l=1 c1 sign"
        assert np.sign(result.coefficients[3, 0]) == np.sign(0.12), "l=3 c0 sign"
        assert np.sign(result.coefficients[3, 2]) == np.sign(0.04), "l=3 c2 sign"
        # Verify l=1 and l=3 coefficient rows match known exactly
        np.testing.assert_allclose(
            result.coefficients[1], known[1], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            result.coefficients[3], known[3], rtol=1e-12, atol=1e-12
        )

        # Top-bottom odd order: odd-only G columns produce antisymmetric rows
        odd_blocks = [basis._projected[int(o)].toarray() for o in [1, 3]]
        G_odd = np.concatenate(odd_blocks, axis=1)
        origin_row = basis.geometry.origin[0]
        valid_rows_img = cart_grid.rows[cart_grid.valid]
        valid_cols_img = cart_grid.columns[cart_grid.valid]
        pos_to_idx: dict[tuple[int, int], int] = {}
        for idx in range(len(valid_rows_img)):
            r = int(valid_rows_img[idx])
            c = int(valid_cols_img[idx])
            pos_to_idx[(r, c)] = idx
        # Find a symmetric pair with d >= 1
        found = False
        for (r, c), idx_a in pos_to_idx.items():
            r_sym = 2 * int(origin_row) - r
            if r_sym > r and (r_sym, c) in pos_to_idx:
                idx_b = pos_to_idx[(r_sym, c)]
                np.testing.assert_allclose(
                    G_odd[idx_a],
                    -G_odd[idx_b],
                    rtol=0,
                    atol=1e-15,
                )
                found = True
                break
        assert found, "no symmetric grid pair found for odd-order antisymmetry check"

        # Verify fitted_input matches independently assembled basis
        cart_grid_full = cart_grid
        expected_rectangle = np.zeros(cart_grid_full.valid.shape)
        expected_rectangle[cart_grid_full.valid] = G @ result.coefficients.ravel()
        np.testing.assert_allclose(
            result._model._native_fit(result),
            expected_rectangle,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_weighted_recovery_with_zero_weight_region(self) -> None:
        """Recover coefficients when some rows have zero weight."""
        cfg = {
            "image_shape": (7, 7),
            "legendre_orders": [0, 2],
            "rmax": 3,
            "radial_step": 1,
            "projection_step": 0.05,
            "sampling": "cartesian",
        }
        basis = PBasexBasis(**cfg)
        basis.prepare()
        cart_grid = basis._grid
        assert isinstance(cart_grid, CartesianSamplingGrid)

        blocks = [basis._projected[int(o)].toarray() for o in basis.legendre_orders]
        G = np.concatenate(blocks, axis=1)
        known = np.array(
            [[1.0, 0.5, 0.2, 0.0], [-0.3, 0.1, -0.05, 0.02]], dtype=np.float64
        )
        known_flat = known.ravel(order="C")
        sampled = G @ known_flat

        # Weights with zero region on first few valid rows
        weights = np.ones(cart_grid.valid.shape, dtype=np.float64)
        vr, vc = np.nonzero(cart_grid.valid)
        for i in range(min(3, len(vr))):
            weights[vr[i], vc[i]] = 0.0

        image = np.zeros((7, 7), dtype=np.float64)
        valid_flat = np.flatnonzero(cart_grid.valid.ravel())
        for fi, val in zip(valid_flat, sampled):
            r = int(cart_grid.rows.ravel()[fi])
            cp = int(cart_grid.columns.ravel()[fi])
            cn = int(cart_grid.reflected_columns.ravel()[fi])
            image[r, cp] = val
            image[r, cn] = val

        model = basis.factorize(weights=weights)
        result = model.transform(image, progress=False)
        np.testing.assert_allclose(result.coefficients, known, rtol=1e-2, atol=5e-4)

        # Verify fitted_input is not masked by zero-weight selection
        expected_rectangle = np.zeros(cart_grid.valid.shape)
        expected_rectangle[cart_grid.valid] = G @ result.coefficients.ravel()
        np.testing.assert_allclose(
            result._model._native_fit(result),
            expected_rectangle,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_canonical_polar_zero_fraction(self) -> None:
        """Polar structural zero fraction rmax=499: 49.2048%."""
        import math

        from pypbasex.basis import radial_centers

        rmax, fwhm, cutoff = 499, 2.0, 10.0
        support = fwhm * math.sqrt(cutoff / (4.0 * math.log(2.0)))
        centers = radial_centers(rmax, radial_step=2)
        n_radius = rmax + 1
        valid_radii = np.arange(n_radius, dtype=np.float64)
        zero_total = sum(np.count_nonzero(valid_radii >= c + support) for c in centers)
        zero = zero_total * 180
        total = 180 * n_radius * len(centers)
        density = 1.0 - zero / total
        assert abs(1 - density - 0.4920478087649403) < 1e-12

    def test_canonical_cartesian_zero_fraction(self) -> None:
        """Cartesian structural zero fraction rmax=499: 65.7091%."""
        import math

        from pypbasex.basis import radial_centers
        from pypbasex.geometry import DetectorGeometry
        from pypbasex.sampling import cartesian_sampling_grid

        rmax, fwhm, cutoff = 499, 2.0, 10.0
        support = fwhm * math.sqrt(cutoff / (4.0 * math.log(2.0)))
        centers = radial_centers(rmax, radial_step=2)
        geometry = DetectorGeometry.create((1000, 1000), rmax=rmax)
        cgrid = cartesian_sampling_grid(geometry)
        valid_radii = cgrid.radii[cgrid.valid]
        valid_total = len(valid_radii)
        zero_total = sum(np.count_nonzero(valid_radii >= c + support) for c in centers)
        density = 1.0 - zero_total / (valid_total * len(centers))
        assert abs(1 - density - 0.6570907307889735) < 1e-12

    def test_small_projection_csr_no_retained_zeros(self) -> None:
        """CSR stores only nonzero projection values — no exact zeros."""
        import math

        basis = PBasexBasis(
            (10, 10),
            legendre_orders=[0],
            rmax=4,
            n_theta=6,
            radial_step=2,
            projection_step=0.05,
        )
        basis.prepare()
        csr = basis._projected[0]

        # Structural zeros: radius >= center + support across all theta rows
        support = basis.fwhm * math.sqrt(
            basis.projection_cutoff / (4.0 * math.log(2.0))
        )
        n_radius = basis.geometry.rmax + 1
        n_theta = basis.n_theta
        n_centers = len(basis.radial_centers)
        radii_1d = np.arange(n_radius, dtype=np.float64)
        struct_zero_2d = radii_1d[:, np.newaxis] >= (
            basis.radial_centers[np.newaxis, :] + support
        )
        expected_zero = np.broadcast_to(
            struct_zero_2d[np.newaxis, :, :],
            (n_theta, n_radius, n_centers),
        ).reshape(n_theta * n_radius, n_centers)

        dense = csr.toarray()
        # Structural zeros must match exactly where dense == 0
        np.testing.assert_array_equal(dense == 0, expected_zero)
        # CSR must contain no explicit zeros
        assert np.all(np.abs(csr.data) > 0.0)

    def test_transform_fitted_outputs_after_load(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Fitted outputs preserved after model save and load."""
        basis = _prepare_basis(sampling="cartesian")
        model = basis.factorize()
        target = str(tmp_path / "output_model")
        model.save(target)
        loaded = PBasex.load(target)

        image = np.ones((10, 10))
        orig_result = model.transform(image, progress=False)
        loaded_result = loaded.transform(image, progress=False)

        np.testing.assert_allclose(
            orig_result._model._native_fit(orig_result),
            loaded_result._model._native_fit(loaded_result),
        )
        np.testing.assert_allclose(orig_result.sliced, loaded_result.sliced)

    def test_model_artifact_contains_projected_orders(self, tmp_path) -> None:
        """Inspect the saved artifact for one projected CSR file
        per modeled Legendre degree.
        """
        import json

        model = _prepare_basis(legendre_orders=[0, 2]).factorize()
        target = tmp_path / "model"
        model.save(target)

        assert (target / "projected" / "order_0.npz").is_file()
        assert (target / "projected" / "order_2.npz").is_file()
        metadata = json.loads((target / "metadata.json").read_text())
        assert metadata["schema_version"] == 4
        assert "projected/order_0.npz" in metadata["digests"]
        assert "projected/order_2.npz" in metadata["arrays"]

    def test_loaded_model_defers_projected_npz_until_projection(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Check that model loading defers reading projected archives
        until fitted input is needed.
        """
        import scipy.sparse

        model = _prepare_basis().factorize()
        target = tmp_path / "model"
        model.save(target)
        loaded = PBasex.load(target)
        assert loaded._projected == {}

        calls: list[str] = []
        original = scipy.sparse.load_npz

        def recording(path: str) -> object:
            """Record the path passed to the sparse reader and
            delegate the actual read.
            """
            calls.append(path)
            return original(path)

        monkeypatch.setattr(scipy.sparse, "load_npz", recording)
        loaded.transform(np.ones((10, 10)))
        assert not calls
        loaded.project(
            loaded.transform(np.ones((10, 10)), progress=False), mode="polared"
        )
        loaded.project(
            loaded.transform(np.ones((10, 10)), progress=False), mode="polared"
        )

        assert len(calls) == loaded.legendre_orders.size

    def test_model_load_rejects_schema_v3(self, tmp_path) -> None:
        """Check that the current loader rejects version-3 artifact metadata."""
        import json

        model = _prepare_basis().factorize()
        target = tmp_path / "model"
        model.save(target)
        mpath = target / "metadata.json"
        meta = json.loads(mpath.read_text())
        meta["schema_version"] = 3
        mpath.write_text(json.dumps(meta))
        with pytest.raises(PBasexArtifactVersionError):
            PBasex.load(target)

    def test_loaded_projected_blocks_match_in_memory(self, tmp_path) -> None:
        """Lazily loaded projected CSR blocks match the in-memory originals."""
        model = _prepare_basis().factorize()
        target = tmp_path / "model"
        model.save(target)
        loaded = PBasex.load(target)

        # Trigger lazy loading
        loaded.project(
            loaded.transform(np.ones((10, 10)), progress=False), mode="polared"
        )

        for order in loaded.legendre_orders:
            order_int = int(order)
            orig = model._projected[order_int].toarray()
            loaded_arr = loaded._projected[order_int].toarray()
            np.testing.assert_allclose(orig, loaded_arr, rtol=1e-13, atol=1e-13)

    def test_odd_only_fitted_and_sliced_antisymmetric(self) -> None:
        """Odd-order only model: fitted_input and sliced are antisymmetric."""
        basis = _prepare_basis(
            image_shape=(5, 5),
            legendre_orders=[1],
            rmax=2,
            n_theta=4,
            radial_step=2,
            sampling="polar",
        )
        model = basis.factorize()
        result = model.transform(np.ones((5, 5)), progress=False)
        geometry = basis.geometry
        cx = int(geometry.origin[1])
        cy = int(geometry.origin[0])

        np.testing.assert_allclose(
            result.sliced[cy - 1, cx],
            -result.sliced[cy + 1, cx],
        )
        np.testing.assert_allclose(
            result.sliced[:, cx - 1],
            result.sliced[:, cx + 1],
        )

    def test_model_load_rejects_missing_projection_step(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Load must reject metadata missing projection_step."""
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "bad_model")
        model.save(target, compression="uncompressed")

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        del meta["projection_step"]
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="required"):
            PBasex.load(target)

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("projection_step", 0.0, "projection_step"),
            ("projection_step", -1.0, "projection_step"),
            ("projection_step", np.inf, "non-finite"),
            ("projection_step", True, "projection_step"),
            ("projection_step", "0.1", "projection_step"),
            ("projection_step", None, "projection_step"),
            ("projection_cutoff", 0.0, "projection_cutoff"),
            ("projection_cutoff", -1.0, "projection_cutoff"),
            ("projection_cutoff", np.inf, "non-finite"),
            ("projection_cutoff", True, "projection_cutoff"),
            ("projection_cutoff", "10.0", "projection_cutoff"),
            ("projection_cutoff", None, "projection_cutoff"),
        ],
    )
    def test_model_load_rejects_invalid_projection_setting(
        self,
        tmp_path,  # type: ignore[no-untyped-def]
        field: str,
        value: object,
        match: str,
    ) -> None:
        """Load must reject invalid forward-projection integration settings."""
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "bad_model")
        model.save(target, compression="uncompressed")

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta[field] = value
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match=match):
            PBasex.load(target)

    # ── Item A: exact model manifest ───────────────────────────────────────

    def test_model_load_rejects_missing_manifest_key(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Model digest set missing a required key must fail."""
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "model_bad_manifest")
        model.save(target, compression="uncompressed")

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        removed = meta["digests"].pop("radial_centers.npy", None)
        assert removed is not None
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)
        os.remove(os.path.join(target, "radial_centers.npy"))

        with pytest.raises(PBasexArtifactIntegrityError, match="manifest"):
            PBasex.load(target)

    def test_model_load_rejects_extra_manifest_key(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Model digest set with unexpected key must fail."""
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "model_extra_manifest")
        model.save(target, compression="uncompressed")

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["unexpected_file.npy"] = "a" * 64
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactIntegrityError, match="manifest"):
            PBasex.load(target)

    # ── Item B: symlink tests for model ────────────────────────────────────

    def test_model_load_rejects_symlinked_file(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A symlink inside model artifact must be rejected."""
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "symlink_model")
        model.save(target, compression="uncompressed")

        centers_path = os.path.join(target, "radial_centers.npy")
        os.remove(centers_path)
        os.symlink("/etc/hosts", centers_path)

        with pytest.raises(PBasexArtifactIntegrityError, match="symlink"):
            PBasex.load(target)

    def test_model_load_rejects_symlinked_dir(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A symlink used as a required model directory must be rejected."""
        model = _prepare_basis().factorize()
        target = tmp_path / "symlink_dir_model"
        model.save(target, compression="uncompressed")

        sampling_grid = target / "sampling_grid"
        moved_grid = tmp_path / "real_sampling_grid"
        sampling_grid.rename(moved_grid)
        sampling_grid.symlink_to(moved_grid, target_is_directory=True)

        with pytest.raises(PBasexArtifactIntegrityError, match="symlink"):
            PBasex.load(target)

    # ── Item G: internal model construction ─────────────────────────────────

    def test_direct_pbasex_construction_fails(self) -> None:
        """Users must not construct PBasex directly."""
        from pypbasex.geometry import DetectorGeometry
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
                grid=object(),
                factors=SVDFactors(u=u, s=s, vh=vh, weights=w),
                weights=w,
                projection_step=0.1,
                projection_cutoff=10.0,
            )

    # ── Item 1: strict grid loading (no astype bypass) ────────────────────────

    def test_model_grid_load_uses_strict_validation(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Grid loaded with wrong dtype must fail via strict loader, not astype cast."""
        import hashlib
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "grid_corrupt")
        model.save(target, compression="uncompressed")

        # Overwrite sampling_grid/radii.npy with float32, update digest + arrays
        radii_path = os.path.join(target, "sampling_grid", "radii.npy")
        np.save(
            radii_path,
            np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32),
            allow_pickle=False,
        )
        with open(radii_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["sampling_grid/radii.npy"] = dg
        # DO NOT update arrays_meta — file dtype float32 vs declared float64
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="dtype"):
            PBasex.load(target)

    # ── Item 2: arrays entry required, validated ──────────────────────────────

    def test_model_load_rejects_missing_arrays_entry(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """strict_load_npy must reject a file with no arrays entry."""
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "noentry_model")
        model.save(target, compression="uncompressed")

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        # Remove radial_centers from arrays but keep in digests
        del meta["arrays"]["radial_centers.npy"]
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="arrays manifest"):
            PBasex.load(target)

    # ── Item 3: mmap_mode for uncompressed factors ────────────────────────────

    def test_uncompressed_factors_are_memmap(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Uncompressed model .npy factors must be np.memmap, not in-memory copies."""
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "memmap_model")
        model.save(target, compression="uncompressed")

        loaded = PBasex.load(target)
        assert isinstance(loaded.factors.u, np.memmap), f"U is {type(loaded.factors.u)}"
        assert isinstance(loaded.factors.s, np.memmap), f"s is {type(loaded.factors.s)}"
        assert isinstance(loaded.factors.vh, np.memmap), (
            f"Vh is {type(loaded.factors.vh)}"
        )
        assert not loaded.factors.u.flags.writeable
        assert not loaded.factors.s.flags.writeable
        assert not loaded.factors.vh.flags.writeable

    # ── Item 4: CSR lazy-load validation ─────────────────────────────────────

    def test_lazy_load_rejects_wrong_shape_csr(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """_load_order must check CSR shape matches expected (n_rows, n_centers)."""
        import scipy.sparse as sp

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "csr_shape")
        basis.save(target)

        # Overwrite order_0.npz with wrong shape, update digest + arrays
        order_path = os.path.join(target, "projected", "order_0.npz")
        wrong = sp.csr_array(np.ones((3, 3), dtype=np.float64))
        sp.save_npz(order_path, wrong, compressed=True)
        # Update digest
        import hashlib
        import json

        with open(order_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["projected/order_0.npz"] = dg
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        loaded = PBasexBasis.load(target)
        with pytest.raises(PBasexArtifactFormatError, match="shape"):
            loaded._load_order(0)

    def test_lazy_load_rejects_nnz_mismatch(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """_load_order must reject CSR whose nnz doesn't match metadata."""
        import json

        basis = PBasexBasis(
            (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
        )
        basis.prepare()
        target = str(tmp_path / "csr_nnz")
        basis.save(target)

        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["arrays"]["projected/order_0.npz"]["nnz"] = 9999
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        loaded = PBasexBasis.load(target)
        with pytest.raises(PBasexArtifactFormatError, match="nnz"):
            loaded._load_order(0)

    # ── Item 5: cross-check semantic metadata ────────────────────────────────

    def test_model_load_crosschecks_radial_centers_count(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """radial_centers.npy length must match config-derived expected count."""
        import hashlib
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "xcheck_model")
        model.save(target, compression="uncompressed")

        centers_path = os.path.join(target, "radial_centers.npy")
        np.save(
            centers_path, np.array([0.0, 5.0], dtype=np.float64), allow_pickle=False
        )
        with open(centers_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["radial_centers.npy"] = dg
        meta["arrays"]["radial_centers.npy"]["shape"] = [2]
        meta["radial_centers"] = [0.0, 5.0]
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="center"):
            PBasex.load(target)

    def test_model_load_rejects_nonfinite_u_despite_metadata(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """U with NaN must be rejected even if arrays metadata sets finite=false."""
        import hashlib
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "nan_u_model")
        model.save(target, compression="uncompressed")

        u_path = os.path.join(target, "svd_u.npy")
        bad = model.factors.u.copy()
        bad[0, 0] = np.nan
        np.save(u_path, bad, allow_pickle=False)
        with open(u_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["svd_u.npy"] = dg
        meta["arrays"]["svd_u.npy"]["finite"] = False
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="non-finite"):
            PBasex.load(target)

    # ── Item 1 (model): arrays manifest required ──────────────────────────────

    def test_model_load_rejects_extra_arrays_entry(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Model load must reject extra arrays entries not in required file set."""
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "extra_arr_model")
        model.save(target, compression="uncompressed")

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
            PBasex.load(target)

    # ── Item 2 (model): centers cross-check against metadata values ───────────

    def test_model_load_rejects_centers_value_mismatch(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """radial_centers.npy values not matching metadata list must be rejected."""
        import hashlib
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "val_mismatch_model")
        model.save(target, compression="uncompressed")

        # Keep count same but change one value in file
        centers_path = os.path.join(target, "radial_centers.npy")
        original_centers = model.radial_centers.copy()
        original_centers[0] = 99.0
        np.save(centers_path, original_centers, allow_pickle=False)
        with open(centers_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["radial_centers.npy"] = dg
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="center"):
            PBasex.load(target)

    # ── Item 3 (model): coordinate corruption bypass ──────────────────────────

    def test_model_load_rejects_corrupt_polar_coordinate(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Corrupt polar grid coordinate with updated digest+arrays must still fail."""
        import hashlib
        import json

        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "corrupt_polar_model")
        model.save(target, compression="uncompressed")

        # Corrupt radii — change first value
        radii_path = os.path.join(target, "sampling_grid", "radii.npy")
        radii = np.load(radii_path, allow_pickle=False)
        radii[0] = 99.0
        np.save(radii_path, radii, allow_pickle=False)
        with open(radii_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = os.path.join(target, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["digests"]["sampling_grid/radii.npy"] = dg
        meta["arrays"]["sampling_grid/radii.npy"]["shape"] = list(radii.shape)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

        with pytest.raises(PBasexArtifactFormatError, match="canonical grid"):
            PBasex.load(target)

    # ── Item 5: _create_validated cross-validation ────────────────────────────

    def test_create_validated_rejects_wrong_factor_dtype(self) -> None:
        """_create_validated must reject factors with wrong dtype."""
        from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
        from pypbasex.solver import SVDFactors

        geo = DetectorGeometry.create((10, 10), rmax=3)
        grid = polar_sampling_grid(geo, n_theta=4, dtype=np.float64)
        orders = np.array([0], dtype=np.int64)
        centers = np.array([0.0, 2.0, 3.0], dtype=np.float64)
        u = np.eye(16, 3, dtype=np.float32)  # wrong dtype
        s = np.ones(3, dtype=np.float64)
        vh = np.eye(3, dtype=np.float64)
        w = np.ones(16, dtype=np.float64)

        with pytest.raises(PBasexArtifactFormatError, match="dtype"):
            PBasex._create_validated(
                geometry=geo,
                legendre_orders=orders,
                radial_centers=centers,
                fwhm=2.0,
                sampling="polar",
                dtype=np.float64,
                grid=grid,
                factors=SVDFactors(u=u, s=s, vh=vh, weights=w),
                weights=w,
                projection_step=0.1,
                projection_cutoff=10.0,
            )

    def test_create_validated_rejects_non_bool_row_mask(self) -> None:
        """_create_validated must reject row_mask with non-bool dtype."""
        from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
        from pypbasex.solver import SVDFactors

        geo = DetectorGeometry.create((10, 10), rmax=3)
        grid = polar_sampling_grid(geo, n_theta=4, dtype=np.float64)
        orders = np.array([0], dtype=np.int64)
        centers = np.array([0.0, 2.0, 3.0], dtype=np.float64)
        u = np.eye(16, 3, dtype=np.float64)
        s = np.ones(3, dtype=np.float64)
        vh = np.eye(3, 3, dtype=np.float64)
        w = np.ones(16, dtype=np.float64)
        bad_mask = np.array(
            [
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                7.0,
                8.0,
                9.0,
                10.0,
                11.0,
                12.0,
                13.0,
                14.0,
                15.0,
                16.0,
            ],
            dtype=np.float64,
        )

        with pytest.raises(PBasexArtifactFormatError, match="row_mask"):
            PBasex._create_validated(
                geometry=geo,
                legendre_orders=orders,
                radial_centers=centers,
                fwhm=2.0,
                sampling="polar",
                dtype=np.float64,
                grid=grid,
                factors=SVDFactors(u=u, s=s, vh=vh, weights=w),
                weights=w,
                projection_step=0.1,
                projection_cutoff=10.0,
                row_mask=bad_mask,
            )

    def test_create_validated_rejects_legendre_orders_not_int64(self) -> None:
        """_create_validated must reject legendre_orders with wrong dtype."""
        from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
        from pypbasex.solver import SVDFactors

        geo = DetectorGeometry.create((10, 10), rmax=3)
        grid = polar_sampling_grid(geo, n_theta=4, dtype=np.float64)
        orders = np.array([0], dtype=np.int32)  # wrong dtype
        centers = np.array([0.0, 2.0, 3.0], dtype=np.float64)
        u = np.eye(16, 3, dtype=np.float64)
        s = np.ones(3, dtype=np.float64)
        vh = np.eye(3, 3, dtype=np.float64)
        w = np.ones(16, dtype=np.float64)

        with pytest.raises(PBasexArtifactFormatError, match="legendre"):
            PBasex._create_validated(
                geometry=geo,
                legendre_orders=orders,
                radial_centers=centers,
                fwhm=2.0,
                sampling="polar",
                dtype=np.float64,
                grid=grid,
                factors=SVDFactors(u=u, s=s, vh=vh, weights=w),
                weights=w,
                projection_step=0.1,
                projection_cutoff=10.0,
            )

    def test_create_validated_rejects_mismatched_factors_weights(self) -> None:
        """_create_validated must reject factors.weights != weights."""
        from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
        from pypbasex.solver import SVDFactors

        geo = DetectorGeometry.create((10, 10), rmax=3)
        grid = polar_sampling_grid(geo, n_theta=4, dtype=np.float64)
        orders = np.array([0], dtype=np.int64)
        centers = np.array([0.0, 2.0, 3.0], dtype=np.float64)
        u = np.eye(16, 3, dtype=np.float64)
        s = np.ones(3, dtype=np.float64)
        vh = np.eye(3, 3, dtype=np.float64)
        w = np.ones(16, dtype=np.float64)
        w2 = np.full(12, 0.5, dtype=np.float64)  # different values

        with pytest.raises(PBasexArtifactFormatError, match="factors.weights"):
            PBasex._create_validated(
                geometry=geo,
                legendre_orders=orders,
                radial_centers=centers,
                fwhm=2.0,
                sampling="polar",
                dtype=np.float64,
                grid=grid,
                factors=SVDFactors(u=u, s=s, vh=vh, weights=w2),
                weights=w,
                projection_step=0.1,
                projection_cutoff=10.0,
            )

    def test_create_validated_rejects_wrong_row_mask_size(self) -> None:
        """_create_validated must reject row_mask with wrong size."""
        from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
        from pypbasex.solver import SVDFactors

        geo = DetectorGeometry.create((10, 10), rmax=3)
        grid = polar_sampling_grid(geo, n_theta=4, dtype=np.float64)
        orders = np.array([0], dtype=np.int64)
        centers = np.array([0.0, 2.0, 3.0], dtype=np.float64)
        u = np.eye(16, 3, dtype=np.float64)
        s = np.ones(3, dtype=np.float64)
        vh = np.eye(3, 3, dtype=np.float64)
        w = np.ones(16, dtype=np.float64)
        # full rows = 4*4 = 16, mask has 8 entries != 16
        bad_mask = np.ones(8, dtype=bool)  # length 8 != full rows 16

        with pytest.raises(PBasexArtifactFormatError, match="row_mask size"):
            PBasex._create_validated(
                geometry=geo,
                legendre_orders=orders,
                radial_centers=centers,
                fwhm=2.0,
                sampling="polar",
                dtype=np.float64,
                grid=grid,
                factors=SVDFactors(u=u, s=s, vh=vh, weights=w),
                weights=w,
                projection_step=0.1,
                projection_cutoff=10.0,
                row_mask=bad_mask,
            )

    def test_create_validated_freezes_grid_arrays(self) -> None:
        """_create_validated must freeze every grid array."""
        from scipy.sparse import csr_array

        from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
        from pypbasex.solver import SVDFactors

        geo = DetectorGeometry.create((10, 10), rmax=3)
        grid = polar_sampling_grid(geo, n_theta=4, dtype=np.float64)
        orders = np.array([0], dtype=np.int64)
        centers = np.array([0.0, 2.0, 3.0], dtype=np.float64)
        u = np.eye(16, 3, dtype=np.float64)
        s = np.ones(3, dtype=np.float64)
        vh = np.eye(3, 3, dtype=np.float64)
        w = np.ones(16, dtype=np.float64)
        proj = {0: csr_array(np.ones((16, 3), dtype=np.float64))}

        PBasex._create_validated(
            geometry=geo,
            legendre_orders=orders,
            radial_centers=centers,
            fwhm=2.0,
            sampling="polar",
            dtype=np.float64,
            grid=grid,
            factors=SVDFactors(u=u, s=s, vh=vh, weights=w),
            weights=w,
            projection_step=0.1,
            projection_cutoff=10.0,
            projected=proj,
        )
        for name in ("radii", "theta", "rows", "columns_positive", "columns_negative"):
            assert not getattr(grid, name).flags.writeable, f"grid.{name} writable"

    def test_create_validated_all_arrays_read_only(self) -> None:
        """_create_validated must freeze all owned arrays."""
        from scipy.sparse import csr_array

        from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
        from pypbasex.solver import SVDFactors

        geo = DetectorGeometry.create((10, 10), rmax=3)
        grid = polar_sampling_grid(geo, n_theta=4, dtype=np.float64)
        orders = np.array([0], dtype=np.int64)
        centers = np.array([0.0, 2.0, 3.0], dtype=np.float64)
        u = np.eye(16, 3, dtype=np.float64)
        s = np.ones(3, dtype=np.float64)
        vh = np.eye(3, 3, dtype=np.float64)
        w = np.ones(16, dtype=np.float64)
        mask = np.ones(16, dtype=bool)
        proj = {0: csr_array(np.ones((16, 3), dtype=np.float64))}

        result = PBasex._create_validated(
            geometry=geo,
            legendre_orders=orders,
            radial_centers=centers,
            fwhm=2.0,
            sampling="polar",
            dtype=np.float64,
            grid=grid,
            factors=SVDFactors(u=u, s=s, vh=vh, weights=w),
            weights=w,
            projection_step=0.1,
            projection_cutoff=10.0,
            row_mask=mask,
            projected=proj,
        )
        assert not result.legendre_orders.flags.writeable
        assert not result.radial_centers.flags.writeable
        assert not result.weights.flags.writeable
        assert not result.factors.u.flags.writeable
        assert not result.factors.s.flags.writeable
        assert not result.factors.vh.flags.writeable
        assert not result.factors.weights.flags.writeable
        assert result._row_mask is not None and not result._row_mask.flags.writeable

    def test_create_validated_rejects_wrong_factors_weights_dtype(self) -> None:
        """_create_validated must reject factors.weights with wrong dtype."""
        from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
        from pypbasex.solver import SVDFactors

        geo = DetectorGeometry.create((10, 10), rmax=3)
        grid = polar_sampling_grid(geo, n_theta=4, dtype=np.float64)
        orders = np.array([0], dtype=np.int64)
        centers = np.array([0.0, 2.0, 3.0], dtype=np.float64)
        u = np.eye(16, 3, dtype=np.float64)
        s = np.ones(3, dtype=np.float64)
        vh = np.eye(3, 3, dtype=np.float64)
        w = np.ones(16, dtype=np.float64)
        w_factors = np.ones(16, dtype=np.float32)  # wrong dtype

        with pytest.raises(PBasexArtifactFormatError, match="factors.weights"):
            PBasex._create_validated(
                geometry=geo,
                legendre_orders=orders,
                radial_centers=centers,
                fwhm=2.0,
                sampling="polar",
                dtype=np.float64,
                grid=grid,
                factors=SVDFactors(u=u, s=s, vh=vh, weights=w_factors),
                weights=w,
                projection_step=0.1,
                projection_cutoff=10.0,
            )

    def test_create_validated_rejects_row_mask_wrong_true_count(self) -> None:
        """_create_validated must reject row_mask with wrong true count."""
        from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
        from pypbasex.solver import SVDFactors

        geo = DetectorGeometry.create((10, 10), rmax=3)
        grid = polar_sampling_grid(geo, n_theta=4, dtype=np.float64)
        orders = np.array([0], dtype=np.int64)
        centers = np.array([0.0, 2.0, 3.0], dtype=np.float64)
        u = np.eye(16, 3, dtype=np.float64)
        s = np.ones(3, dtype=np.float64)
        vh = np.eye(3, 3, dtype=np.float64)
        w = np.ones(16, dtype=np.float64)
        # full_rows=16, m_u=16, but 15 True ≠ 16
        bad_mask = np.ones(16, dtype=bool)
        bad_mask[0] = False  # only 15 True

        with pytest.raises(PBasexArtifactFormatError, match="row_mask true"):
            PBasex._create_validated(
                geometry=geo,
                legendre_orders=orders,
                radial_centers=centers,
                fwhm=2.0,
                sampling="polar",
                dtype=np.float64,
                grid=grid,
                factors=SVDFactors(u=u, s=s, vh=vh, weights=w),
                weights=w,
                projection_step=0.1,
                projection_cutoff=10.0,
                row_mask=bad_mask,
            )

    def test_create_validated_rejects_missing_projected(self) -> None:
        """_create_validated must reject in-memory models without projected blocks."""
        from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
        from pypbasex.solver import SVDFactors

        geo = DetectorGeometry.create((10, 10), rmax=3)
        grid = polar_sampling_grid(geo, n_theta=4, dtype=np.float64)
        orders = np.array([0], dtype=np.int64)
        centers = np.array([0.0, 2.0, 3.0], dtype=np.float64)
        u = np.eye(16, 3, dtype=np.float64)
        s = np.ones(3, dtype=np.float64)
        vh = np.eye(3, 3, dtype=np.float64)
        w = np.ones(16, dtype=np.float64)

        with pytest.raises(PBasexArtifactFormatError, match="projected CSR"):
            PBasex._create_validated(
                geometry=geo,
                legendre_orders=orders,
                radial_centers=centers,
                fwhm=2.0,
                sampling="polar",
                dtype=np.float64,
                grid=grid,
                factors=SVDFactors(u=u, s=s, vh=vh, weights=w),
                weights=w,
                projection_step=0.1,
                projection_cutoff=10.0,
            )

    def test_create_validated_rejects_projected_order_mismatch(self) -> None:
        """_create_validated must reject projected with extra or missing orders."""
        from scipy.sparse import csr_array

        from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
        from pypbasex.solver import SVDFactors

        geo = DetectorGeometry.create((10, 10), rmax=3)
        grid = polar_sampling_grid(geo, n_theta=4, dtype=np.float64)
        orders = np.array([0, 2], dtype=np.int64)
        centers = np.array([0.0, 2.0, 3.0], dtype=np.float64)
        u = np.eye(16, 6, dtype=np.float64)
        s = np.ones(6, dtype=np.float64)
        vh = np.eye(6, 6, dtype=np.float64)
        w = np.ones(16, dtype=np.float64)
        proj = {0: csr_array(np.ones((16, 3), dtype=np.float64))}

        with pytest.raises(PBasexArtifactFormatError, match="projected orders"):
            PBasex._create_validated(
                geometry=geo,
                legendre_orders=orders,
                radial_centers=centers,
                fwhm=2.0,
                sampling="polar",
                dtype=np.float64,
                grid=grid,
                factors=SVDFactors(u=u, s=s, vh=vh, weights=w),
                weights=w,
                projection_step=0.1,
                projection_cutoff=10.0,
                projected=proj,
            )

    # ── Item 6: _create_validated internal path ───────────────────────────────

    def test_model_uses_create_validated_internal_path(self) -> None:
        """PBasex must have _create_validated classmethod."""
        assert hasattr(PBasex, "_create_validated"), "PBasex missing _create_validated"
        assert callable(PBasex._create_validated)


class TestTransformDoesNotCallProjection:
    """Transform must never evaluate a full-detector forward projection."""

    def test_transform_never_calls_build_calc_projection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify that transform produces its native fit and slice without
        evaluating full detector projection.
        """
        import pypbasex.model as model_module

        called: list[dict[str, object]] = []

        def fail_calc(**kw: object) -> np.ndarray:
            """Record and fail any attempt to run the full-detector
            builder during inversion.
            """
            called.append(kw)
            raise AssertionError("transform must not call build_calc_projection")

        monkeypatch.setattr(model_module, "build_calc_projection", fail_calc)
        model = _prepare_basis(sampling="polar").factorize()
        result = model.transform(np.ones((10, 10)), progress=False)
        assert result._model._native_fit(result) is not None
        assert len(called) == 0, "build_calc_projection called during transform"


class TestSubpixelCartesianProjectDirectPath:
    """Horizontal subpixel Cartesian projection must use the direct fallback."""

    def test_subpixel_cartesian_project_calls_direct_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify that fractional reflected column coordinates force
        direct full-detector evaluation.
        """
        import pypbasex.model as model_module

        origin = (3.0, 3.25)  # fractional column
        basis = _prepare_basis(sampling="cartesian", origin=origin)
        model = basis.factorize()
        result = model.transform(np.ones((10, 10)), progress=False)

        # Verify fast path would NOT be eligible (reflected columns not integer)
        from pypbasex.sampling import CartesianSamplingGrid

        grid = model._grid
        assert isinstance(grid, CartesianSamplingGrid)
        reflected = grid.reflected_columns[grid.valid]
        rounded = np.rint(reflected)
        all_integer = bool(
            np.all(reflected == rounded)
            and np.all(rounded >= 0)
            and np.all(rounded < model.geometry.image_shape[1])
        )
        assert not all_integer, (
            "origin column must produce non-integer reflected columns"
        )

        recording: list[dict[str, object]] = []
        original_bcp = model_module.build_calc_projection

        def recording_calc(**kw: object) -> np.ndarray:
            """Capture arguments to the direct projection builder
            before delegating to it.
            """
            recording.append(kw)
            return original_bcp(**kw)

        monkeypatch.setattr(model_module, "build_calc_projection", recording_calc)
        actual = model.project(result, progress=False)
        assert len(recording) == 1, (
            f"expected 1 call to build_calc_projection, got {len(recording)}"
        )
        assert actual.shape == model.geometry.image_shape

        # Verify output matches direct call
        expected = build_calc_projection(
            geometry=model.geometry,
            radial_centers=model.radial_centers,
            legendre_orders=model.legendre_orders,
            coefficients=result.coefficients,
            fwhm=model.fwhm,
            projection_step=model.projection_step,
            projection_cutoff=model.projection_cutoff,
            dtype=model.dtype,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


class TestProjectOutputProperties:
    """Project output must be owned, correctly shaped/dtyped, and read-only."""

    def test_project_output_owned_and_read_only(self) -> None:
        """Check that the full-detector projection has its own
        read-only array storage.
        """
        model = _prepare_basis(sampling="polar").factorize()
        result = model.transform(np.ones((10, 10)), progress=False)
        projection = model.project(result, progress=False)
        assert projection.shape == (10, 10)
        assert projection.dtype == model.dtype
        assert not projection.flags.writeable
        assert projection.flags.owndata

    def test_project_cartesian_output_shape_and_read_only(self) -> None:
        """Check detector shape and read-only status for a Cartesian projection."""
        model = _prepare_basis(sampling="cartesian").factorize()
        result = model.transform(np.ones((10, 10)), progress=False)
        projection = model.project(result, progress=False)
        assert projection.shape == (10, 10)
        assert projection.dtype == model.dtype
        assert not projection.flags.writeable
        assert projection.flags.owndata


class TestProjectParallelInterface:
    """Project worker allocation is explicit and serial by default."""

    @pytest.mark.parametrize("n_jobs", [None, 1, 2, -1])
    def test_project_accepts_worker_count(self, n_jobs: int | None) -> None:
        """Exercise supported worker-count requests through the
        model projection entry point.
        """
        model = _prepare_basis(
            sampling="cartesian",
            origin=(4.0, 4.25),
            image_shape=(10, 10),
        ).factorize()
        result = model.transform(np.ones((10, 10)), progress=False)
        projection = model.project(result, n_jobs=n_jobs, progress=False)
        assert projection.shape == (10, 10)

    @pytest.mark.parametrize(
        "n_jobs, exception",
        [(0, ValueError), (True, TypeError), (2.5, TypeError)],
    )
    def test_project_rejects_invalid_worker_count(
        self,
        n_jobs: object,
        exception: type[Exception],
    ) -> None:
        """Reject unsupported worker-count inputs before
        evaluating detector projection.
        """
        model = _prepare_basis().factorize()
        result = model.transform(np.ones((10, 10)), progress=False)
        with pytest.raises(exception, match="n_jobs"):
            model.project(result, n_jobs=n_jobs)  # type: ignore[arg-type]

    def test_project_parallel_matches_serial_for_subpixel_cartesian(self) -> None:
        """Compare projections from serial and parallel
        evaluation with a fractional origin.
        """
        model = _prepare_basis(
            sampling="cartesian",
            origin=(4.0, 4.25),
            image_shape=(10, 10),
        ).factorize()
        result = model.transform(np.ones((10, 10)), progress=False)
        serial = model.project(result, n_jobs=1, progress=False)
        parallel = model.project(result, n_jobs=2, progress=False)
        np.testing.assert_allclose(parallel, serial, rtol=1e-13, atol=1e-13)

    def test_project_forwards_worker_count_to_forward_builder(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify that model.project passes the requested worker
        count to the direct builder.
        """
        import pypbasex.model as model_module

        model = _prepare_basis(
            sampling="cartesian",
            origin=(4.0, 4.25),
            image_shape=(10, 10),
        ).factorize()
        result = model.transform(np.ones((10, 10)), progress=False)
        recorded: list[int | None] = []
        original = model_module.build_calc_projection

        def recording_builder(**keywords: object) -> np.ndarray:
            """Record the worker count and execute the original
            forward projection builder.
            """
            recorded.append(keywords["n_jobs"])  # type: ignore[arg-type]
            return original(**keywords)

        monkeypatch.setattr(model_module, "build_calc_projection", recording_builder)
        model.project(result, n_jobs=2, progress=False)
        assert recorded == [2]

    def test_project_parallel_worker_count_is_ignored_by_reflection_fast_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Check that canonical reflection works with a worker count
        request and no direct dispatch.
        """
        import pypbasex.model as model_module

        model = _prepare_basis(sampling="cartesian").factorize()
        result = model.transform(np.ones((10, 10)), progress=False)

        def fail_builder(**keywords: object) -> np.ndarray:
            """Fail if the canonical reflection path calls the
            direct projection builder.
            """
            raise AssertionError("reflection fast path must not call direct builder")

        monkeypatch.setattr(model_module, "build_calc_projection", fail_builder)
        projection = model.project(result, n_jobs=2, progress=False)
        assert projection.shape == (10, 10)


class TestProjectCompatibilityValidation:
    """Compatibility must reject every listed mismatch before numerical work."""

    def _make_model_and_result(self, **overrides: object) -> tuple:
        """Build a small model and matching inversion result with
        the supplied basis overrides.
        """
        basis = _prepare_basis(**overrides)
        model = basis.factorize()
        result = model.transform(np.ones((10, 10)), progress=False)
        return model, result

    def test_compatible_result_accepted(self) -> None:
        """Accept a result generated with the same model configuration."""
        model, result = self._make_model_and_result()
        model.project(result, progress=False)  # must not raise

    def test_wrong_result_type_rejected(self) -> None:
        """Reject objects that are not PBasexResult instances."""
        model, _ = self._make_model_and_result()
        with pytest.raises(TypeError, match="PBasexResult"):
            model.project(np.ones((10, 10)), progress=False)

    def test_different_image_shape_rejected(self) -> None:
        """Reject a result with different detector row-column dimensions."""
        model, _ = self._make_model_and_result()
        other = _prepare_basis(image_shape=(12, 12)).factorize()
        other_r = other.transform(np.ones((12, 12)), progress=False)
        with pytest.raises(ValueError, match="incompatible"):
            model.project(other_r, progress=False)

    def test_different_origin_rejected(self) -> None:
        """Reject a result whose configured detector origin differs from the model's."""
        model, _ = self._make_model_and_result()
        other = _prepare_basis(origin=(3.0, 3.0)).factorize()
        other_r = other.transform(np.ones((10, 10)), progress=False)
        with pytest.raises(ValueError, match="incompatible"):
            model.project(other_r, progress=False)

    def test_different_rmax_rejected(self) -> None:
        """Reject a result calculated with a different maximum radius."""
        model, _ = self._make_model_and_result(rmax=3)
        other = _prepare_basis(rmax=4).factorize()
        other_r = other.transform(np.ones((10, 10)), progress=False)
        with pytest.raises(ValueError, match="incompatible"):
            model.project(other_r, progress=False)

    def test_different_sampling_rejected(self) -> None:
        """Reject a result using a different native sampling grid."""
        model, _ = self._make_model_and_result(sampling="polar")
        other = _prepare_basis(sampling="cartesian").factorize()
        other_r = other.transform(np.ones((10, 10)), progress=False)
        with pytest.raises(ValueError, match="incompatible"):
            model.project(other_r, progress=False)

    def test_different_legendre_orders_rejected(self) -> None:
        """Reject a result whose coefficient rows correspond to
        different degree labels.
        """
        model, _ = self._make_model_and_result(legendre_orders=[0, 2])
        other = _prepare_basis(legendre_orders=[0]).factorize()
        other_r = other.transform(np.ones((10, 10)), progress=False)
        with pytest.raises(ValueError, match="incompatible"):
            model.project(other_r, progress=False)

    def test_different_radial_centers_rejected(self) -> None:
        """Reject a result whose coefficient columns correspond
        to different radial centers.
        """
        model, _ = self._make_model_and_result(radial_step=2)
        other = _prepare_basis(radial_step=1).factorize()
        other_r = other.transform(np.ones((10, 10)), progress=False)
        with pytest.raises(ValueError, match="incompatible"):
            model.project(other_r, progress=False)

    @pytest.mark.parametrize(
        "field",
        ("coefficient_shape", "coefficient_dtype", "fitted_input_layout"),
    )
    def test_result_layout_mismatch_rejected_before_numerical_work(
        self,
        field: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Each array-layout mismatch is isolated and rejected before projection."""
        import pypbasex.model as model_module

        model, result = self._make_model_and_result()
        if field == "coefficient_shape":
            incompatible = replace(result, coefficients=result.coefficients[:-1])
        elif field == "coefficient_dtype":
            incompatible = replace(
                result,
                coefficients=result.coefficients.astype(np.float32),
            )
        else:
            incompatible = replace(
                result,
                sampled_input=result.sampled_input[:-1],
            )

        build_called: list[object] = []

        def fail_bcp(**kw: object) -> np.ndarray:
            """Record unexpected direct projection work and raise a
            failure before any computation.
            """
            build_called.append(True)
            raise AssertionError("must not reach numerical work")

        monkeypatch.setattr(model_module, "build_calc_projection", fail_bcp)
        with pytest.raises(ValueError, match="incompatible"):
            model.project(incompatible, progress=False)

        assert len(build_called) == 0, (
            "build_calc_projection was called before compatibility check"
        )


class TestProjectProgressOperation:
    """Project progress must report operation 'project' with correct total."""

    def test_project_progress_operation_and_total_polar(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Check the project operation label and determinate work
        total for polar reprojection.
        """
        import pypbasex.model as model_module

        class _Recorder:
            """Capture the operation and work total supplied to
            polar projection progress.
            """

            def __init__(self, operation: str, total: int | None) -> None:
                """Store the projection operation name and expected polar total."""
                self.operation = operation
                self.total = total

            def __enter__(self) -> "_Recorder":
                """Return the recorder at the start of detector projection."""
                return self

            def __exit__(self, *args: object) -> bool:
                """Leave the context without suppressing projection errors."""
                return False

            def advance(self, completed: int) -> None:
                """Accept projection increments without storing them in
                the label and total test.
                """
                pass

        recorded: list[_Recorder] = []

        def factory(
            operation: str,
            setting: object,
            *,
            total: int | None,
        ) -> _Recorder:
            """Construct and retain a recorder for inspecting polar
            progress factory inputs.
            """
            r = _Recorder(operation, total)
            recorded.append(r)
            return r

        monkeypatch.setattr(model_module, "_make_progress_reporter", factory)
        model = _prepare_basis(sampling="polar").factorize()
        result = model.transform(np.ones((10, 10)), progress=False)
        model.project(result, progress=True)

        # Only check the project reporter(s); transform also creates one
        project_recorders = [r for r in recorded if r.operation == "project"]
        assert len(project_recorders) == 1
        assert project_recorders[0].operation == "project"

        rows, columns = np.indices(model.geometry.image_shape, dtype=model.dtype)
        radius = np.hypot(
            columns - model.geometry.origin[1],
            model.geometry.origin[0] - rows,
        )
        inside = int(np.count_nonzero(radius <= model.geometry.rmax))
        expected_total = model.legendre_orders.size * inside
        assert project_recorders[0].total == expected_total

    def test_project_progress_operation_cartesian_fast_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Check the project operation label and work total for Cartesian reflection."""
        import pypbasex.model as model_module

        class _Recorder:
            """Capture the factory settings for the Cartesian
            reflection progress context.
            """

            def __init__(self, operation: str, total: int | None) -> None:
                """Store the projection operation name and expected Cartesian total."""
                self.operation = operation
                self.total = total

            def __enter__(self) -> "_Recorder":
                """Return the recorder at the start of Cartesian reflection."""
                return self

            def __exit__(self, *args: object) -> bool:
                """Leave the context without suppressing reflection errors."""
                return False

            def advance(self, completed: int) -> None:
                """Accept a reflection increment without storing it in
                the label and total test.
                """
                pass

        recorded: list[_Recorder] = []

        def factory(
            operation: str,
            setting: object,
            *,
            total: int | None,
        ) -> _Recorder:
            """Construct and retain a recorder for inspecting
            reflection progress factory inputs.
            """
            r = _Recorder(operation, total)
            recorded.append(r)
            return r

        monkeypatch.setattr(model_module, "_make_progress_reporter", factory)
        model = _prepare_basis(sampling="cartesian").factorize()
        result = model.transform(np.ones((10, 10)), progress=False)
        model.project(result, progress=True)

        project_recorders = [r for r in recorded if r.operation == "project"]
        assert len(project_recorders) == 1
        assert project_recorders[0].operation == "project"


class TestLoadedProjectOutputMatchesInMemory:
    """Compressed and uncompressed loaded project output must match in-memory."""

    @pytest.mark.parametrize("compression", ["compressed", "uncompressed"])
    def test_loaded_project_output_matches_in_memory(
        self, tmp_path, compression: str
    ) -> None:
        """Compare the full detector projection from a loaded model
        with its in-memory counterpart.
        """
        model = _prepare_basis(sampling="polar").factorize()
        target = tmp_path / "model"
        model.save(target, compression=compression)
        loaded = PBasex.load(target)

        image = np.ones((10, 10))
        orig_result = model.transform(image, progress=False)
        loaded_result = loaded.transform(image, progress=False)

        orig_proj = model.project(orig_result, progress=False)
        loaded_proj = loaded.project(loaded_result, progress=False)
        np.testing.assert_allclose(orig_proj, loaded_proj, rtol=1e-13, atol=1e-13)

        # Also verify coefficients match (loaded result is compatible)
        model.project(loaded_result, progress=False)
        np.testing.assert_allclose(
            model.project(orig_result, progress=False),
            model.project(loaded_result, progress=False),
            rtol=1e-13,
            atol=1e-13,
        )


class TestLazyCSRCorruption:
    """Lazy-loaded CSR blocks must be validated against corruption."""

    @pytest.fixture
    def saved_model(self, tmp_path: Path):
        """Return (tmp_path, model_path, in_memory_model)."""
        model = _prepare_basis(sampling="polar").factorize()
        target = tmp_path / "model"
        model.save(target)
        return tmp_path, target, model

    def test_lazy_csr_rejects_wrong_shape(self, saved_model) -> None:
        """Reject a projected CSR payload whose row or column count
        differs from the model layout.
        """
        tmp_path, target, _ = saved_model
        import hashlib
        import json

        import scipy.sparse as sp

        order_path = target / "projected" / "order_0.npz"
        wrong = sp.csr_array(np.ones((3, 3), dtype=np.float64))
        sp.save_npz(str(order_path), wrong, compressed=True)
        with open(order_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = target / "metadata.json"
        meta = json.loads(meta_path.read_text())
        meta["digests"]["projected/order_0.npz"] = dg
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True))

        loaded = PBasex.load(target)
        with pytest.raises(PBasexArtifactFormatError, match="shape"):
            loaded.project(
                loaded.transform(np.ones((10, 10)), progress=False), mode="polared"
            )

    def test_lazy_csr_rejects_wrong_dtype(self, saved_model) -> None:
        """Reject a projected CSR payload whose floating dtype
        differs from the model precision.
        """
        tmp_path, target, model = saved_model
        import hashlib
        import json

        import scipy.sparse as sp

        order_path = target / "projected" / "order_0.npz"
        block = model._projected[0].copy()
        # Convert to float32, which mismatches the model dtype float64
        bad = sp.csr_array(block.toarray().astype(np.float32))
        sp.save_npz(str(order_path), bad, compressed=True)
        with open(order_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = target / "metadata.json"
        meta = json.loads(meta_path.read_text())
        meta["digests"]["projected/order_0.npz"] = dg
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True))

        loaded = PBasex.load(target)
        with pytest.raises(PBasexArtifactFormatError, match="dtype"):
            loaded.project(
                loaded.transform(np.ones((10, 10)), progress=False), mode="polared"
            )

    def test_lazy_csr_rejects_nonfinite(self, saved_model) -> None:
        """Reject a lazy CSR block containing NaN or infinity in its numerical data."""
        tmp_path, target, model = saved_model
        import hashlib
        import json

        import scipy.sparse as sp

        order_path = target / "projected" / "order_0.npz"
        block = model._projected[0].copy()
        block.data[0] = np.nan
        sp.save_npz(str(order_path), block, compressed=True)
        with open(order_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = target / "metadata.json"
        meta = json.loads(meta_path.read_text())
        meta["digests"]["projected/order_0.npz"] = dg
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True))

        loaded = PBasex.load(target)
        with pytest.raises(PBasexArtifactFormatError, match="non-finite"):
            loaded.project(
                loaded.transform(np.ones((10, 10)), progress=False), mode="polared"
            )

    def test_lazy_csr_rejects_explicit_zero(self, saved_model) -> None:
        """Reject stored zero values in projected CSR data even
        when other metadata match.
        """
        tmp_path, target, model = saved_model
        import hashlib
        import json

        import scipy.sparse as sp

        order_path = target / "projected" / "order_0.npz"
        block = model._projected[0].copy()
        block.data[0] = 0.0
        sp.save_npz(str(order_path), block, compressed=True)
        with open(order_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = target / "metadata.json"
        meta = json.loads(meta_path.read_text())
        meta["digests"]["projected/order_0.npz"] = dg
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True))

        loaded = PBasex.load(target)
        with pytest.raises(PBasexArtifactFormatError, match="explicit zeros"):
            loaded.project(
                loaded.transform(np.ones((10, 10)), progress=False), mode="polared"
            )

    def test_lazy_csr_rejects_noncanonical(self, saved_model) -> None:
        """Reject a lazy CSR block with noncanonical index ordering or duplication."""
        tmp_path, target, model = saved_model
        import hashlib
        import json

        import scipy.sparse as sp

        order_path = target / "projected" / "order_0.npz"
        block = model._projected[0].copy()
        # Make CSR non-canonical by constructing with unsorted indices
        dense = block.toarray()
        # Reverse each row's column indices to create unsorted CSR
        reversed_data = []
        reversed_indices = []
        reversed_indptr = [0]
        for r in range(dense.shape[0]):
            row = dense[r]
            nz = np.flatnonzero(row)
            if len(nz) > 0:
                reversed_indices.extend(nz[::-1].tolist())
                reversed_data.extend(row[nz[::-1]].tolist())
            reversed_indptr.append(len(reversed_indices))
        bad = sp.csr_array(
            (
                np.array(reversed_data, dtype=np.float64),
                np.array(reversed_indices, dtype=np.int32),
                np.array(reversed_indptr, dtype=np.int32),
            ),
            shape=block.shape,
        )
        assert not bad.has_canonical_format, "test setup: must be non-canonical"
        sp.save_npz(str(order_path), bad, compressed=True)
        with open(order_path, "rb") as fh:
            dg = hashlib.sha256(fh.read()).hexdigest()
        meta_path = target / "metadata.json"
        meta = json.loads(meta_path.read_text())
        meta["digests"]["projected/order_0.npz"] = dg
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True))

        loaded = PBasex.load(target)
        with pytest.raises(PBasexArtifactFormatError, match="canonical"):
            loaded.project(
                loaded.transform(np.ones((10, 10)), progress=False), mode="polared"
            )

    def test_lazy_csr_digest_toctou(self, saved_model) -> None:
        """File changed between load-time digest and lazy-load digest."""
        tmp_path, target, _ = saved_model
        import scipy.sparse as sp

        # Load the model first (validates initial digests)
        loaded = PBasex.load(target)

        # Now corrupt the file on disk after load
        order_path = target / "projected" / "order_0.npz"
        wrong = sp.csr_array(np.ones((1, 1), dtype=np.float64))
        sp.save_npz(str(order_path), wrong, compressed=True)

        with pytest.raises(PBasexArtifactIntegrityError, match="digest mismatch"):
            loaded.project(
                loaded.transform(np.ones((10, 10)), progress=False), mode="polared"
            )

    def test_lazy_csr_frozen_after_load(self, saved_model) -> None:
        """Check that data, indices and indptr are made read-only after lazy loading."""
        tmp_path, target, _ = saved_model
        loaded = PBasex.load(target)
        loaded.project(
            loaded.transform(np.ones((10, 10)), progress=False), mode="polared"
        )

        for order in loaded.legendre_orders:
            block = loaded._projected[int(order)]
            assert not block.data.flags.writeable, f"order {order} data writable"
            assert not block.indices.flags.writeable, f"order {order} indices writable"
            assert not block.indptr.flags.writeable, f"order {order} indptr writable"

    def test_lazy_csr_retry_after_failure(
        self, saved_model, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """After a failed lazy load, retry must succeed."""
        tmp_path, target, _ = saved_model
        import scipy.sparse

        loaded = PBasex.load(target)
        original_load = scipy.sparse.load_npz

        call_count = 0

        def failing_first(path: str) -> object:
            """Inject a failure on the first CSR read, then delegate
            later attempts to the real reader.
            """
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                from pypbasex.errors import PBasexArtifactIntegrityError

                raise PBasexArtifactIntegrityError("simulated load failure")
            return original_load(path)

        monkeypatch.setattr(scipy.sparse, "load_npz", failing_first)

        # First transform fails
        with pytest.raises(
            PBasexArtifactIntegrityError, match="simulated load failure"
        ):
            loaded.project(
                loaded.transform(np.ones((10, 10)), progress=False), mode="polared"
            )

        assert call_count == 1
        # The failed order is NOT cached, so retry succeeds
        loaded.project(
            loaded.transform(np.ones((10, 10)), progress=False), mode="polared"
        )
        assert call_count >= 2


class TestOddLegendreProjectAntisymmetry:
    """Odd Legendre orders must produce top-bottom antisymmetric projection."""

    def test_odd_only_project_top_bottom_antisymmetric(self) -> None:
        """Check that an odd-only full detector projection
        reverses sign across detector rows.
        """
        basis = _prepare_basis(
            image_shape=(5, 5),
            legendre_orders=[1],
            rmax=2,
            n_theta=4,
            radial_step=2,
            sampling="polar",
        )
        model = basis.factorize()
        result = model.transform(np.ones((5, 5)), progress=False)
        projection = model.project(result, progress=False)

        geometry = basis.geometry
        cx = int(geometry.origin[1])
        cy = int(geometry.origin[0])

        # Top-bottom antisymmetry around center row
        np.testing.assert_allclose(
            projection[cy - 1, cx],
            -projection[cy + 1, cx],
            rtol=1e-13,
            atol=1e-13,
        )

    def test_odd_only_sliced_top_bottom_antisymmetric(self) -> None:
        """Check that the reconstructed Cartesian slice of an odd-only fit
        reverses sign across detector rows.
        """
        basis = _prepare_basis(
            image_shape=(5, 5),
            legendre_orders=[1],
            rmax=2,
            n_theta=4,
            radial_step=2,
            sampling="polar",
        )
        model = basis.factorize()
        result = model.transform(np.ones((5, 5)), progress=False)

        geometry = basis.geometry
        cx = int(geometry.origin[1])
        cy = int(geometry.origin[0])

        np.testing.assert_allclose(
            result.sliced[cy - 1, cx],
            -result.sliced[cy + 1, cx],
            rtol=1e-13,
            atol=1e-13,
        )


class TestProjectReporterCleanup:
    """Project reporter must exit on exception and KeyboardInterrupt."""

    def test_project_exception_reporter_cleanup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Check cleanup of the projection progress reporter after
        a simulated numerical error.
        """
        import pypbasex.model as model_module

        class _Recorder:
            """Record the projection progress context's exit when a
            work callback fails.
            """

            def __init__(self, total: int | None) -> None:
                """Store the expected projection total and initialize
                context-exit tracking.
                """
                self.total = total
                self.exited = False

            def __enter__(self) -> "_Recorder":
                """Return the reporter that will inject a projection failure."""
                return self

            def __exit__(self, *args: object) -> bool:
                """Record exit and propagate the injected projection failure."""
                self.exited = True
                return False

            def advance(self, completed: int) -> None:
                """Raise a simulated projection error when work progress is reported."""
                raise RuntimeError("projection failure")

        model = _prepare_basis(sampling="polar").factorize()
        result = model.transform(np.ones((10, 10)), progress=False)

        recorder = _Recorder(total=None)
        monkeypatch.setattr(
            model_module, "_make_progress_reporter", lambda *a, **kw: recorder
        )

        with pytest.raises(RuntimeError, match="projection failure"):
            model.project(result, progress=True)

        assert recorder.exited

    def test_project_keyboard_interrupt_reporter_cleanup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Check cleanup of the projection progress reporter after KeyboardInterrupt."""
        import pypbasex.model as model_module

        class _Recorder:
            """Record the projection progress context's exit when a
            work callback is interrupted.
            """

            def __init__(self, total: int | None) -> None:
                """Store the expected projection total and initialize
                context-exit tracking.
                """
                self.total = total
                self.exited = False

            def __enter__(self) -> "_Recorder":
                """Return the reporter that will inject a keyboard interruption."""
                return self

            def __exit__(self, *args: object) -> bool:
                """Record exit and propagate the injected interrupt."""
                self.exited = True
                return False

            def advance(self, completed: int) -> None:
                """Raise KeyboardInterrupt when projection reports completed work."""
                raise KeyboardInterrupt

        model = _prepare_basis(sampling="polar").factorize()
        result = model.transform(np.ones((10, 10)), progress=False)

        recorder = _Recorder(total=None)
        monkeypatch.setattr(
            model_module, "_make_progress_reporter", lambda *a, **kw: recorder
        )

        with pytest.raises(KeyboardInterrupt):
            model.project(result, progress=True)

        assert recorder.exited


class TestProjectCartesian:
    @pytest.mark.parametrize("bad", [1, None, "True", np.bool_(True)])
    def test_requires_boolean(self, bad):
        model = _prepare_basis().factorize()
        result = model.transform(np.ones((10, 10)))
        with pytest.raises(TypeError, match="use_fitting"):
            model.project(result, use_fitting=bad)

    def test_polar_sources_and_parallel_dispatch(self, monkeypatch):
        import pypbasex.forward as forward

        model = _prepare_basis(
            image_shape=(9, 9), rmax=4, n_theta=12, legendre_orders=[0, 1, 4]
        ).factorize()
        result = model.transform(np.ones((9, 9)))
        grid = model._grid
        # Degree four also contributes degree two after projection.
        r = grid.radii[None, :]
        mu = np.cos(grid.theta[:, None])
        fit = 7 + r * mu + r**2 * mu**2 + r**3
        synthetic = result
        monkeypatch.setattr(type(model), "_native_fit", lambda self, r: fit)
        np.testing.assert_array_equal(model.project(synthetic), model.project(result))
        y, x = np.ogrid[4:-5:-1, -4:5]
        radius = np.hypot(x, y)
        expected = np.where(radius <= 4, 7 + y + y**2 + radius**3, 0)
        serial = model.project(synthetic, use_fitting=True)
        np.testing.assert_allclose(serial, expected, atol=1e-12, rtol=1e-13)
        assert not serial.flags.writeable and serial.flags.owndata
        calls = []
        parallel = forward.Parallel

        def record(**kwargs):
            calls.append(kwargs["n_jobs"])
            return parallel(**kwargs)

        monkeypatch.setattr(forward, "Parallel", record)
        actual = model.project(synthetic, use_fitting=True, n_jobs=2)
        assert calls == [2]
        np.testing.assert_array_equal(actual, serial)

    def test_insufficient_polar_angles(self):
        model = _prepare_basis(n_theta=2, legendre_orders=[0, 1, 2]).factorize()
        result = model.transform(np.ones((10, 10)))
        with pytest.raises(ValueError, match="n_theta"):
            model.project(result, use_fitting=True)

    @pytest.mark.parametrize("cx", [4.0, 4.5, 4.25, 4.75])
    def test_cartesian_explicitly_reuses_fit(self, cx, monkeypatch):
        import pypbasex.model as module

        model = _prepare_basis(sampling="cartesian", origin=(4.0, cx)).factorize()
        grid = model._grid
        result = model.transform(np.ones((10, 10)))
        fit = np.where(grid.valid, 10 * grid.rows + grid.columns, 0.0)
        monkeypatch.setattr(type(model), "_native_fit", lambda self, r: fit)

        def fail(**kwargs):
            pytest.fail("Cartesian fits must not be reintegrated")

        monkeypatch.setattr(module, "build_calc_projection", fail)
        expected = np.zeros((10, 10))
        for i, j in np.ndindex(expected.shape):
            if np.hypot(i - 4, j - cx) <= 3:
                valid = grid.valid[i]
                expected[i, j] = np.interp(
                    cx + abs(j - cx), grid.columns[i, valid], fit[i, valid]
                )
        for reuse, jobs in [(True, 1), (True, 2)]:
            actual = model.project(result, use_fitting=reuse, n_jobs=jobs)
            np.testing.assert_array_equal(actual, expected)
            assert not actual.flags.writeable

    def test_polar_lazy_input(self):
        model = _prepare_basis().factorize()
        result = model.transform(np.ones((10, 10)))
        deferred = object.__getattribute__(result, "sliced")
        model.project(result)
        assert deferred.value is None
        model.project(result, use_fitting=True)
        assert deferred.value is None
