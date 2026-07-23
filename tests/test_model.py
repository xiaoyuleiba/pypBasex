"""Tests for the factorized PBasex model."""

import numpy as np
import pytest

from pypbasex.basis_model import PBasexBasis
from pypbasex.model import PBasex
from pypbasex.result import PBasexResult


def _prepare_basis(**kwargs: object) -> PBasexBasis:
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
    def test_model_created_via_factorize(self) -> None:
        basis = _prepare_basis()
        model = basis.factorize()
        assert isinstance(model, PBasex)
        assert model.sampling == "polar"

    def test_model_is_immutable(self) -> None:
        basis = _prepare_basis()
        model = basis.factorize()
        with pytest.raises(AttributeError, match="immutable"):
            model.sampling = "cartesian"

    def test_model_owns_svd_factors_and_weights(self) -> None:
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


class TestPBasexTransform:
    def test_transform_returns_pbasexresult(self) -> None:
        basis = _prepare_basis()
        model = basis.factorize()
        result = model.transform(np.ones((10, 10)))
        assert isinstance(result, PBasexResult)

    def test_transform_with_rcond(self) -> None:
        basis = _prepare_basis()
        model = basis.factorize()
        result_default = model.transform(np.ones((10, 10)))
        result_trunc = model.transform(np.ones((10, 10)), rcond=0.5)
        assert result_default.coefficients.shape == result_trunc.coefficients.shape

    def test_transform_with_reconstruct(self) -> None:
        basis = _prepare_basis()
        model = basis.factorize()
        result = model.transform(np.ones((10, 10)), reconstruct=True)
        assert result.reconstructed is not None
        assert result.reconstructed.shape == (10, 10)

    def test_transform_rejects_wrong_shape_image(self) -> None:
        basis = _prepare_basis(image_shape=(10, 10))
        model = basis.factorize()
        with pytest.raises(ValueError, match="shape"):
            model.transform(np.ones((8, 8)))

    def test_transform_polar_and_cartesian(self) -> None:
        for sampling in ("polar", "cartesian"):
            basis = _prepare_basis(sampling=sampling)
            model = basis.factorize()
            result = model.transform(np.ones((10, 10)))
            assert result.coefficients.shape[0] == 2

    def test_transform_float32_end_to_end(self) -> None:
        basis = _prepare_basis(dtype=np.float32)
        model = basis.factorize()
        result = model.transform(np.ones((10, 10), dtype=np.float32))
        assert result.coefficients.dtype == np.float32

    def test_transform_preserves_weight_immutability(self) -> None:
        basis = _prepare_basis()
        model = basis.factorize()
        result1 = model.transform(np.ones((10, 10)))
        result2 = model.transform(np.ones((10, 10)))
        np.testing.assert_array_equal(result1.coefficients, result2.coefficients)

    def test_model_does_not_retain_projected_basis(self) -> None:
        basis = _prepare_basis()
        model = basis.factorize()
        assert not hasattr(model, "_projected")


class TestPBasexValidation:
    @pytest.mark.parametrize(
        ("image", "keywords", "error", "match"),
        [
            (np.ones((8, 8)), {}, ValueError, "shape"),
            (np.ones((10, 10)), {"rcond": -1.0}, ValueError, "rcond"),
            (np.ones((10, 10)), {"reconstruct": 1}, TypeError, "reconstruct"),
        ],
    )
    def test_invalid_transform_rejected(
        self,
        image: np.ndarray,
        keywords: dict[str, object],
        error: type[Exception],
        match: str,
    ) -> None:
        basis = _prepare_basis()
        model = basis.factorize()
        with pytest.raises(error, match=match):
            model.transform(image, **keywords)


class TestPBasexPersistence:
    """Tests for model save() and load()."""

    def test_model_save_load_round_trip_compressed(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "test_model")
        model.save(target, compression="compressed")
        loaded = PBasex.load(target)
        result = loaded.transform(np.ones((10, 10)))
        assert result.coefficients.shape[0] == 2

    def test_model_save_load_round_trip_uncompressed(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "test_model")
        model.save(target, compression="uncompressed")
        loaded = PBasex.load(target)
        result = loaded.transform(np.ones((10, 10)))
        assert result.coefficients.shape[0] == 2

    def test_model_save_default_compression(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "test_model")
        model.save(target)
        loaded = PBasex.load(target)
        assert loaded is not None

    def test_model_is_self_contained(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "test_model")
        model.save(target)
        del basis
        del model
        loaded = PBasex.load(target)
        result = loaded.transform(np.ones((10, 10)))
        assert result.coefficients.shape[0] == 2

    def test_model_save_rejects_existing(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "test_model")
        model.save(target)
        with pytest.raises(FileExistsError):
            model.save(target)

    def test_model_load_rejects_missing(self) -> None:
        with pytest.raises(FileNotFoundError):
            PBasex.load("/nonexistent/model")

    def test_model_transform_after_load(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        basis = _prepare_basis()
        model = basis.factorize()
        target = str(tmp_path / "test_model")
        model.save(target)
        loaded = PBasex.load(target)
        orig = model.transform(np.ones((10, 10)))
        reloaded = loaded.transform(np.ones((10, 10)))
        np.testing.assert_allclose(orig.coefficients, reloaded.coefficients)
