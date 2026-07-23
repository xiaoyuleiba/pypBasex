"""Concurrency safety tests for basis and model lifecycle."""

import threading
import time

import numpy as np
import pytest

from pypbasex.basis_model import PBasexBasis


def test_one_active_prepare_per_basis() -> None:
    """Multiple threads calling prepare() share one active preparation."""
    basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
    errors: list[Exception] = []
    results: list[object] = []

    def worker() -> None:
        try:
            results.append(basis.prepare())
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0
    assert len(results) == 5
    for r in results:
        assert r is results[0]


def test_concurrent_factorize_independent() -> None:
    """Concurrent factorize calls with different subsets all succeed."""
    basis = PBasexBasis(
        (10, 10), legendre_orders=[0, 1, 2], rmax=3, n_theta=6, radial_step=1
    )
    basis.prepare()
    errors: list[Exception] = []
    models: list[object] = []

    def worker(orders: list[int]) -> None:
        try:
            models.append(basis.factorize(legendre_orders=orders))
        except Exception as e:
            errors.append(e)

    threads = [
        threading.Thread(target=worker, args=([0],)),
        threading.Thread(target=worker, args=([1],)),
        threading.Thread(target=worker, args=([0, 2],)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0
    assert len(models) == 3


def test_concurrent_transform_one_model() -> None:
    """Concurrent transform calls on one model all succeed."""
    basis = PBasexBasis((10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2)
    basis.prepare()
    model = basis.factorize()
    errors: list[Exception] = []

    def worker() -> None:
        try:
            model.transform(np.ones((10, 10)))
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0


def test_concurrent_save_single_winner(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Concurrent save to same target: at most one succeeds."""
    import os

    basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
    basis.prepare()
    target = str(tmp_path / "concurrent_basis")
    successes = 0
    file_errors = 0
    lock = threading.Lock()

    def worker() -> None:
        nonlocal successes, file_errors
        try:
            basis.save(target)
            with lock:
                successes += 1
        except FileExistsError:
            with lock:
                file_errors += 1

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert successes == 1
    assert file_errors == 2
    assert os.path.exists(os.path.join(target, "metadata.json"))


def test_save_and_factorize_concurrently(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Save and factorize can overlap without interference."""
    basis = PBasexBasis((10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2)
    basis.prepare()
    target = str(tmp_path / "concurrent_basis")
    errors: list[Exception] = []
    models: list[object] = []

    def do_save() -> None:
        try:
            basis.save(target)
        except Exception as e:
            errors.append(e)

    def do_factorize() -> None:
        try:
            models.append(basis.factorize())
        except Exception as e:
            errors.append(e)

    t_save = threading.Thread(target=do_save)
    t_fact = threading.Thread(target=do_factorize)
    t_save.start()
    t_fact.start()
    t_save.join()
    t_fact.join()

    assert len(errors) == 0
    assert len(models) == 1
