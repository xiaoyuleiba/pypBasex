"""Concurrency safety tests for basis and model lifecycle."""

import threading
from concurrent.futures import Future

import numpy as np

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


def test_concurrent_prepare_shares_failure() -> None:
    """All waiters in a failed prepare cohort receive the SAME exception.

    Deterministic: the leader blocks on an Event inside projection.  Four
    waiters then call prepare() and block on the shared Future.  We
    monkeypatch ``Future.result`` on the waiter side to count how many
    waiters have entered blocking, then release the leader to fail.
    """
    import pypbasex.basis_model as bm

    basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)

    call_count = 0
    original_projection = bm.project_polar_block
    original_future_result = Future.result

    # Leader blocks inside projection until released.
    leader_block = threading.Event()
    # Leader signals when it has entered projection.
    leader_inside = threading.Event()
    # Count of waiters that have entered fut.result().
    waiters_blocked = 0
    waiters_cond = threading.Condition()

    def failing_projection(*args: object, **kwargs: object) -> object:
        nonlocal call_count
        call_count += 1
        leader_inside.set()
        leader_block.wait()
        raise RuntimeError("simulated projection failure")

    def counting_result(self: Future) -> object:  # type: ignore[type-arg]
        nonlocal waiters_blocked
        with waiters_cond:
            waiters_blocked += 1
            waiters_cond.notify_all()
        return original_future_result(self)

    bm.project_polar_block = failing_projection  # type: ignore[assignment]
    bm.Future.result = counting_result  # type: ignore[assignment]

    errors: list[Exception] = []
    err_lock = threading.Lock()

    def waiter() -> None:
        try:
            basis.prepare()
        except Exception as e:
            with err_lock:
                errors.append(e)

    try:
        # Start leader.
        leader_thread = threading.Thread(target=waiter)
        leader_thread.start()

        # Wait for leader to enter projection and create the Future.
        leader_inside.wait()
        for _ in range(100):
            if basis._prepare_inflight is not None:
                break
            threading.Event().wait(0.001)
        assert basis._prepare_inflight is not None

        # Start 4 waiter threads.
        waiter_threads = [threading.Thread(target=waiter) for _ in range(4)]
        for t in waiter_threads:
            t.start()

        # Wait for all 4 waiters to enter fut.result().
        with waiters_cond:
            while waiters_blocked < 4:
                waiters_cond.wait(timeout=2)

        # Release the leader → failure propagates to all waiters.
        leader_block.set()

        leader_thread.join(timeout=2)
        for t in waiter_threads:
            t.join(timeout=2)

        # Assertions.
        assert len(errors) == 5, f"expected 5 errors, got {len(errors)}"
        assert call_count == 1, f"expected 1 projection call, got {call_count}"
        for e in errors:
            assert isinstance(e, RuntimeError)
            assert "simulated projection failure" in str(e)
        assert basis._state is bm._BasisState.CONFIGURED
        assert basis._prepare_inflight is None

        # Fresh retry must succeed.
        bm.project_polar_block = original_projection  # type: ignore[assignment]
        bm.Future.result = original_future_result  # type: ignore[assignment]
        result = basis.prepare()
        assert result._state is bm._BasisState.READY
    finally:
        leader_block.set()
        bm.project_polar_block = original_projection  # type: ignore[assignment]
        bm.Future.result = original_future_result  # type: ignore[assignment]


def test_save_atomic_observer_never_sees_empty_target(
    tmp_path,
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    """Observers never see an empty or partial target during save.

    Monkeypatches os.rename to verify that when the rename fires, the temp
    source directory is fully populated and the destination does not exist.
    """
    import os as os_module

    basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
    basis.prepare()

    # ----- Basis atomic save check -----
    target = str(tmp_path / "basis_atomic")
    rename_called = False
    original_rename = os_module.rename

    def assert_rename(src: str, dst: str) -> None:
        nonlocal rename_called
        rename_called = True
        # Before rename, dst must NOT exist (never an empty partial target).
        assert not os_module.path.exists(dst), f"dst {dst} must not exist before rename"
        # The temp source must be fully populated.
        assert os_module.path.isfile(os_module.path.join(src, "metadata.json")), (
            "source missing metadata.json"
        )
        assert os_module.path.isdir(os_module.path.join(src, "sampling_grid")), (
            "source missing sampling_grid"
        )
        assert os_module.path.isdir(os_module.path.join(src, "projected")), (
            "source missing projected"
        )
        original_rename(src, dst)

    monkeypatch.setattr(os_module, "rename", assert_rename)
    assert not os_module.path.exists(target)
    basis.save(target)
    assert rename_called
    # After save, target is complete.
    assert os_module.path.isfile(os_module.path.join(target, "metadata.json"))

    # ----- Model atomic save check -----
    model = basis.factorize()
    model_target = str(tmp_path / "model_atomic")
    rename_called = False

    def assert_model_rename(src: str, dst: str) -> None:
        nonlocal rename_called
        rename_called = True
        assert not os_module.path.exists(dst)
        assert os_module.path.isfile(os_module.path.join(src, "metadata.json")), (
            "source missing metadata.json"
        )
        assert os_module.path.isdir(os_module.path.join(src, "sampling_grid")), (
            "source missing sampling_grid"
        )
        # Model artifact: svd factors and weights must exist.
        for fname in ("svd_u.npz", "svd_s.npz", "svd_vh.npz", "weights.npy"):
            assert os_module.path.isfile(os_module.path.join(src, fname)), (
                f"source missing {fname}"
            )
        original_rename(src, dst)

    monkeypatch.setattr(os_module, "rename", assert_model_rename)
    assert not os_module.path.exists(model_target)
    model.save(model_target)
    assert rename_called
    assert os_module.path.isfile(os_module.path.join(model_target, "metadata.json"))
