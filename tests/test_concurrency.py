"""Concurrency safety tests for basis and model lifecycle."""

import threading
from concurrent.futures import Future

import numpy as np
import pytest

from pypbasex.basis_model import PBasexBasis


def test_one_active_prepare_per_basis() -> None:
    """Multiple threads calling prepare() share one active preparation."""
    basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
    errors: list[Exception] = []
    results: list[object] = []

    def worker() -> None:
        """Invoke preparation on the shared basis and record the
        result or the raised error.
        """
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
        """Factorize the shared basis with this thread's selection
        and collect the resulting model.
        """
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
        """Transform the detector image with the shared model and
        collect this thread's result.
        """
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
        """Race to publish the shared basis at one path, recording
        success or FileExistsError.
        """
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
        """Save the ready basis to disk while the other thread factorizes it."""
        try:
            basis.save(target)
        except Exception as e:
            errors.append(e)

    def do_factorize() -> None:
        """Factorize the ready basis while the other thread saves it."""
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

    Deterministic: the leader blocks on an Event inside projection.  Waiters
    then call prepare() and block on the shared Future.  We monkeypatch
    ``Future.result`` to count how many waiters have entered blocking, then
    release the leader to fail.
    """
    import pypbasex.basis_model as bm

    basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)

    call_count = 0
    original_projection = bm.project_polar_block
    original_future_result = Future.result

    leader_block = threading.Event()
    leader_inside = threading.Event()
    waiters_blocked = 0
    waiters_cond = threading.Condition()

    def failing_projection(*args: object, **kwargs: object) -> object:
        """Block until other callers can join the preparation,
        then raise the injected error.
        """
        nonlocal call_count
        call_count += 1
        leader_inside.set()
        leader_block.wait()
        raise RuntimeError("simulated projection failure")

    def counting_result(self: Future) -> object:  # type: ignore[type-arg]
        """Count followers entering the shared Future before
        waiting for its real result.
        """
        nonlocal waiters_blocked
        with waiters_cond:
            waiters_blocked += 1
            waiters_cond.notify_all()
        return original_future_result(self)

    bm.project_polar_block = failing_projection  # type: ignore[assignment]
    bm.Future.result = counting_result  # type: ignore[assignment]

    errors: list[Exception] = []
    err_lock = threading.Lock()
    all_threads: list[threading.Thread] = []

    def waiter() -> None:
        """Call prepare as a follower and capture the exception
        propagated from the leader.
        """
        try:
            basis.prepare()
        except Exception as e:
            with err_lock:
                errors.append(e)

    try:
        # Start leader.
        leader_thread = threading.Thread(target=waiter)
        all_threads.append(leader_thread)
        leader_thread.start()

        # Wait for leader to enter projection.
        assert leader_inside.wait(timeout=2), "leader did not enter projection"

        # Start 4 waiter threads.
        waiter_threads = [threading.Thread(target=waiter) for _ in range(4)]
        all_threads.extend(waiter_threads)
        for t in waiter_threads:
            t.start()

        # Wait for all 4 waiters to enter fut.result().
        with waiters_cond:
            ok = waiters_cond.wait_for(lambda: waiters_blocked >= 4, timeout=2)
            assert ok, f"only {waiters_blocked}/4 waiters blocked"

        # Release the leader → failure propagates to all waiters.
        leader_block.set()

        for t in all_threads:
            t.join(timeout=2)
            assert not t.is_alive(), "thread did not terminate"

        # 5 errors: 1 leader + 4 waiters.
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

    Monkeypatches ``_rename_noreplace`` to verify that when the atomic
    rename fires, the temp source directory is fully populated and the
    destination does not exist.
    """
    import os as os_module

    from pypbasex._artifact_io import _rename_noreplace as _original_rename

    basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
    basis.prepare()

    # ----- Basis atomic save check -----
    target = str(tmp_path / "basis_atomic")
    rename_called = False

    def assert_rename(src: str, dst: str) -> None:
        """Inspect the staged basis at the publication boundary before
        delegating to the real rename.
        """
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
        _original_rename(src, dst)

    monkeypatch.setattr("pypbasex._artifact_io._rename_noreplace", assert_rename)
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
        """Inspect the staged model at the publication boundary before
        delegating to the real rename.
        """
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
        for fname in ("svd_u.npy", "svd_s.npy", "svd_vh.npy", "weights.npy"):
            assert os_module.path.isfile(os_module.path.join(src, fname)), (
                f"source missing {fname}"
            )
        _original_rename(src, dst)

    monkeypatch.setattr("pypbasex._artifact_io._rename_noreplace", assert_model_rename)
    assert not os_module.path.exists(model_target)
    model.save(model_target)
    assert rename_called
    assert os_module.path.isfile(os_module.path.join(model_target, "metadata.json"))


def test_two_basis_instances_save_to_same_target_one_wins(
    tmp_path,
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    """Two independent PBasexBasis instances → same target → exactly one
    succeeds, the other receives FileExistsError.  Uses a Barrier to hold
    both rename calls until both temp directories are fully written."""
    import os as os_module

    from pypbasex._artifact_io import _rename_noreplace as _original_rename

    target = str(tmp_path / "shared_basis")
    basis_a = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
    basis_b = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
    basis_a.prepare()
    basis_b.prepare()

    rename_barrier = threading.Barrier(2)

    def coordinated_rename(src: str, dst: str) -> None:
        """Wait for both basis saves to finish staging before
        allowing atomic publication.
        """

        # Both threads rendezvous before any rename executes.
        rename_barrier.wait()
        _original_rename(src, dst)

    monkeypatch.setattr("pypbasex._artifact_io._rename_noreplace", coordinated_rename)

    successes = 0
    file_errors = 0
    lock = threading.Lock()

    def worker(basis: PBasexBasis) -> None:
        """Save this basis instance to the shared target and count the race outcome."""
        nonlocal successes, file_errors
        try:
            basis.save(target)
            with lock:
                successes += 1
        except FileExistsError:
            with lock:
                file_errors += 1

    t_a = threading.Thread(target=worker, args=(basis_a,))
    t_b = threading.Thread(target=worker, args=(basis_b,))
    t_a.start()
    t_b.start()
    t_a.join(timeout=5)
    t_b.join(timeout=5)

    assert successes == 1, f"expected 1 success, got {successes}"
    assert file_errors == 1, f"expected 1 FileExistsError, got {file_errors}"
    assert os_module.path.isfile(os_module.path.join(target, "metadata.json"))


def test_two_model_instances_save_to_same_target_one_wins(
    tmp_path,
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    """Two independent PBasex instances → same target → exactly one
    succeeds, the other receives FileExistsError."""
    import os as os_module

    from pypbasex._artifact_io import _rename_noreplace as _original_rename

    target = str(tmp_path / "shared_model")
    basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
    basis.prepare()
    model_a = basis.factorize()
    model_b = basis.factorize()

    rename_barrier = threading.Barrier(2)

    def coordinated_rename(src: str, dst: str) -> None:
        """Wait for both model saves to finish staging before
        allowing atomic publication.
        """
        rename_barrier.wait()
        _original_rename(src, dst)

    monkeypatch.setattr("pypbasex._artifact_io._rename_noreplace", coordinated_rename)

    successes = 0
    file_errors = 0
    lock = threading.Lock()

    def worker(model: object) -> None:
        """Save this model instance to the shared target and count the race outcome."""
        nonlocal successes, file_errors
        try:
            model.save(target)  # type: ignore[union-attr]
            with lock:
                successes += 1
        except FileExistsError:
            with lock:
                file_errors += 1

    t_a = threading.Thread(target=worker, args=(model_a,))
    t_b = threading.Thread(target=worker, args=(model_b,))
    t_a.start()
    t_b.start()
    t_a.join(timeout=5)
    t_b.join(timeout=5)

    assert successes == 1, f"expected 1 success, got {successes}"
    assert file_errors == 1, f"expected 1 FileExistsError, got {file_errors}"
    assert os_module.path.isfile(os_module.path.join(target, "metadata.json"))


def test_one_physical_load_for_same_order_two_callers(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Two threads requesting the same order must trigger exactly one physical load."""
    import pypbasex.basis_model as bm

    basis = PBasexBasis(
        (10, 10), legendre_orders=[0, 2], rmax=3, n_theta=4, radial_step=2
    )
    basis.prepare()
    target = str(tmp_path / "concurrent_order_basis")
    basis.save(target)

    loaded = PBasexBasis.load(target)
    # Instrument load_npz to count actual disk reads
    original_load_npz = bm.load_npz
    load_count_lock = threading.Lock()
    physical_loads: list[str] = []

    def instrumented_load_npz(fname: str) -> object:
        """Count physical CSR reads so concurrent access to one order can
        be distinguished from cache hits.
        """
        with load_count_lock:
            physical_loads.append(fname)
        return original_load_npz(fname)

    monkeypatch.setattr(bm, "load_npz", instrumented_load_npz)

    barrier = threading.Barrier(2)
    errors: list[Exception] = []

    def worker() -> None:
        """Request the same projected order as the other thread and
        record the array or exception.
        """
        try:
            barrier.wait()
            loaded.factorize(legendre_orders=[0])
        except Exception as e:
            errors.append(e)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert len(errors) == 0, f"errors: {errors}"
    assert len(physical_loads) == 1, (
        f"expected 1 physical load, got {len(physical_loads)}"
    )


def test_concurrent_physical_loads_for_different_orders(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Two threads loading different orders must both perform physical loads."""
    import pypbasex.basis_model as bm

    basis = PBasexBasis(
        (10, 10), legendre_orders=[0, 2], rmax=3, n_theta=4, radial_step=2
    )
    basis.prepare()
    target = str(tmp_path / "diff_order_basis")
    basis.save(target)

    loaded = PBasexBasis.load(target)
    original_load_npz = bm.load_npz
    load_count_lock = threading.Lock()
    physical_loads: list[str] = []

    def instrumented_load_npz(fname: str) -> object:
        """Count and synchronize physical CSR reads so distinct
        orders must load concurrently.
        """
        with load_count_lock:
            physical_loads.append(fname)
        return original_load_npz(fname)

    monkeypatch.setattr(bm, "load_npz", instrumented_load_npz)

    errors: list[Exception] = []

    def worker(order_subset: list[int]) -> None:
        """Request this thread's projected order and collect any
        error from concurrent loading.
        """
        try:
            loaded.factorize(legendre_orders=order_subset)
        except Exception as e:
            errors.append(e)

    t0 = threading.Thread(target=worker, args=([0],))
    t2 = threading.Thread(target=worker, args=([2],))
    t0.start()
    t2.start()
    t0.join(timeout=5)
    t2.join(timeout=5)

    assert len(errors) == 0, f"errors: {errors}"
    assert len(physical_loads) == 2, (
        f"expected 2 physical loads, got {len(physical_loads)}"
    )


def test_preserve_loaded_orders_when_another_order_fails(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """One order failing to load must not discard already-loaded orders."""

    basis = PBasexBasis(
        (10, 10), legendre_orders=[0, 2], rmax=3, n_theta=4, radial_step=2
    )
    basis.prepare()
    target = str(tmp_path / "partial_fail_basis")
    basis.save(target)

    loaded = PBasexBasis.load(target)
    # Load order 0 first
    loaded._load_order(0)
    assert 0 in loaded._projected_loaded

    # Now simulate failure by monkeypatching load_npz to raise for order 2
    import pypbasex.basis_model as bm

    original_load_npz = bm.load_npz

    def failing_load_npz(fname: str) -> object:
        """Raise on the order-two file while delegating other reads to SciPy."""
        if "order_2" in fname:
            from pypbasex.errors import PBasexArtifactIntegrityError

            raise PBasexArtifactIntegrityError(f"simulated load failure for {fname}")
        return original_load_npz(fname)

    monkeypatch.setattr(bm, "load_npz", failing_load_npz)

    from pypbasex.errors import PBasexArtifactIntegrityError

    with pytest.raises(PBasexArtifactIntegrityError):
        loaded._load_order(2)

    # Order 0 should still be loaded
    assert 0 in loaded._projected_loaded, (
        "order 0 should remain loaded after order 2 failure"
    )


def test_concurrent_prepare_creates_only_leader_reporter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that concurrent prepare callers share a single progress
    reporter created by the leader.
    """
    import pypbasex.basis_model as basis_module

    basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=1)
    created: list[object] = []
    created_lock = threading.Lock()

    class Reporter:
        """Provide an inert progress context whose creation can
        be counted across threads.
        """

        def __enter__(self) -> "Reporter":
            """Return this inert reporter to the caller's preparation context."""
            return self

        def __exit__(self, *args: object) -> bool:
            """Let any error from preparation propagate to the concurrent caller."""
            return False

        def advance(self, completed: int) -> None:
            """Accept a column count without recording it in the
            leader-election test.
            """
            return None

    def factory(*args: object, **kwargs: object) -> Reporter:
        """Create an inert reporter and record the factory call
        for the shared preparation.
        """
        reporter = Reporter()
        with created_lock:
            created.append(reporter)
        return reporter

    monkeypatch.setattr(basis_module, "_make_progress_reporter", factory)
    threads = [
        threading.Thread(target=basis.prepare, kwargs={"progress": True})
        for _ in range(5)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(created) == 1


def test_concurrent_transforms_perform_one_physical_load_per_order(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two concurrent transforms on a loaded model run one load_npz per order."""
    import threading

    import scipy.sparse

    from pypbasex.model import PBasex

    basis = PBasexBasis(
        (10, 10), legendre_orders=[0, 2], rmax=3, n_theta=4, radial_step=2
    ).prepare()
    model = basis.factorize()
    target = tmp_path / "model"
    model.save(target)
    loaded = PBasex.load(target)

    physical_loads: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(2)
    errors: list[Exception] = []
    original_load = scipy.sparse.load_npz

    def recording_load(path: str) -> object:
        """Count physical file loads under the lock before delegating to SciPy."""
        with lock:
            physical_loads.append(path)
        return original_load(path)

    monkeypatch.setattr(scipy.sparse, "load_npz", recording_load)

    def do_transform() -> None:
        """Transform the test image on a shared artifact-backed
        model and collect the outcome.
        """
        try:
            barrier.wait()
            loaded.project(
                loaded.transform(np.ones((10, 10)), progress=False), mode="polared"
            )
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=do_transform)
    t2 = threading.Thread(target=do_transform)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert errors == []
    assert len(physical_loads) == loaded.legendre_orders.size


def test_prepare_leader_n_jobs_controls_shared_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that a serial prepare leader controls the shared work when
    a follower requests parallelism.
    """
    basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
    leader_inside = threading.Event()
    release_leader = threading.Event()
    waiter_inside = threading.Event()
    paths: list[str] = []
    results: list[PBasexBasis] = []
    errors: list[Exception] = []
    original_serial = PBasexBasis._prepare_serial
    original_result = Future.result

    def blocking_serial(
        self: PBasexBasis,
        *,
        on_columns_completed,
    ):
        """Pause the leader in serial preparation so the follower
        can request the same basis.
        """
        paths.append("serial")
        leader_inside.set()
        assert release_leader.wait(timeout=2)
        return original_serial(
            self,
            on_columns_completed=on_columns_completed,
        )

    def forbidden_parallel(self: PBasexBasis, **kwargs):
        """Signal a test failure if the follower starts a
        second, parallel preparation.
        """
        paths.append("parallel")
        raise AssertionError("waiter started a second preparation")

    def signaling_result(self: Future, timeout=None):
        """Signal that the follower reached the shared Future, then
        obtain the leader's result.
        """
        waiter_inside.set()
        return original_result(self, timeout)

    monkeypatch.setattr(PBasexBasis, "_prepare_serial", blocking_serial)
    monkeypatch.setattr(PBasexBasis, "_prepare_parallel", forbidden_parallel)
    monkeypatch.setattr(Future, "result", signaling_result)

    def worker(n_jobs: int) -> None:
        """Call prepare with this thread's worker count and collect the outcome."""
        try:
            results.append(basis.prepare(n_jobs=n_jobs))
        except Exception as exc:
            errors.append(exc)

    leader = threading.Thread(target=worker, args=(1,))
    waiter = threading.Thread(target=worker, args=(2,))
    leader.start()
    assert leader_inside.wait(timeout=2)
    waiter.start()
    assert waiter_inside.wait(timeout=2)
    release_leader.set()
    leader.join(timeout=2)
    waiter.join(timeout=2)

    assert not errors
    assert paths == ["serial"]
    assert results == [basis, basis]
