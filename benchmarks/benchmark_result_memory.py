"""Measure retained allocations and peak process RSS on macOS or Linux."""

import argparse
import json
import resource
import sys
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from pypbasex import PBasex, PBasexBasis, tools


def measure(size: int, compressed: bool = True) -> None:
    """Emit cumulative peak RSS, live traced MiB and elapsed ms per stage."""
    tracemalloc.start()

    def stage(label, fn):
        start = perf_counter()
        value = fn()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(
            json.dumps(
                dict(
                    stage=label,
                    ms=round((perf_counter() - start) * 1000, 3),
                    peak_rss_mib=rss / (2**20 if sys.platform == "darwin" else 1024),
                    live_mib=tracemalloc.get_traced_memory()[0] / 2**20,
                )
            )
        )
        return value

    image = np.random.default_rng(13).poisson(100, (size, size))
    basis = stage(
        "prepare",
        lambda: PBasexBasis(image.shape, legendre_orders=range(5)).prepare(
            compressed=compressed, progress=False
        ),
    )
    model = stage("factorize", lambda: basis.factorize(progress=False))
    f = model.factors
    keep = f.s > np.finfo(float).eps * max(len(f.weights), f.vh.shape[1]) * f.s[0]
    print(
        json.dumps(dict(rows=f.u.shape[0], columns=f.vh.shape[1], rank=int(keep.sum())))
    )

    def spectra(m=model):
        result = m.transform(image, progress=False)
        _ = result.intensity, result.beta
        return result

    def with_slices():
        result = spectra()
        _ = result.sliced, result.sliced_polar
        return result

    full = stage("full", with_slices)
    del full
    stage("warmup", spectra)
    results = []
    for count in (1, 10, 100):
        stage(
            str(count),
            lambda: results.extend(spectra() for _ in range(count - len(results))),
        )
    sample = results[0]
    print(
        json.dumps(
            {
                k: getattr(sample, k).nbytes
                for k in ("original", "sampled_input", "harmonics", "coefficients")
            }
        )
    )
    stage("first fitted image", lambda: model.project(results[0], mode="polared"))
    stage("first slice", lambda: results[0].sliced)
    del sample
    results.clear()

    left, right = spectra(), spectra()
    reports = (
        stage("stream 1", left.compute_uncertainty),
        stage("stream 2", right.compute_uncertainty),
    )
    stage("pair", lambda: tools.pecd.paired_process(left, right, uncertainty=reports))
    with TemporaryDirectory() as root:
        stage("save", lambda: model.save(root + "/model"))
        print(
            json.dumps(
                dict(
                    model_bytes=sum(
                        p.stat().st_size for p in Path(root).rglob("*") if p.is_file()
                    )
                )
            )
        )
        loaded = stage("load", lambda: PBasex.load(root + "/model"))
        stage("loaded first", lambda: spectra(loaded))
        stage("loaded warm", lambda: spectra(loaded))
        stage("QR warm", spectra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=65)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    measure(args.size, not args.native)
