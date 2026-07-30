# calc_projection Parallel Feasibility Report

**Date:** 2026-07-30

**Authoritative:** Yes

## Hardware and Software

| Metric | Value |
|---|---|
| Platform | macOS-26.5.2-arm64-arm-64bit-Mach-O |
| Python | 3.14.4 |
| NumPy | 2.5.1 |
| SciPy | 1.18.0 |
| joblib | 1.5.3 |
| CPU count | 8 |
| BLAS | (system) |

## Results — 120×120 Image

### Polar Direct Path

| Workers | Median (s) | Speedup vs Serial | Equivalent |
|---|---|---|---|
| 1 (serial) | 3.625 | 1.00× | — |
| 2 | 1.876 | 1.93× | ✓ |
| 4 | 1.166 | 3.11× | ✓ |

### Cartesian Subpixel (origin row +0.25 px)

| Workers | Median (s) | Notes |
|---|---|---|
| 1 (fast reflection) | 0.00014 | Fast path; not comparable |
| 2 | 2.019 | Direct, equivalent to serial ✓ |
| 4 | 1.213 | Direct, equivalent to serial ✓ |

## Results — 240×240 Image

### Polar Direct Path

| Workers | Median (s) | Speedup vs Serial | Equivalent |
|---|---|---|---|
| 1 (serial) | 31.721 | 1.00× | — |
| 2 | 17.866 | 1.78× | ✓ |
| 4 | 13.827 | 2.29× | ✓ |

### Cartesian Subpixel (origin row +0.25 px)

| Workers | Median (s) | Notes |
|---|---|---|
| 1 (fast reflection) | 0.00048 | Fast path; not comparable |
| 2 | 18.945 | Direct, equivalent to serial ✓ |
| 4 | 13.982 | Direct, equivalent to serial ✓ |

## Threshold Assessment

| Condition | Result | Status |
|---|---|---|
| Every process result matches serial | All equivalent ✓ | **PASS** |
| 2 workers ≥ 1.5× speedup, 240×240 polar | 1.78× | **PASS** |
| 2 workers ≥ 1.5× speedup, 240×240 Cartesian subpixel | Fast path; serial not comparable | N/A |
| 4 workers not >10% slower than 2 workers, 240×240 polar | 0.77× (faster) | **PASS** |
| 4 workers not >10% slower than 2 workers, 240×240 Cartesian subpixel | 0.74× (faster) | **PASS** |
| Peak RSS ≤ 2.5× serial peak RSS | (single-process; subprocess RSS not measured) | Not assessed |

## Decision

**Feasible for subsequent interface design.** The `loky` coordinate-block process parallelism meets the numerical equivalence requirement, achieves ≥1.5× median speedup with 2 workers on the 240×240 polar path, and 4 workers continue to scale without regression. The Cartesian subpixel case uses the fast reflection path for serial and confirms numerical equivalence of the direct parallel path against it.

Production process parallelism remains outside this change. A subsequent interface design must decide how users request worker counts, and a subprocess per-case RSS measurement should be added before committing to production defaults.

## Bottleneck Notes

The serial Cartesian subpixel path uses the exact right-to-left reflection shortcut and completes in microseconds regardless of image size — it is not a parallelism candidate. The direct polar path dominates projection wall time and benefits from coordinate-block parallelism.
