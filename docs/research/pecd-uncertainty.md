# Paired PECD uncertainty under unequal exposures

Run `uv run --locked python benchmarks/validate_pecd.py --trials 10000`.
The [synthetic example](../manual/examples/spectra.py) projects a Gaussian
shell at 6 px with FWHM 2 px and coefficients (1, ±0.2, 0.3, ∓0.08).
The two amplitudes are 1000 and 500. The detector center is (12,12) px
in (row,column) order. The second experiment multiplies both means by
0.001. Each experiment resets NumPy's default RNG to seed 3132.

The analytic calculation passes the two mean images to the public API.
Each simulation draws independent Poisson pixels, divides each image by
its own random detector total, then multiplies by a matrix built from
625 unit impulses. This reference shares the nominal linear inversion
but uses neither the analytical covariance implementation nor the paired
ratio routine. For odd degrees 1 and 3, with C the covariance of the two
ratios at one radius,

$$
q=2\beta_1-\beta_3/2,\qquad V(q)=4C_{11}+C_{33}/4-2C_{13}.
$$

The pull is (estimate − estimate at mean counts) / analytic SD.
Coverage is the fraction with absolute pull at most 1.96. SDs are fixed
at the mean images, so this checks propagation, not per-draw estimated
intervals. Ratios below divide analytic SD by empirical SD (ddof 1).

| Scale | Radius (px) | Quantity | Analytic SD | Empirical SD | Ratio | Pull mean | Pull SD | Coverage |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 6 | β1 | .002469 | .002498 | .9884 | .0117 | 1.0117 | .9525 |
| 1 | 6 | β3 | .003926 | .003936 | .9974 | .0014 | 1.0026 | .9502 |
| 1 | 6 | q | .005622 | .005709 | .9848 | .0098 | 1.0155 | .9500 |
| 1 | 9 | q | .35858 | .36663 | .9780 | −.0105 | 1.0225 | .9439 |
| .001 | 6 | q | .17779 | .17819 | .9978 | −.0114 | 1.0022 | .9490 |
| .001 | 9 | q | 11.339 | 268.897 | .0422 | .1481 | 23.714 | .9004 |

At full exposure and 6 px, analytic and empirical C13 were −1.6853e−6
and −1.8806e−6. The low-count 9 px denominator can approach zero. The
corresponding empirical C13 of −4259 versus predicted −11.18 is dominated
by extreme ratios. Its magnitude is unstable across draws. Inspect the
isotropic signal and its uncertainty before interpreting any ratio.
CI checks the high-signal shell only, with tolerances scaling as the
inverse square root of the trial count. These results concern the given
synthetic experiment and independent exposures.
