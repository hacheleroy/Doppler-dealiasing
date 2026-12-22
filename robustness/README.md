# Tissue motion and Doppler uncertainty

The [original timing experiment](../results/metrics.csv) assumes that all tissue at one pixel moves at one speed. This extension asks what happens when tissue velocities have a distribution. All results use **simulated complex IQ**, before wall filtering.

At 4 mm/s tissue velocity standard deviation and 30 dB tissue-to-blood power, the rank-one model chose the correct order in 16.9% of packets despite a mean confidence of 99.0%. Integrating over width and power raised accuracy to 75.1% and brought mean confidence down to 76.5%.

![RMSE, alias accuracy and interval coverage over six levels of tissue spread](output/dispersion.png)

## Run on CPU

From the repository root in a Python 3.12 environment, run

```sh
python -m pip install -r robustness/requirements.txt
JOBS=5 sh robustness/run.sh
```

The runner defaults to two processes. It writes only to `robustness/output/`. It generates the packet arrays locally, runs five tests, computes paired intervals and rebuilds the three figures in PNG and PDF. Allow about two minutes on the five-worker test machine. To run the tests alone, use `cd robustness && python -m unittest -v`. To run only one setting, use `python robustness/spectra.py w4`. The complete analysis requires all settings. To rebuild the [article](../docs/main.pdf), run `cd docs && pdflatex main.tex && pdflatex main.tex`.

## Design

The original 512-packet experiment is replayed separately as `original`. All 30 original settings were reproduced before the extension. The new cases use 2,048 packets each, 16 pulses alternating between 4 and 4.5 kHz, a 5 MHz carrier and a 20 dB blood SNR. Blood velocities are uniform on [−2, 2] m/s except for the radial profile. Inference uses the original 2,001 velocities and 0.616 m/s order spacing. Blood coherence is 2 ms unless specified. Each estimator sees the same packets. The first 17 settings share innovations (seed 22122026). The last two share a fresh seed (22122999). Do not pool settings as independent samples.

The [likelihood](spectra.py) integrates complex Gaussian amplitudes analytically. A continuous Gaussian velocity spectrum multiplies the coherent tissue covariance at lag d by exp(−(4π f₀ σ d / c)² / 2). At zero width this reduces to rank one. The likelihood includes the log determinant of each candidate covariance. The nuisance parameters are summed on **finite grids**, with equal weight per tuple.

| Model | Assumptions |
|---|---|
| stationary | Fixed tissue, 30 dB |
| rank1 | One speed per packet, averaged over −8, 0, +8 mm/s in inference |
| width | Same means plus Gaussian SD of 0, 1, 2, 4, 8 or 16 mm/s at 30 dB |
| joint | Same means and widths with powers of 20, 30 or 40 dB |
| given | Fixed nominal Gaussian width and true power when on grid. This control can still have the wrong shape, mean or blood coherence. |
| extended | Exploratory model added after the stress tests. Also allows Gaussian SD 24 or 32 mm/s, Lorentzian half-widths 0.1, 0.3 or 1 mm/s, and blood coherence of 1 or 2 ms. The 198 equally weighted tuples imply unequal prior mass for the two families. Run on the ten settings in EXTRA. |
| tailknown | Correct Lorentzian shape, width and power for the fixed tail test, averaging over the three tissue means |

| Cases | Tissue simulation unless otherwise noted |
|---|---|
| w0, w1, w2, w4, w8, w16 | Gaussian SD in mm/s, 30 dB. Tissue mean drawn uniformly from −8, 0, +8 mm/s. |
| weak, strong, offgrid | SD 4 at 20 dB, 4 at 40 dB, 6 at 35 dB, respectively |
| continuous, drift | As w4 with a continuous uniform mean from −8 to +8 mm/s or a linear velocity change of 16 mm/s across the packet |
| two_lobes | Two equally weighted Gaussian lobes at ±√15 mm/s around the mean, each with SD 1 mm/s |
| tail | Lorentzian at 30 dB with the same correlation magnitude at 1 ms as w4. Its half-width at half maximum is about 0.326 mm/s. It has no finite SD. |
| wide, short_tau | Gaussian SD 24 mm/s at 30 dB, or w4 with 1 ms blood coherence |
| mixture | Independent uniform draws from the joint width and power grids |
| profile | As w4 with independent uniform normalized radii and prescribed axial velocity 1.4 (1 − (r/R)²) m/s |
| new_gauss, new_lorentz | Fresh draws of tissue mean between ±12 mm/s, power from 20 to 40 dB, blood coherence from 1 to 2 ms, all uniform. Gaussian SD uniform over 0–16 mm/s or Lorentzian half-width log-uniform over 0.1–1 mm/s. |

## What the uncertainty means

![Order reliability in fresh Gaussian and Lorentzian simulations](output/calibration.png)

The expanded model covered 95.0% of true velocities in the fresh Lorentzian test. Mean interval width reached 3.519 m/s over a 4 m/s search range. Only 23.5% of selected orders were correct. High coverage alone cannot establish velocity resolution.

![Velocity and local error by normalized radius, with the outer tenth highlighted](output/profile.png)

Near the wall, bias fell in magnitude from 0.147 to 0.016 m/s. The paired interval for the RMSE change spans zero. All near-wall velocities are in order zero, so a model biased toward zero can appear accurate on order alone. This independent-pixel experiment cannot establish wall shear stress accuracy.

## Inspect the results

- [Metrics](output/metrics.csv) report posterior mean RMSE, signed bias, error along the true direction, MAP RMSE, order accuracy and probability scores, and central interval coverage and width. Speeds are in m/s. Proportions are fractions. The pass columns count packets above each confidence threshold and score those retained. Empty conditional accuracy denotes no retained packets.
- [Paired differences](output/paired.csv) use model minus reference, with 2,000 bootstrap draws of packets per setting. Intervals quantify simulation variability without multiple-comparison adjustment.
- [Regional errors](output/regions.csv) split absolute velocity at 0.1 and 1 m/s, or normalized radius at 0.25 and 0.9 in the profile.
- [Order calibration](output/reliability.csv) uses eight equal-count bins per model sorted by maximum order probability.
- Local NPZ arrays store truth, posterior summaries and per-packet scores. Negative width in new_lorentz encodes half-width. In tail the recorded 4 mm/s denotes the matched Gaussian comparator. Regenerate IQ using `synth(case)` in spectra.py.
