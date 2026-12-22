# Doppler dealiasing from short ultrasound ensembles

**22 December 2026 · Single-pixel synthetic benchmark.** Changing only the sampling schedule from uniform 4 kHz to alternating 4 and 4.5 kHz raised alias-order accuracy from 15.8% to 85.7% in 512 paired 16-pulse packets. The change was +69.9 percentage points (95% paired bootstrap interval +65.2 to +74.6, 5,000 resamples). The simulated timing, model and prior are essential to this result.

![Velocity modes, timing and coverage](results/doppler_benchmark.png)

## What is identifiable?

The default 5 MHz pulse-echo model uses 1540 m/s and a uniform prior on 2,001 velocities spanning ±2 m/s. Uniform 4 kHz sampling gives identical phases every 0.616 m/s. Alternating 4/5 kHz intervals leaves an exact repeat every 3.080 m/s, while 4/4.5 kHz pushes it to 5.544 m/s. The latter exceeds this prior span. All schedules start at 4 kHz, so the two-pulse observations are identical. We match pulse count, with different packet durations. At 8 MHz the period for 4/4.5 kHz falls to 3.465 m/s, reintroducing some exact aliases.

| 16 pulses | Mean RMSE (m/s) | MAP RMSE (m/s) | Correct order | Coverage at 95% | Width (m/s) |
|---|---:|---:|---:|---:|---:|
| 4 kHz | 1.103 | 1.124 | 15.8% | 96.1% | 3.454 |
| 4/5 kHz | 1.017 | 1.341 | 76.2% | 96.3% | 1.506 |
| 4/4.5 kHz | 0.288 | 0.338 | 85.7% | 95.9% | 0.558 |
| 4/4.5 kHz, stationary tissue assumed | 0.911 | 0.917 | 39.1% | 31.6% | 0.199 |

The last row reuses the same moving-tissue packets as the third row. Under the false stationary-tissue assumption the intervals become narrower and miss most truths. A separate continuous-velocity control yields 85.2% correct orders and 94.7% coverage for the matched two-rate likelihood.

## Model and baselines

[Simulation and posterior](benchmark.py) use independent proper complex Gaussian blood, tissue and receiver noise. The blood envelope has exponential decorrelation (2 ms). Tissue has a single coherent tone per packet, with equal prior weight at −8, 0 and +8 mm/s. At the default 30 dB tissue-to-blood power ratio and 20 dB blood SNR, these powers and the correlation time are supplied to inference. Tissue and blood amplitudes are marginalized analytically, then the likelihood is averaged over tissue speed. The posterior is exact **on this finite grid**. A direct dense covariance solve tests the optimized likelihood.

The alias order is the integer obtained by rounding velocity in periods of the first PRF, with bins closed on the left. Order probabilities sum all compatible grid weights. We report the most probable order (first maximum in the event of exact equality), the posterior mean and the MAP velocity (near ties favor smaller magnitude). Central intervals can include low-probability gaps between modes.

![Comparison to lag estimators and alias reliability](results/doppler_controls.png)

Kasai operates on raw or mean-centered IQ and only uses adjacent pairs at the first PRF. A separate correlation fit uses both timings by maximizing the real phase-aligned lag product over the velocity grid. We omit centering for two pulses because it forces the lag phase to π. Perfect subtraction of the simulated tissue is an oracle control. At 4/4.5 kHz, the two-rate lag fit gives 0.949 m/s RMSE after centering and 0.260 with true tissue removed. Differences between Kasai and the posterior include access to timing diversity and model information.

## Reproduce

Tested with Python 3.12.16 on CPU. Create a fresh environment and run the following from the repository root. The full experiment uses NumPy, SciPy and Matplotlib. The initial `reference.py` example uses the standard library alone.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest -v
python reference.py
python benchmark.py
python validate.py
python figures.py
```

Compile [the research note](docs/main.tex) from `docs/` with pdfLaTeX after generating the figures. Re-running the scripts replaces generated files in `results/`. Floating-point and rendering differences are possible across systems.

## Files and limits

- [Design](results/design.json) and [metrics](results/metrics.csv) cover 30 settings, including 2–32 pulses, 0–60 dB tissue power, 0–40 dB SNR, two carriers and coherence changes. Each setting has 512 independent packets. Velocity and random draws are reused across designs for pairing.
- Packet-level CSVs for the four main rows feed the [bootstrap intervals](results/bootstrap95.json) and calibration plot. [Example](results/example.csv) gives the full posterior at +1.4 m/s. Alias negative log scores use a floor of 1e-300.
- There is no spatial model or measured RF here. Next, vary tissue coherence and infer nuisance powers, then test spatial flow profiles and assess [Waterloo carotid RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/waterloo-carotid) with subject-level separation.

## Original two-candidate check

With a 5 MHz carrier, sound speed 1540 m/s and a 4 kHz pulse repetition frequency (PRF), axial velocities separated by 0.616 m/s have identical wrapped phase. For an equal prior over −0.216 and +0.400 m/s, one PRF gives probabilities (0.5, 0.5). Add an independent 5 kHz observation at the phase predicted for +0.400 m/s and they become approximately (0.001, 0.999). This is an exact calculation on two hypotheses with von Mises concentration 10. The observation phases equal their noiseless predictions. These probabilities are conditional on that model and candidate set.
