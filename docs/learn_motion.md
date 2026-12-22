# Can unlabelled IQ packets teach us a tissue-motion prior?

When tissue is strong, even a small error in the assumed tissue velocity can leave a large residual. We separated two changes to the Doppler model. First, allow more velocities for tissue. Second, learn how much probability to put on each velocity from other packets.

**Grid spacing dominated this experiment.** On the finest grid tested, fitting weights did not yield a clear improvement in predicting the alias order. The refinement was an exploratory follow-up to poor coverage on the coarse grid.

## Continuous motion at 30 dB tissue-to-blood power

All methods used the same 512 simulated test packets. True tissue speed has mean +6 mm/s and SD 2.5 mm/s. Coverage counts how often the equal-tailed 95% blood-velocity interval contains the true velocity. RMSE uses the posterior mean in m/s. The Brier score sums squared probability errors across all alias orders. Lower is better.

| Tissue model | Correct order | Brier | RMSE | Coverage | Mean width (m/s) |
|---|---:|---:|---:|---:|---:|
| Original three velocities | 27.7% | 1.391 | 1.149 | 17.6% | 0.234 |
| Uniform, 2 mm/s | 52.5% | 0.822 | 0.946 | 52.1% | 0.497 |
| Learned, 2 mm/s | 52.7% | 0.822 | 0.945 | 52.0% | 0.492 |
| Uniform, 0.25 mm/s | 78.3% | 0.293 | 0.375 | 94.9% | 0.673 |
| Uniform, 0.125 mm/s | 79.3% | 0.272 | 0.298 | 96.3% | 0.678 |
| Learned, 0.125 mm/s | 78.7% | 0.273 | 0.297 | 96.3% | 0.663 |

The paired 95% bootstrap interval for the Brier change was **−0.623 to −0.471** for uniform fine versus uniform coarse and **−0.0042 to +0.0062** for learned versus uniform on the fine grid. Even the last refinement from 0.25 to 0.125 mm/s helped (−0.0367 to −0.0054). The experiment does not establish convergence to continuous integration.

- **Reversed motion.** With mean −6 mm/s and weights frozen, both fine models selected the correct alias order in 79.5% of cases. Coverage was 95.7% for uniform and 95.9% for learned weights.
- **Weaker tissue.** At 10 dB the 2 mm/s uniform grid already reached 95.9% coverage and 80.1% correct orders for positive motion. Fitting weights gave 95.5% and 80.7%.
- **Calibration caveat.** A wider interval can improve coverage. Compare width and Brier score together. These are averages across simulated packets with one coherent tissue component. The original benchmark used tissue motion drawn exactly from the three assumed values, which explains why its results differ.

## Training and evaluation

Use 16 pulses at alternating 4 and 4.5 kHz, the original 5 MHz carrier, 20 dB blood SNR and 2 ms coherence time. Draw blood speed uniformly on the same 2,001-point grid used by the likelihood. Draw tissue speed continuously from a Gaussian. The original model assumes −8, 0 or +8 mm/s. All denser grids span ±16 mm/s.

For each of 512 training packets, marginalize the complex Gaussian likelihood over blood speed to obtain evidence for every tissue node. Estimate population weights by 100 EM updates. Each update adds a pseudocount of 0.5 per node before normalization. The total regularization therefore increases with grid size. The fitted mean on the fine grid was 4.70 mm/s, below the generating mean of 6 mm/s. Only the IQ packets enter training.

Fit separately at each tissue power using seed 8100. Freeze weights before testing on seed 8101. Reusing the test seed pairs the blood velocities, speckle and noise across conditions. Bootstrap intervals use 2,000 paired packet resamples, conditional on training. A useful next test would compare adaptive integration to dense grids at fixed cost on fresh data, including tissue acceleration.

## Reproduce on CPU

From the repository root with Python 3.12, run

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest -v
python learn_motion.py
```

The dense reference processes 32 packets per batch and can take several minutes. Results are saved separately from the original benchmark.

[Training and inference](../learn_motion.py) · [Tests](../test_learn_motion.py) · [All weights, metrics and intervals](../results/learn_motion/metrics.json)
