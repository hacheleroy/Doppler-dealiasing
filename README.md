# Doppler dealiasing in ultrasound

Blood flowing in opposite directions can produce the same Doppler reading. In this simulation, **−0.216 m/s and +0.400 m/s look identical** when an ultrasound probe sends 4,000 pulses per second. This ambiguity is called *aliasing*.

Can we tell the velocities apart by changing the time between pulses? This project tests that idea at a single simulated image pixel, where echoes from blood mix with tissue motion and noise.

[New PyTorch benchmark](#can-a-classifier-predict-its-own-errors) · [Run the short demo](demo.ipynb)

Alternating pulse intervals for ultrafast color Doppler follow [Posada et al. (2016)](https://doi.org/10.1109/TMI.2016.2518638). Here we study how reliably we can infer the alias order when the signal model changes.

## Which estimator works better on the same staggered echoes?

**The dual-PRF lookup wins on the rotating disk.** Among 2,917 selected pixels it differs from the native-rate velocity by 0.0029 m/s on average, compared with 0.0134 m/s for a single-tone maximum a posteriori (MAP) estimate. The two estimates agree with the native alias order in 99.59% and 97.87% of cases. The native estimate uses the same recording and can itself alias.

![Synthetic order accuracy and native-rate errors using identical samples](results/matched/paired.png)

Both methods use the first 15 pulses of the historical staggered sequence. Its final interval has a third duration, so dropping it gives exactly seven pairs of each lag. This comparison isolates estimation on a fixed clock. The previous 16-pulse benchmark and flow phantom results remain below.

### Does the disk result transfer to flow?

**The lookup has lower mean absolute error in all six tube settings at the original start frame.** On folded voxels alone the ranking can reverse. At fourfold decimation in the 2 mm tube, MAP recovered 38 of the 129 folded orders versus 29 for lookup. On the other 225 voxels, lookup preserved 183 orders versus 154 for MAP.

![Matched flow comparison for both tubes. The last panel isolates the subset that folds according to the native estimate.](results/matched/flow.png)

Each pair below lists **lookup / single-tone MAP**. MAE and order agreement use all selected voxels. The final column counts correct orders only among those that fold.

| Tube | Factor | Folded / selected | MAE (m/s) | Order agreement | Correct among folded |
|---|---:|---:|---:|---:|---:|
| 4 mm | 2 | 0 / 720 | 0.0202 / 0.0309 | 99.7% / 99.7% | — |
| 4 mm | 4 | 2 / 720 | 0.0414 / 0.0866 | 94.4% / 87.5% | 0 / 0 |
| 4 mm | 8 | 287 / 720 | 0.2861 / 0.3215 | 46.8% / 38.6% | 54 / 49 |
| 2 mm | 2 | 6 / 354 | 0.0382 / 0.0653 | 98.6% / 95.5% | 4 / 4 |
| 2 mm | 4 | 129 / 354 | 0.2050 / 0.2269 | 59.9% / 54.2% | 29 / 38 |
| 2 mm | 8 | 234 / 354 | 0.3691 / 0.3938 | 24.0% / 15.8% | 44 / 16 |

**Start-frame sensitivity.** We repeated the comparison at the same 32 starts (0–31) for every factor, keeping the mask and reference fixed. Lookup had lower overall MAE at every start for the 4 mm tube. For 2 mm it won at 32, 25 and 18 starts for factors 2, 4 and 8. Among the 129 folded voxels at factor 4, MAP had lower MAE at 18 starts. These packets overlap and the voxels are spatially correlated. They do not provide independent replicates.

[Flow results by subset and start frame](results/matched/flow.json) · [Resolve Stroke data and attribution](#does-staggered-timing-work-on-measured-signals)

<details>
<summary>Dual-PRF rule, simulation controls and reproduction</summary>

For decimation k, the two lags a = k − 1 and b = k + 1 are coprime for the tested even k. For each lag we average complex lag products and express their phase in units of π. The two unfolded velocities in native Nyquist units are (pₐ + 2i)/a and (pᵦ + 2j)/b. We solve b i − a j = round((a pᵦ − b pₐ)/2) by modular lookup and combine the estimates with weights proportional to lag. The result wraps into the native interval. This adapts the principle in [Posada et al.](https://doi.org/10.1109/TMI.2016.2518638) and the [weighted multi-PRF equations](https://doi.org/10.1109/OJUFFC.2026.3664322) to one-dimensional slow-time data. It does not reproduce the original imaging pipeline.

The competing estimator searches the same native range over 128k frequency bins with a uniform prior and the original tone likelihood. Both order scores use the order of the point estimate. The JSON separately reports the most probable order after summing posterior mass, and its multiclass Brier score.

For 4,096 noisy tones per factor at 5–30 dB SNR, correct order at factor 8 reached 94.75% for lookup and 94.95% for MAP. Synthetic velocity errors are in native Nyquist units. Disk errors use m/s. The disk mask and preprocessing are identical to the earlier experiment.

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-experimental.txt
python matched.py ../matched-cache --flow
python -m unittest test_matched
```

The `--flow` flag adds the Resolve Stroke phantom to the disk and synthetic controls. Omit it for the original disk-only replay with simulated tones. Use a fresh cache or reuse the same source revision. The flow replay uses the 144-frame clips, 4 kHz reference, coherence threshold and gain mask described below. Index 10 (zero-based) is the original packet start in the second clip. Subtract the mean of each 15-pulse packet before either estimator. The velocity reference is the lag-one estimate on the full centred clip. It shares data with the packets and may itself alias. These errors quantify agreement with that reference.

[Code](matched.py) · [Metrics](results/matched/metrics.json) · [Original PyMUST disk data](https://github.com/creatis-ULTIM/PyMUST/blob/fe73cc3911a51b48b36095c2e0ad29c266532447/examples/data/PWI_disk.mat)

</details>

## Does staggered timing work on measured signals?

**It helps on the rotating disk and fails on the flow phantom.** We retrospectively select 16 samples over the same time span. Uniform timing uses a lag-one estimate. Staggered timing uses the most probable single frequency. Both the estimator and the clock change. Errors measure agreement with native-rate estimates from the same recording.

![Native, uniform and staggered estimates of axial velocity on the rotating disk](results/experimental/disk.png)

| Recording | Decimation | Folded / selected | Uniform MAE (m/s) | Staggered MAE (m/s) | Neural order accuracy |
|---|---:|---:|---:|---:|---:|
| Disk | 2 | 888 / 2,917 | 0.228 | 0.013 | 99.4% |
| 4 mm tube | 4 | 2 / 720 | 0.015 | 0.116 | 94.3% |
| 2 mm tube | 4 | 129 / 354 | 0.120 | 0.250 | 57.1% |

![Device estimates, native clip and fourfold decimation with uniform and staggered timing](results/experimental/resolve.png)

The neural classifier trained on matched synthetic tones reached 94.8% at fourfold decimation. In the 2 mm tube its nominal 90% sets covered **32.2%** of native orders. At twofold decimation only six selected voxels in that tube fold. The native clip can itself alias, and the device map uses the full bolus. Neither gives independent absolute velocity.

[Disk results](results/experimental/disk.json) · [Flow results at factors 2, 4 and 8](results/experimental/resolve.json)

<details>
<summary>Data, calibration and reproduction</summary>

After installing the CPU environment below, run from the project root. [Disk code](experimental.py) and [flow code](resolve.py) write only derived results to the project. The flow reader uses HTTP ranges from a 5.25 GB HDF5 file. Keep caches outside the repository and start afresh if the source changes.

~~~bash
python -m pip install -r requirements-experimental.txt
python -c "from experimental import DISK_URL; from urllib.request import urlretrieve; urlretrieve(DISK_URL, '../disk.mat')"
python experimental.py ../disk.mat
python resolve.py ../resolve-cache
~~~

**Disk.** [PyMUST, CREATIS-ULTIM](https://github.com/creatis-ULTIM/PyMUST/blob/fe73cc3911a51b48b36095c2e0ad29c266532447/examples/data/PWI_disk.mat). We beamform 32 frames at 10 kHz and select coherence above 0.95 and power above the median. On 845 lower-band pixels the Bayesian order sets cover 38.5% using simulated calibration, rising to 92.2% after calibration on 1,047 upper-band pixels with a 20-row gap. These are correlated pixels from one recording.

**Flow.** [Resolve Stroke Open-H-RF flow phantom](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/resolvestroke/phantom_flow), Aitana Waelbroeck, Carl Ferlay, Arthur Chavignon, Maxence Reberol and Vincent Hingot, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We reverse time gain and reconstruct 144 frames at 4 kHz from both baseline and +20 s by sparse 3D delay-and-sum. Of 800 voxels per tube we select native coherence above 0.8 and power gain over baseline above 6 dB. Median gains in the tubes were 16.2 and 17.0 dB, versus 4.1 and 3.8 dB at a 6 mm offset. We subtract each packet's own mean. The full-bolus device map differs in scale from the native estimate and exceeds native Nyquist at 290 of the 800 sampled 2 mm locations.

**Controls.** For factor k we alternate gaps k−1 and k+1 seven times then use one final gap k. We train a new classifier for each clock using 32,768 noisy tones. Calibration and testing each use 4,096 fresh tones. The hybrid restricts Bayesian inference to a neural shortlist. Its many single-order predictions create ties at zero competing mass. Sets can be empty. The original 4 and 4.5 kHz synthetic benchmark below remains a separate reference.

</details>

## What changes when we alternate pulse rates?

With 16 pulses per case, the model picked the correct velocity range **15.8%** of the time at a fixed 4 kHz and **85.7%** of the time when alternating 4 and 4.5 kHz.

Here, each range is 0.616 m/s wide. Picking the right range resolves the ambiguity, but the exact velocity within it can still be uncertain.

![At 4 kHz several velocities are equally plausible. Alternating 4 and 4.5 kHz gives one dominant peak near the simulated velocity of +1.4 m/s.](results/doppler_benchmark.png)

In panel A, each peak marks a plausible velocity. The dashed line marks the true velocity. From top to bottom, the number of equally likely peaks drops from six to two to one. Each row has its own vertical scale.

| Pulse repetition rate | Correct velocity range | Velocity error (m/s) |
|---|---:|---:|
| Fixed at 4 kHz | 15.8% | 1.103 |
| Alternating 4 and 5 kHz | 76.2% | 1.017 |
| Alternating 4 and 4.5 kHz | **85.7%** | **0.288** |

Each row uses the same 512 simulated cases. Recording duration varies with pulse rate. The last column reports root mean square error (RMSE). Lower is better.

**Tissue motion matters.** With the same 4 and 4.5 kHz data, the model’s 95% uncertainty intervals contained the true velocity 95.9% of the time. When the model assumed stationary tissue, the intervals narrowed and that figure fell to 31.6%.

<details>
<summary>How the model works and why the pulse rates matter</summary>

The Bayesian model assigns probabilities to 2,001 velocities from −2 to +2 m/s. It assumes known signal and noise levels and averages over three possible tissue velocities. The velocity estimate is the probability-weighted mean. To select a velocity range (*alias order*), the model adds up the probabilities in each range and chooses the largest total.

At a 5 MHz carrier frequency and a sound speed of 1,540 m/s, the same phase pattern repeats every 0.616 m/s at 4 kHz. Alternating 4 and 5 kHz increases that spacing to 3.080 m/s. Alternating 4 and 4.5 kHz increases it to 5.544 m/s, wider than the entire velocity range tested. This spacing depends on the carrier frequency. At 8 MHz it falls to 3.465 m/s, so some velocities become indistinguishable again.

[Compare with the Kasai and two-rate estimators](results/doppler_controls.png) · [Simulation settings](results/design.json) · [Paired uncertainty estimates](results/bootstrap95.json)

</details>

## Can we learn tissue motion from unlabelled echoes?

In a [separate simulation](docs/learn_motion.md), tissue velocity varies continuously. At 30 dB tissue-to-blood power, refining the tissue grid from 2 to 0.125 mm/s raised coverage of the 95% blood-velocity intervals from **52.1% to 96.3%**. On the fine grid, learning the probabilities of tissue velocities from 512 other packets produced no clear gain in alias-order Brier score over uniform weights.

[Train and evaluate on CPU](docs/learn_motion.md#reproduce-on-cpu) · [Code](learn_motion.py) · [Results](results/learn_motion/metrics.json)

## What if tissue moves at several speeds?

The two experiments above each give tissue a single velocity per packet. Here several velocities contribute to the same packet. With a Gaussian spread of **4 mm/s** and tissue power 30 dB above blood, that assumption pushed estimated velocities towards zero. The table compares the same 2,048 new packets at alternating 4 and 4.5 kHz.

| Tissue model | Velocity RMSE | Correct order | 95% coverage |
|---|---:|---:|---:|
| One moving component | 1.163 m/s | 16.9% | 1.9% |
| Unknown spread, known power | 0.449 m/s | 74.8% | 94.9% |
| Unknown spread and power | 0.450 m/s | 75.1% | 94.7% |

![Tissue velocity spread affects velocity error, alias order and calibration](robustness/output/dispersion.png)

With heavy spectral tails, a wider model reached 95.0% coverage while identifying only 23.5% of orders. Its intervals spanned 3.52 m/s on average over the 4 m/s search range. All tests use synthetic IQ.

[19 additional settings, code and figures](robustness/) · [Original benchmark](results/metrics.csv)

## Can a network predict all velocity probabilities at once?

We trained a network on 32,768 simulated packets to mimic a Bayesian calculation across 201 velocities. On 1,024 fresh packets it was **14.5 times faster** in a CPU batch, but correct alias orders fell from **75.3% to 67.5%**. Both models often failed when tissue spectra had heavier tails than in training.

![Teacher and student distributions for a median-error packet under matched and shifted spectra](results/amortized/student.png)

<details>
<summary>Model, tests and reproduction</summary>

This separate grid uses 0.02 m/s spacing. The teacher marginalizes over 27 equally likely combinations of means (−8, 0, 8 mm/s), Gaussian widths (2, 4, 8 mm/s) and powers (20, 30, 40 dB). The student removes three smooth modes, then uses normalized complex outer products and log residual energy. A 192-unit ReLU layer and softmax learn the teacher distribution via cross-entropy. The shifted test uses a Lorentzian half-width of 0.3 mm/s. Panels show the median teacher–student total variation case in each batch.

| Spectrum | Method | Velocity RMSE (m/s) | 95% coverage | Mean width (m/s) |
|---|---|---:|---:|---:|
| Gaussian | Teacher | 0.480 | 97.5% | 1.05 |
| Gaussian | Student | 0.629 | 96.1% | 1.43 |
| Lorentzian | Teacher | 1.569 | 29.6% | 0.54 |
| Lorentzian | Student | 1.363 | 51.3% | 1.42 |

Matched CPU times were 113.2 and 7.8 µs per packet (median of five warm batches, one thread, precomputed teacher bank). Offline simulation, teacher labels and training took 20.2 CPU seconds. Hardware and batch size affect the ratio.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_amortized
python amortized.py
```

[Source](amortized.py) · [Metrics and loss](results/amortized/metrics.json)
</details>

## When should we reconsider the shortlist?

A network selects alias orders covering 95% of its predicted probability. Bayesian rescoring of those orders works well for simulated Gaussian tissue. With Lorentzian tissue, the network discards the correct order in **50.7%** of packets. A residual energy check raises retention from **49.3% to 89.0%** by triggering a wider search.

![Frequency of full Bayesian evaluation and Brier scores by tissue spectrum](results/selective/gates.png)

<details>
<summary>Three warning signals, cost and reproduction</summary>

We compare entropy, Jensen–Shannon disagreement among three networks trained on different packets with the same initialization, and energy outside the five leading temporal modes of the 8 mm/s Gaussian tissue kernel. Each cutoff is the 95th percentile on 4,096 separate Gaussian validation packets. On a warning we evaluate every order with equal prior mass on the Gaussian and Lorentzian families. Otherwise we use the Gaussian model on the shortlist.

| Decision rule | Gaussian fallback | Lorentzian fallback | Shift AUROC | Lorentzian Brier ↓ |
|---|---:|---:|---:|---:|
| Shortlist only | 0% | 0% | — | 1.376 |
| Entropy | 5.7% | 0.6% | 0.461 | 1.376 |
| Disagreement | 4.4% | 34.5% | 0.734 | 1.131 |
| Residual | 4.3% | 63.3% | 0.869 | 0.890 |
| Full mixture | 100% | 100% | — | 0.774 |

Each test uses 4,096 fresh 16-sample packets with paired seeds across spectra. The full mixture includes the stress case's Lorentzian half-width of 0.3 mm/s. Its performance on unseen spectra remains open. Under this shift the residual rule improves probability estimates but identifies the correct order only 26.3% of the time. Median wall time per packet in warmed 512-packet batches was 163 µs versus 298 µs for the full mixture on Gaussian data and 608 versus 566 µs under shift. Timings are machine dependent. The JSON includes paired packet bootstrap intervals for Brier differences from the shortlist.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_selective
python selective.py
```

[Source](selective.py) · [Metrics and intervals](results/selective/metrics.json)
</details>

## Can a classifier predict its own errors?

Split conformal sets calibrated for **90% coverage** contained the true alias order on 89.9% of held-out Gaussian packets. Coverage fell to **44.1%** on a new Gaussian–Lorentzian mixture. A network trained to predict mistakes also lost most of its discrimination on that mixture.

![Error detection AUROC and split conformal coverage under three changes of tissue spectrum](results/confidence/risk.png)

<details>
<summary>What changes across the four tests and how to reproduce them</summary>

This classifier learns alias orders directly from 16 complex IQ samples using the earlier phase-invariant features. The previous network learned velocity distributions from a Bayesian teacher. Their accuracies answer different questions. Here every detector ranks the same classification errors within a seed. Detecting a distribution shift can be easier than knowing which individual predictions are wrong.

```mermaid
flowchart LR
  A[IQ features] --> B[128 hidden units]
  B --> C[Order probabilities]
  C --> D[Conformal set]
  C --> E[32 hidden units]
  F[Optional residual energy] --> E
  E --> G[Error probability]
```

All models train on Gaussian tissue only. Separate splits contain 32,768 packets for classification, 8,192 for supervised error prediction and 4,096 for calibration. Five initializations (103–107) share the same data. The ensemble diagnostic is Jensen–Shannon disagreement among those five classifiers. The residual is energy outside five leading smooth temporal modes. The risk network uses sorted probabilities and entropy. The combined version adds log residual energy.

| 4,096 new packets per test | Entropy AUROC | Ensemble | Residual | Risk net | Risk + physics | Coverage | Mean set size |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gaussian | 0.808 | 0.760 | 0.357 | 0.808 | 0.819 | 89.9% | 2.37 |
| Mixture | 0.614 | 0.623 | 0.625 | 0.608 | 0.512 | 44.1% | 2.27 |
| Skewed | 0.795 | 0.627 | 0.430 | 0.795 | 0.798 | 86.5% | 3.29 |
| Drift | 0.675 | 0.638 | 0.585 | 0.672 | 0.649 | 69.0% | 3.53 |

Higher AUROC means better detection of wrong orders. The mixture combines 70% Gaussian (SD 3 mm/s) with 30% Lorentzian (half-width 1.2 mm/s). The skewed spectrum has two Gaussian components at offsets −5 and +20 mm/s with weights 0.8 and 0.2. Drift adds a linear ramp from −35 to +35 mm/s during the packet.

Conformal scores are one minus predicted order probability. We use the finite-sample corrected 90% calibration quantile for each model, allowing empty sets. Coverage relies on exchangeability and need not transfer to unseen spectra. The JSON includes packet bootstrap intervals conditional on the fitted models, area under the risk–coverage curve and error at 80% retention. Feature extraction and five classifiers with their combined risk heads took a median 38.1 µs per packet in batches of 4,096. Process peak memory for the full run was 581 MiB on Linux.

Use Python 3.12 on Linux. From the repository root, run

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest test_confidence
python confidence.py
```

[CPU demo](demo.ipynb) · [Source](confidence.py) · [All metrics](results/confidence/metrics.json)
</details>

## Try it yourself

From the repository root, run the [two-velocity example](reference.py) with Python alone.

```sh
python reference.py
```

Watch the odds change for the two velocities in the introduction. At 4 kHz, each has a 50% probability. Adding a 5 kHz measurement raises the probability of +0.400 m/s to 99.9% in this example.

<details>
<summary>Run the tests and reproduce the figures</summary>

Tested with Python 3.12 on CPU. Run these commands in a fresh virtual environment from the repository root. They overwrite the generated files in `results/`.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest -v
python benchmark.py
python validate.py
python figures.py
```

</details>

[All 30 test settings and results](results/metrics.csv) · [Simulation code](benchmark.py)
