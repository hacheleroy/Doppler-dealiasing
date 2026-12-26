# Generative Doppler

**How much can we infer from four consecutive echoes when tissue and blood move together?** We test fixed-rate imaging first and keep pulse timing as a separate acquisition control.

[Four-pulse simulation](#what-do-four-consecutive-echoes-tell-us) · [Measured signals](#does-the-model-transfer-to-measured-echoes) · [Timing controls](#how-does-changing-the-clock-affect-aliasing) · [Demo](demo.ipynb)

## How uncertain is the spectrum after four echoes?

**We now sample entire spectra conditioned on four complex echoes.** A normalizing flow learns the joint distribution of power across frequency bins. Adding one ULMShare acquisition to the training set improved prediction on two held-out animals and degraded it on the 4 mm tube. All three training seeds showed this tradeoff.

![Predictive score, 90 percent coverage and width on five test regions](results/generative/density.png)

| Test region | Packets | Flow, tubes only | Neighbors, mixed | Flow, mixed | Mixed flow coverage |
|---|---:|---:|---:|---:|---:|
| 4 mm | 2,480 | 0.335 | 0.368 | 0.362 | 82.3% |
| 2 mm | 864 | 0.430 | 0.438 | 0.421 | 81.4% |
| Disk | 1,653 | 0.518 | 0.535 | 0.524 | 79.2% |
| Mouse 11 | 1,875 | 0.443 | 0.351 | 0.333 | 95.3% |
| Mouse 12 | 1,875 | 0.430 | 0.347 | 0.330 | 93.9% |

The three model columns give energy scores on square-root power for seed 771. Lower scores are better. The control resamples observed spectra from the 32 nearest prefixes. The last column reports coverage of nominal 90% intervals for the fraction of total non-DC power at strictly positive frequencies, excluding Nyquist from the numerator. The mixed model gives wider intervals on the mice. Across seeds, coverage there ranged from 93.7% to 96.3%, compared with 56.3% to 68.3% for tube-only training.

![Observed spectral power and pointwise predictive intervals for the first packet of three test sets](results/generative/examples.png)

Six affine coupling layers transform Gaussian noise into log ratios of the 27 non-DC powers of echoes 5–32. Each prediction uses 96 draws. The model learns from the measured continuation without velocity labels. The examples show pointwise intervals for individual bins. The mixed model misses the sharp disk peak in the illustrated packet.

**Data split.** Resolve Stroke tubes share one recording, with 128 frames each starting at 16000 for training and 18000 for testing. Mixed training also uses mouse 10. The PyMUST rotating disk and mice 11 and 12 are held out entirely. ULMShare acquisition 1 contributes the first 96 beamformed frames sampled on a fixed grid without clutter filtering. These are contrast-enhanced recordings with tissue and microbubble signals. The target measures total spectral power after removing DC. The experiment cannot establish blood-specific velocity calibration. Neighboring pixels and packets are correlated.

<details>
<summary>Reproduction and credits</summary>

Use the experimental Python dependencies below. Prepare the three IQ arrays once with the companion [ULMShare replay](https://github.com/hacheleroy/SB-ULM-tracking/blob/3db15aac759a7cb019f43f3bc87c5f358bae2a99/src/sbulm/gap_bridge.py). Data credits for [ULMShare, Rauby et al.](https://arxiv.org/abs/2606.07851), [Open-H-RF conversion](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original disk and tube sources are credited below.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# From this repository with SB-ULM-tracking checked out alongside it
PYTHONPATH=../SB-ULM-tracking/src python -m sbulm.gap_bridge ../mouse-cache
python -m unittest test_spectrum_flow
python spectrum_flow.py ../packet-cache ../mouse-cache
python replicate_flow.py ../packet-cache ../mouse-cache
```

[All scores and shuffled controls](results/generative/density.json) · [Three initializations](results/generative/seeds.json) · [Implementation](spectrum_flow.py)

</details>

## Can four echoes predict a longer sequence?

**Predicting the spectrum was easier than predicting the exact waveform.** In two tubes of the public [ResolveStroke flow phantom](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/resolvestroke), a network trained to predict spectral power beat both a four-echo FFT and the average training spectrum. The signal generator beat the four-echo mean in the larger tube only.

### P0 · Conditional IQ generation

We observe four complex samples per pixel and draw 64 possible continuations to a total of 32, 64 or 128 echoes. We sample one velocity, tissue power, decorrelation rate, noise level and power scale per path. Conditioning the initial blood and tissue states on the four observations preserves temporal dependence. A network trained to predict echo five adjusts the mixture probabilities.

![Waveform error, predictive score and spectral divergence by horizon](results/generative/sequences.png)

At 128 echoes, the forecast error relative to repeating echo four was **0.856 vs 0.942** for the four-echo mean in the 4 mm tube and **0.882 vs 0.850** in the 2 mm tube. Nominal 90% intervals covered 84.0% and 79.7% of the measured real components. The generator is overconfident.

### P1 · Predicting spectral power

| Prediction for echoes 5–128 | 4 mm | 2 mm |
|---|---:|---:|
| Four-echo FFT | 0.496 | 0.219 |
| Mean spectrum of generated paths | 0.291 | 0.201 |
| Mean training spectrum | 0.197 | 0.186 |
| Direct network, shuffled across pixels | 0.213 | 0.219 |
| Direct network, matched pixels | **0.184** | **0.166** |

Lower Jensen–Shannon divergence in nats is better. Each pixel is scored against its own measured continuation. We subtract the temporal mean and normalize the 128-bin periodogram to unit mass. Residual tissue and noise can contribute. The graph shows spatial averages, which can hide prediction errors at individual pixels.

![Average measured and predicted spectra at 128 echoes](results/generative/spectral.png)

The training window starts at index 16000 in each tube. P0 uses eight five-echo packets. P1 uses 128 frames to train a separate network for each horizon and averages three random initializations. Testing starts at 18000 with one shared prefix per pixel and nested horizons. Pixels are correlated and both windows come from the same recording. Generalization to another acquisition and recovery of a calibrated blood velocity remain open.

### P2 and P3 · What can four pulses identify?

![Blood and tissue errors under motion and alias order accuracy](results/generative/controls.png)

- **Component separation.** With moving tissue at 100 times the blood power, integrating over nine drift values reduced relative blood IQ error from 2.210 (static model) and 1.737 (temporal centering) to 0.561. With stationary tissue, assuming zero motion did best (0.478 vs 0.554). This simulation uses 2,048 packets per condition and known power and correlation parameters.
- **Alias order.** Under equal prior probabilities for orders −1, 0 and +1, uniform times [0, 1, 2, 3] leave all three likelihoods identical. Changing the times to [0, 0.75, 2.25, 3] raised accuracy from 33.3% to 44.1% and lowered the Brier score from 0.667 to 0.617 across 3,072 simulated packets. Experimental de-aliasing remains unverified.

<details>
<summary>Reproduce P0–P3 and inspect the scores</summary>

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-experimental.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_generative
python generative.py ../packet-cache
python spectral_control.py ../packet-cache
python identifiability.py
```

[IQ forecasts](results/generative/sequences.json) · [Spectral controls](results/generative/spectral.json) · [Simulation controls](results/generative/controls.json)

</details>

## Can prediction teach a model to adapt to a new tube?

**Local self-supervision helped on both tubes. Direct transfer hurt on both.** The model sees four echoes and learns the predictive distribution of a fifth. It uses no velocity labels. With eight local training packets, both the predictive log score and the complex forecast error improved over the analytical Bayes baseline on each of six later packets per tube.

![Predictive log score and echo error relative to the analytical model](results/self_supervised/adapt.png)

| Training data | 4 mm log gain | 4 mm IQ error | 2 mm log gain | 2 mm IQ error |
|---|---:|---:|---:|---:|
| Analytical Bayes | 0 | 0.726 | 0 | 0.553 |
| Other tube | −0.295 | 0.829 | −0.150 | 0.593 |
| Other tube + two local packets | +0.186 | 0.656 | +0.133 | 0.526 |
| Two local packets alone | +0.179 | 0.661 | +0.171 | 0.525 |
| Eight local packets | +0.237 | 0.644 | +0.232 | 0.509 |

The log gain is in nats per pixel and echo. IQ error is the error norm divided by that of repeating echo four. The two-packet experiment followed the failed direct transfer test and reuses its evaluation set. Pretraining has no consistent advantage over fitting locally. The two tubes come from one acquisition. A new recording is needed to test generalization.

<details>
<summary>Splits, prior correction and transfer to the rotating disk</summary>

A small network observes normalized complex Gram matrices before and after centring, plus the relative size of the centred signal. It adjusts the log weights of 24 analytical predictive densities. Training maximizes the regularized log density of the withheld echo. A constant correction trained locally gave error ratios of 0.661 and 0.527. We average three initializations per source.

Resolve Stroke frames 0–39 within the clip starting at 16000 provide eight non-overlapping training packets. The two-packet variant uses frames 0–9. Frames 40–49 are unused. All tube comparisons use frames 50–79, with frames 80–143 providing a later velocity reference. On all ROI pixels, eight local packets reduced velocity disagreement from 0.084 to 0.062 m/s and from 0.182 to 0.162 m/s, respectively. This is a secondary proxy. Transferring both tube models to the PyMUST disk gave a log gain of −0.076 and an error ratio of 0.210 versus 0.181 for raw Kasai.

![Direct transfer to a different tube or the rotating disk](results/self_supervised/forecast.png)

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-experimental.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_self_supervised
python self_supervised.py ../packet-cache
```

[Training and evaluation](self_supervised.py) · [Per-packet and per-seed scores](results/self_supervised/metrics.json). See the data credits below.

</details>

## Can four measured echoes predict a fifth?

A generative model of tissue, blood and noise predicted the fifth complex echo more accurately than repeating the fourth in **all 16 packets in each tube**. The disk favoured raw Kasai. Learning fixed mixture weights on the disk hurt echo prediction in both tubes.

![Velocity agreement, fifth echo prediction and packet variability](results/packet/packet.png)

| Recording | Packets | Selected pixels | Velocity MAE in m/s, raw / centred / Bayes / learned | Fifth-echo error relative to persistence, same order |
|---|---:|---:|---|---|
| PyMUST disk | 4 | 2679 / 2679 | .038 / .104 / .050 / .061 | .181 / .418 / .203 / .236 |
| Resolve Stroke 4 mm | 16 | 612 / 620 | .086 / .230 / .084 / .079 | 1.025 / 1.242 / .748 / 1.270 |
| Resolve Stroke 2 mm | 16 | 80 / 216 | .237 / .122 / .086 / .211 | 1.054 / .630 / .609 / .927 |

**Selection changes the ranking.** Velocity measures agreement with a later lag estimate on coherent pixels. On all 216 pixels of the smaller tube, centred Kasai beats Bayes (.169 vs .186 m/s). Echo errors use every pixel in each ROI. A forecast can be checked directly, whereas the lag estimate is a proxy for velocity. Packets share the recording and the reference. This fixed-rate test only covers one Nyquist interval.

<details>
<summary>Model, split and reproduction</summary>

We split the first 20 disk or 80 tube frames into non-overlapping groups of five. Frames 20–31 or 80–143 supply a separate velocity reference. We use raw disk IQ with late coherence above .95 and power above the median, and centred tube IQ for the reference with coherence above .8 for selection.

For each of 49 velocities, a complex Gaussian process combines static tissue, rotating decorrelating blood and white noise. Integrating out power with a log-uniform prior gives a heavy-tailed forecast. Bayes weights 24 covariance settings by their four-echo evidence under equal prior odds. The learned alternative fits constant weights to fifth-echo predictive densities on the other domain (disk for tubes, equally weighted tubes for disk). The two approaches use the same component forecasts. The earlier conditional flow remains a separate benchmark.

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-experimental.txt
python -m unittest test_packet_posterior
python packet_posterior.py ../packet-cache
```

[Model and evaluation](packet_posterior.py) · [Per-packet scores, interval checks and mixture weights](results/packet/metrics.json). The script reads the public recordings described below and caches data outside the repository.

</details>

## What do four consecutive echoes tell us?

At fixed PRF, the same phase can represent several speeds. In this pilot the two networks see identical local IQ features. They estimate axial velocity and the complex blood echo at the end of each packet. The residual contains tissue **and** noise. Neither model receives a vessel mask at inference.

![Velocity estimates on the first synthetic field, with and without neighbourhood structure](results/short/context.png)

With four pulses the CNN achieved **0.130 m/s RMSE** inside simulated vessels. Raw lag-one Doppler gave 0.225 m/s and the mean of the conditional flow gave 0.185 m/s. Randomly moving whole pixel time series and undoing the permutation after prediction raised CNN error to 0.224 m/s. This checks sensitivity to neighbourhoods. Scrambled images are outside the training distribution.

![Velocity and blood errors by ensemble length, with coverage split by folding](results/short/short.png)

The 90% flow interval covered **90.1%** of unfolded velocities and **68.3%** of folded velocities at four pulses. At two pulses folded coverage fell to 21.0%. The simulations supply ground truth for these diagnostics. A fixed clock cannot distinguish two identical phase histories without additional assumptions.

<details>
<summary>Simulation, training and uncertainty</summary>

We simulate 32 × 32 beamformed complex fields at 4 kHz and 5 MHz (Nyquist ±0.308 m/s). Curved vessels have asymmetric parabolic profiles with a slow velocity ramp. Blood follows complex autoregressive dynamics. Two moving tissue components share a spatial phase gradient. The primary tissue component spans 0–60 dB above blood in nominal power. The Gaussian speckle correlation kernel is fixed with depth. This is a signal model with correlated innovations, not a wave solver.

Six batches of 128 training fields (seeds 72001–72006) and 96 independent test fields (71601) supply nested prefixes. We compare raw and centred lag-one estimators, lag one after removing one global SVD component, a two-pole least-squares pencil from four samples onward, and the lag-one estimate on blood alone. The latter still wraps. Centring two echoes forces opposite samples, making their phase uninformative.

Each network receives the packet length and five summaries of the original IQ and its first two differences (log RMS, complex lag correlation and last complex value in the final echo's phase frame). The CNN directly predicts three channels. Conditional flow matching learns a velocity field along straight paths from independent Gaussian noise to these same targets. Both use a 9 × 9 receptive field and nine epochs. We use 32 joint draws and 10 Euler steps. The interval is the empirical 5–95% range. Finite draws, one training seed and model mismatch can all affect calibration.

Score velocity against the average over the observed phase increments. Pool squared errors over vessel pixels. The separation metric divides the last-echo blood error norm by the true blood norm. The Brier score concerns crossing either Nyquist boundary. CRPS uses two independent halves of the draws for its pairwise term. Pixels and nested lengths are dependent.

[Classical controls](results/short/controls.json) · [Networks and coverage](results/short/learned.json) · [Context and sign reversal](results/short/context.json)

</details>

## Does the model transfer to measured echoes?

The simulated advantage disappears on these recordings. Both frozen networks give larger velocity errors than the best simple estimator on every recording. Splitting the receive aperture slightly improves the centred rule on the 2 mm tube and degrades it on the 4 mm tube.

![Four consecutive pulses predict velocity and the next complex echo](results/short/transfer.png)

| Recording | Selected / ROI | Raw Kasai | Centred | Split phase | CNN | Flow mean |
|---|---:|---:|---:|---:|---:|---:|
| Disk | 2,839 / 2,839 | 0.038 | 0.093 | — | 0.264 | 0.209 |
| 4 mm | 620 / 620 | 0.088 | 0.206 | 0.210 | 0.312 | 0.185 |
| 2 mm | 97 / 216 | 0.241 | 0.086 | 0.083 | 0.700 | 0.592 |

MAE in m/s relative to a later estimate from the same recording. On the 4 mm tube a zero velocity estimate already scores 0.088 m/s. In the 2 mm tube, extending the evaluation to the full geometric ROI raises split-phase error to 0.113 m/s. Full results include the split CNN and the persistence baseline.

<details>
<summary>Disjoint frames, receive controls and reproduction</summary>

Use frames 0–3 of the PyMUST disk and the Resolve Stroke clip beginning at frame 16000, then forecast frame 4. Frames 8 onward provide the lag-one reference (centred in the tubes). The disk retains high coherence (>0.95) and above-median power on those later frames. Each tube uses a 64 × 96 x–z section at the median mask coordinates, restricted to the supplied tube mask. Velocity comparisons additionally select late coherence >0.8. The inputs have no prior clutter filtering. Scale each image series by its median per-pixel RMS first difference over the input packet. Networks operate in native Nyquist units. Domain shifts include amplitude, geometry, spectral content and acquisition frequency.

Split phase adds the two normalized, centred lag correlations before reading the phase. The split CNN averages two separate predictions. Both use the same emissions, with 128 elements per half. This is a receive split pilot on a matrix array. Each learned forecast rotates the inferred last blood echo with its paired velocity and holds the residual fixed. Mean predictions are scored by complex error norm over the whole ROI relative to repeating frame 3. One packet per recording, temporal dependence and possible native aliasing preclude absolute velocity validation.

Use Python 3.12. Training creates two local weights files. The final command fetches only the relevant public ranges and the disk file. Source links, licences and author credits appear in the [original experimental study](#does-staggered-timing-work-on-measured-signals).

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-experimental.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python short_iq.py
python short_flow.py
python short_context.py
python short_transfer.py ../short-cache
python -m unittest test_short
```

[Measured metrics](results/short/transfer.json) · [Replay](short_transfer.py) · [Training and sampling](short_flow.py)

</details>

## How does changing the clock affect aliasing?

Blood flowing in opposite directions can produce the same Doppler reading. In this simulation, **−0.216 m/s and +0.400 m/s look identical** when an ultrasound probe sends 4,000 pulses per second. This ambiguity is called *aliasing*.

Can we tell the velocities apart by changing the time between pulses? This project tests that idea at a single simulated image pixel, where echoes from blood mix with tissue motion and noise.

[Error detection benchmark](#can-a-classifier-predict-its-own-errors) · [Run the short demo](demo.ipynb)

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

## Code licence

The original project code is available under the [MIT License](LICENSE). Third-party software, datasets and derived data retain their respective licences and attribution requirements.
