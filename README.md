# Doppler dealiasing in ultrasound

Blood flowing in opposite directions can produce the same Doppler reading. In this simulation, **−0.216 m/s and +0.400 m/s look identical** when an ultrasound probe sends 4,000 pulses per second. This ambiguity is called *aliasing*.

Can we tell the velocities apart by changing the time between pulses? This project tests that idea at a single simulated image pixel, where echoes from blood mix with tissue motion and noise.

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

[All 30 test settings and results](results/metrics.csv) · [Simulation code](benchmark.py) · [Research note (LaTeX)](docs/main.tex)
