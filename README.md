# Doppler dealiasing from short ultrasound ensembles

Can a posterior preserve competing velocities when slow-time sampling wraps the phase and tissue competes with blood?

**22 December 2026 · Analytic reference only.** This repository starts with a one-pixel ambiguity check. Joint blood/tissue inference from unfiltered complex IQ and experimental validation remain open.

## Reproduce the check

From the repository root with Python 3.10+ and no external dependencies, run

```sh
python reference.py
python -m unittest -v
```

With a 5 MHz carrier, sound speed 1540 m/s and a 4 kHz pulse repetition frequency (PRF), axial velocities separated by 0.616 m/s have identical wrapped phase. For an equal prior over −0.216 and +0.400 m/s, one PRF gives probabilities (0.5, 0.5). Add an independent 5 kHz observation at the phase predicted for +0.400 m/s and they become approximately (0.001, 0.999). This is an exact calculation on two hypotheses with von Mises concentration 10. The observation phases equal their noiseless predictions. These probabilities are conditional on that model and candidate set.

## First experiment to design

1. Simulate complex blood, a stronger moving tissue component and noise. Save true axial velocity, alias order, acquisition times and component signals. Split by independent flow realization before forming short packets.
2. Vary packet length, tissue strength and sampling schedule. Keep uniform-PRF ambiguous pairs as a negative control. Include a second PRF only when available. Model correlations if phase increments share IQ samples.
3. Compare lag-one autocorrelation after a documented clutter filter, spatial phase unwrapping and joint inference on matched inputs. Report alias log score, calibration, interval width and coverage, velocity RMSE and near-wall bias.
4. Audit a small [Waterloo carotid acquisition](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/waterloo-carotid) before any scaling. Verify transmit grouping, timestamps, demodulation, sign convention and subject splits. Processed vector fields are algorithmic comparators.

No recordings are bundled. Keep local measurements and generated outputs outside version control.
