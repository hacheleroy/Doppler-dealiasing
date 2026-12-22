"""One-pixel, single-component Doppler reference. SI units throughout."""
from math import cos, exp, fsum, pi, tau


def phase(velocity, prf, fc=5e6, c=1540.0):
    """Signed pulse-echo phase, positive for positive axial velocity."""
    if min(prf, fc, c) <= 0:
        raise ValueError("Positive PRF, carrier and speed of sound required")
    return (2 * tau * fc * velocity / (c * prf) + pi) % tau - pi


def posterior(velocities, observations, kappa=10.0):
    """Uniform prior over a finite velocity grid, independent von Mises errors.

    observations consists of (PRF in Hz, wrapped phase in radians) pairs.
    All measurements use the default carrier and sound speed in phase().
    """
    observations = list(observations)
    if not observations or kappa < 0:
        raise ValueError("Provide data and a nonnegative concentration")
    log_weights = [kappa * fsum(cos(y - phase(v, f)) for f, y in observations)
                   for v in velocities]
    if not log_weights:
        raise ValueError("Provide at least one candidate velocity")
    offset = max(log_weights)
    weights = [exp(x - offset) for x in log_weights]
    return [w / fsum(weights) for w in weights]


if __name__ == "__main__":
    candidates = [-0.216, 0.400]
    data = [(f, phase(candidates[1], f)) for f in (4000, 5000)]
    for n in (1, 2):
        print(f"{n} PRF(s):", dict(zip(candidates, posterior(candidates, data[:n]))))
