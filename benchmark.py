"""Short-packet Doppler benchmark. SI units, complex baseband, pulse-echo geometry.

Run from the repository root with OPENBLAS_NUM_THREADS=1 python benchmark.py.
"""
from dataclasses import dataclass, replace, asdict
from pathlib import Path
import csv
import json

import numpy as np
from scipy.special import logsumexp

C = 1540.0
GRID = np.arange(-1000, 1001) / 500.0
SEED = 220126
COUNT = 512
OUT = Path("results")


@dataclass(frozen=True)
class Acquisition:
    n: int = 16
    f0: float = 5e6
    prfs: tuple = (4000, 4500)
    tissue_db: float = 30.
    snr_db: float = 20.
    coherence: float = .002
    tissue_speeds: tuple = (-.008, 0., .008)

    @property
    def times(self):
        return np.r_[0., np.cumsum(1 / np.resize(self.prfs, self.n - 1))]

    @property
    def period(self):
        return C * self.prfs[0] / (2 * self.f0)

    def phasor(self, speed):
        return np.exp(4j * np.pi * self.f0 / C * np.multiply.outer(speed, self.times))

    @property
    def blood(self):
        return np.exp(-np.abs(np.subtract.outer(self.times, self.times)) / self.coherence)


def simulate(a, velocities, rng, tissue_velocity=None):
    """Draw independent speckle, coherent moving tissue and white noise."""
    count = len(velocities)
    def cn(n):
        z = rng.normal(size=(count, n, 2))
        return (z[..., 0] + 1j * z[..., 1]) / np.sqrt(2.)

    u = rng.choice(a.tissue_speeds, count) if tissue_velocity is None else tissue_velocity
    b = (cn(a.n) @ np.linalg.cholesky(a.blood).T) * a.phasor(velocities)
    t = cn(1) * a.phasor(u) * 10**(a.tissue_db / 20)
    e = cn(a.n) * 10**(-a.snr_db / 20)
    return b, t, e


def log_likelihood(a, y, grid=GRID):
    """Exact finite mixture. Whiten blood + noise and update for rank-one tissue.

    After demodulation, B = R + noise*I is common to all candidates. For the
    complex normal density use -log det(C) - y^H C^-1 y, omitting only terms
    independent of velocity. The measurement ensemble is never differenced.
    """
    base = a.blood + np.eye(a.n) * 10**(-a.snr_db / 10)
    precision = np.linalg.inv(base)
    phase = a.phasor(grid)
    outer = (y[:, :, None].conj() * y[:, None, :]).reshape(len(y), -1)
    inv = precision[None] * phase[:, :, None] * phase[:, None, :].conj()
    common = -(outer @ inv.reshape(len(grid), -1).T).real
    power = 10**(a.tissue_db / 10)
    components = []
    for tissue in a.phasor(a.tissue_speeds):
        vector = (phase.conj() * tissue) @ precision.T * phase
        denom = 1 / power + (vector @ tissue.conj()).real
        components.append(np.abs(y @ vector.conj().T)**2 / denom - np.log(denom))
    return common + logsumexp(components, axis=0) - np.log(len(components))


def posterior(a, y, grid=GRID):
    ll = log_likelihood(a, y, grid)
    return np.exp(ll - logsumexp(ll, axis=1, keepdims=True))


def kasai(a, y):
    """Lag-one autocorrelation using only intervals at the first PRF."""
    lags = np.resize(a.prfs, a.n - 1) == a.prfs[0]
    pair = y[:, 1:] * y[:, :-1].conj()
    return np.angle(pair[:, lags].sum(axis=1)) * a.period / (2 * np.pi)


def lag_fit(a, y, grid=GRID):
    """Fit one common velocity to all adjacent IQ products by phase alignment."""
    z = y[:, 1:] * y[:, :-1].conj()
    q = a.phasor(grid)
    score = (z @ (q[:, 1:].conj() * q[:, :-1]).T).real
    return closest_peak(score, grid)


def closest_peak(score, grid):
    # For exact aliases, select the closest to zero, then the lower velocity.
    near = score >= score.max(axis=1, keepdims=True) - 1e-8
    return grid[np.argmin(np.where(near, abs(grid), np.inf), axis=1)]


def rmse(e):
    return float(np.sqrt(np.mean(e**2)))


def evaluate(a, velocities, name, actual=None):
    # Reset for each design so measurements at fixed n share the same innovations.
    b, t, e = simulate(actual or a, velocities, np.random.default_rng(SEED + 1))
    y = b + t + e
    p = posterior(a, y)
    v_mean = p @ GRID
    v_map = closest_peak(np.log(np.maximum(p, 1e-300)), GRID)
    k = lambda v: np.floor(v / a.period + .5).astype(int)
    kg = k(GRID)
    orders = np.unique(kg)
    pk = p @ (kg[:, None] == orders)
    true_k = k(velocities)
    success = orders[pk.argmax(axis=1)] == true_k
    p_true = pk[np.arange(len(y)), np.searchsorted(orders, true_k)]
    cdf = p.cumsum(axis=1)
    lo, hi = [GRID[(cdf >= q).argmax(axis=1)] for q in (.025, .975)]
    # Centering a two-pulse packet forces its phase difference to pi.
    centered = y - y.mean(axis=1, keepdims=True)
    stats = dict(case=name, pulses=a.n, prfs_hz="/".join(map(str, a.prfs)),
                 carrier_mhz=a.f0/1e6, tissue_db=a.tissue_db, snr_db=a.snr_db,
                 coherence_ms=a.coherence*1000, duration_ms=a.times[-1]*1000,
                 n_packets=len(y), raw_kasai_rmse=rmse(kasai(a, y)-velocities),
                 centered_kasai_rmse=rmse(kasai(a, centered)-velocities) if a.n > 2 else None,
                 oracle_kasai_rmse=rmse(kasai(a, b+e)-velocities),
                 centered_lag_fit_rmse=rmse(lag_fit(a, centered)-velocities) if a.n > 2 else None,
                 oracle_lag_fit_rmse=rmse(lag_fit(a, b+e)-velocities),
                 mean_rmse=rmse(v_mean-velocities), map_rmse=rmse(v_map-velocities),
                 alias_accuracy=float(success.mean()),
                 alias_nll=float(-np.log(np.maximum(p_true, 1e-300)).mean()),
                 alias_brier=float(((pk-(orders==true_k[:, None]))**2).sum(axis=1).mean()),
                 coverage95=float(((lo <= velocities) & (velocities <= hi)).mean()),
                 width95=float((hi-lo).mean()))
    # Include paired observations sufficient for error bars and calibration checks.
    rep = np.column_stack([velocities, v_mean, v_map, kasai(a, y), kasai(a, b+e),
                           true_k, orders[pk.argmax(axis=1)], pk.max(axis=1), p_true, lo, hi])
    return stats, rep


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    v = rng.choice(GRID, COUNT)
    base = Acquisition()
    designs = [(f"{label}_{n}", replace(base, n=n, prfs=f), None)
               for label, f in [("uniform", (4000,)), ("dual5", (4000, 5000)),
                                ("dual45", (4000, 4500))]
               for n in (2, 4, 8, 16, 32)]
    for key, values in dict(tissue_db=[0, 20, 40, 60], snr_db=[0, 10, 40],
                            coherence=[.0005, .01], f0=[8e6],
                            prfs=[(2000,), (10000,)], tissue_speeds=[(0.,)]).items():
        for j, value in enumerate(values):
            designs.append((f"{key}_{j}", replace(base, **{key: value}), None))
    designs += [("wrong_tissue", replace(base, tissue_speeds=(0.,)), base),
                ("off_grid", base, None)]
    rows = []
    for name, a, actual in designs:
        vv = rng.uniform(-2, 2, COUNT) if name == "off_grid" else v
        stats, rep = evaluate(a, vv, name, actual)
        rows.append(stats)
        print(name, *(round(stats[k], 4) for k in
              ("mean_rmse", "map_rmse", "alias_accuracy", "coverage95", "width95")), flush=True)
        if name in ("uniform_16", "dual45_16", "dual5_16", "wrong_tissue"):
            np.savetxt(OUT / (name+".csv"), rep, delimiter=",", fmt="%.9g", comments="",
                       header="truth,mean,map,raw_kasai,oracle_kasai,k_true,k_mode,p_max,p_true,q025,q975")
    with (OUT/"metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(seed=SEED, n=COUNT, velocity_step=0.002, design=[
        dict(case=name, inference=asdict(a), simulation=asdict(actual or a)) for name,a,actual in designs])
    (OUT/"design.json").write_text(json.dumps(meta, indent=2)+"\n")
    # Same speed and normalized draws across timings. No random case selection.
    columns = [GRID]
    for f in [(4000,), (4000, 5000), (4000, 4500)]:
        a = replace(base, prfs=f)
        y = sum(simulate(a, np.array([1.4]), np.random.default_rng(SEED+2)))
        columns.append(posterior(a, y)[0])
    np.savetxt(OUT/"example.csv", np.array(columns).T, fmt="%.10g", delimiter=",",
               comments="", header="velocity,uniform,dual5,dual45")


if __name__ == "__main__":
    main()
