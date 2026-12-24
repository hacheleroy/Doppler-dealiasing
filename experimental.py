"""Retrospective aliasing with 16 samples on a uniform or staggered clock."""

import json
from pathlib import Path
import sys
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from scipy.special import softmax
import matplotlib.pyplot as plt
import torch

from confidence import fit, predict
from selective import shortlist

OUT = Path("results/experimental")
DISK_URL = (
    "https://raw.githubusercontent.com/creatis-ULTIM/PyMUST/"
    "fe73cc3911a51b48b36095c2e0ad29c266532447/examples/data/PWI_disk.mat"
)


def disk(path):
    raw = loadmat(path, simplify_cells=True)
    p = raw["param"]
    rf = raw["RF"].astype(float)
    fs, fc, c = p["fs"], p["fc"], p["c"]
    assert rf.shape == (334, 128, 32) and not np.any(p["TXdelay"])
    t = np.arange(len(rf)) / fs + p["t0"]
    y = rf * np.exp(-2j * np.pi * fc * t[:, None, None])
    iq = sosfiltfilt(butter(5, 1.0e6, fs=fs, output="sos"), y, axis=0)
    ex = (np.arange(128) - 63.5) * p["pitch"]
    xs, zs = np.arange(-15.0, 15.01, 0.3), np.arange(10.0, 40.01, 0.3)
    img = []
    for z in zs * 0.001:
        dx = xs[:, None] * 0.001 - ex
        tau = (z + np.sqrt(z * z + dx * dx)) / c
        w = np.where(abs(dx) <= z / 3, 0.5 + 0.5 * np.cos(3 * np.pi * dx / z), 0)
        k = (tau - t[0]) * fs
        i = k.astype(int).clip(0, len(t) - 2)
        f = (k - i)[:, :, None]
        assert np.all((w == 0) | ((k >= 0) & (k < len(t) - 1)))
        v = (1 - f) * iq[i, np.arange(128)] + f * iq[i + 1, np.arange(128)]
        img.append((v * (w * np.exp(2j * np.pi * fc * tau))[:, :, None]).sum(1) / w.sum(1)[:, None])
    return np.array(img), c * p["PRF"] / (4 * fc)


def corr(y):
    a, b = y[..., :-1], y[..., 1:]
    return (b * a.conj()).sum(-1) / np.maximum(
        1e-30, np.sqrt((abs(a) ** 2).sum(-1) * (abs(b) ** 2).sum(-1))
    )


def clocks(k):
    if k < 2:
        raise ValueError("Decimation factor must be at least two")
    return np.arange(16) * k, np.r_[0, np.cumsum([k - 1, k + 1] * 7 + [k])]


def labels(x, k):
    return np.floor(k * x / 2 + 0.5).astype(int) + k // 2


def features(y):
    power = np.maximum(1e-30, np.mean(abs(y) ** 2, 1, keepdims=True))
    z = y[:, 1:] * y[:, :-1].conj() / power
    return torch.Tensor(np.hstack([z.real, z.imag]))


def synth(n, k, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    snr = rng.uniform(5, 30, (n, 1))
    tx = clocks(k)[1]
    y = np.exp(1j * np.pi * x[:, None] * tx)
    y += (rng.normal(size=y.shape) + 1j * rng.normal(size=y.shape)) * 10 ** (-snr / 20) / np.sqrt(2)
    return y, labels(x, k)


def train(k):
    y, label = synth(32768, k, 502)
    return fit(features(y), torch.LongTensor(label), 103, epochs=18, out=2 * (k // 2) + 1)


def estimate(y, net, k):
    # Uniform prior over frequencies. Fixed effective noise after power normalization.
    # Integrate out an unknown complex Gaussian amplitude in a single-tone model.
    x = (np.arange(128 * k) + 0.5) / (64 * k) - 1
    timing = clocks(k)[1]
    basis = np.exp(-1j * np.pi * timing[:, None] * x)
    prob = predict(net, features(y))
    mask = shortlist(prob)
    spec = abs(y @ basis) ** 2 / np.maximum((abs(y) ** 2).sum(1, keepdims=True), 1e-30)
    logp = 4 * spec
    order = labels(x, k)
    bank = order[:, None] == np.arange(prob.shape[1])
    bayes = softmax(logp, axis=1) @ bank
    hybrid = softmax(np.where(mask[:, order], logp, -np.inf), axis=1) @ bank
    return {"Neural": prob, "Bayes": bayes, "Hybrid": hybrid}, x[logp.argmax(1)]


def nonconformity(p):
    # Sum competing mass directly to avoid cancellation for saturated scores.
    return p @ (1.0 - np.eye(p.shape[1]))


def cutoff(p, label):
    values = nonconformity(p)[np.arange(len(p)), label]
    rank = int(np.ceil(0.9 * (len(p) + 1)))
    return np.sort(values)[rank - 1] if rank <= len(p) else np.inf


def score(y, ref, vmax, k, net, calibration, target_cal=None, remove_dc=False):
    truth = labels(ref / vmax, k)
    a, b = [y[:, t] for t in clocks(k)]
    if remove_dc:
        # Never use the full-rate mean for either decimated packet.
        a -= a.mean(1, keepdims=True)
        b -= b.mean(1, keepdims=True)
    base = vmax * np.angle(corr(a)) / (k * np.pi)
    preds, map_x = estimate(b, net, k)
    fold = truth != k // 2
    result = dict(
        count=len(y),
        folded=int(fold.sum()),
        nyquist=vmax / k,
        uniform_mae=np.mean(abs(base - ref)),
        staggered_mae=np.mean(abs(vmax * map_x - ref)),
        uniform_sign_flips=int(((base * ref < 0) & fold).sum()),
    )
    for name, p in preds.items():
        right = p.argmax(1) == truth
        inside = nonconformity(p) <= calibration[name]
        row = dict(
            accuracy=right.mean(),
            folded_accuracy=right[fold].mean() if fold.any() else None,
            coverage=inside[np.arange(len(y)), truth].mean(),
            size=inside.sum(1).mean(),
            brier=((p - (np.arange(p.shape[1]) == truth[:, None])) ** 2).sum(1).mean(),
        )
        if target_cal:
            new = nonconformity(p) <= target_cal[name]
            row.update(recal_coverage=new[np.arange(len(y)), truth].mean(), recal_size=new.sum(1).mean())
        result[name] = row
    return result, base, vmax * map_x


def baseline(k, net, remove_dc=False):
    y, truth = synth(4096, k, 503)
    if remove_dc:
        y -= y.mean(1, keepdims=True)
    limits = {name: cutoff(p, truth) for name, p in estimate(y, net, k)[0].items()}
    test, truth = synth(4096, k, 504)
    if remove_dc:
        test -= test.mean(1, keepdims=True)
    controls = {}
    for name, p in estimate(test, net, k)[0].items():
        controls[name] = dict(
            accuracy=np.mean(p.argmax(1) == truth),
            coverage=np.mean(nonconformity(p)[np.arange(len(test)), truth] <= limits[name]),
        )
    return limits, controls


def main(path):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    y, vmax = disk(path)
    c = corr(y)
    ref = vmax * np.angle(c) / np.pi
    power = np.mean(abs(y) ** 2, -1)
    mask = (abs(c) > 0.95) & (power > np.median(power))
    net = train(2)
    limits, controls = baseline(2, net)
    report, base, recovered = score(y[mask], ref[mask], vmax, 2, net, limits)
    # Spatially separated calibration and evaluation bands on one acquisition.
    top = mask & (np.arange(len(mask))[:, None] < 35)
    bottom = mask & (np.arange(len(mask))[:, None] >= 55)
    cal = {
        key: cutoff(p, labels(ref[top] / vmax, 2))
        for key, p in estimate(y[top][:, clocks(2)[1]], net, 2)[0].items()
    }
    held, _, _ = score(y[bottom], ref[bottom], vmax, 2, net, limits, cal)
    results = dict(
        source=DISK_URL,
        synthetic=controls,
        disk=report,
        calibration_count=int(top.sum()),
        lower_band=held,
        thresholds=limits,
        target_thresholds=cal,
    )
    print(results)
    (OUT / "disk.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.65), layout="constrained", sharey=True)
    for ax, values, title in zip(
        axes, [ref[mask], base, recovered], ["Native 10 kHz", "Uniform 5 kHz", "Staggered + Bayes"]
    ):
        arr = np.full(mask.shape, np.nan)
        arr[mask] = values
        im = ax.imshow(arr, cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=(-15, 15, 40, 10))
        ax.set(title=title, xlabel="Lateral position (mm)", facecolor="#ededed")
    axes[0].set_ylabel("Depth (mm)")
    fig.colorbar(im, ax=axes, shrink=0.84, label="Axial velocity (m/s)")
    fig.savefig(OUT / "disk.png", dpi=150)


if __name__ == "__main__":
    main(sys.argv[1])
