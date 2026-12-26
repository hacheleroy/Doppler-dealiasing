"""Condition a rotating AR process on four pulses and draw coherent continuations."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.special import softmax, rel_entr
import torch
import matplotlib.pyplot as plt
from packet_posterior import BANK, VELOCITY, infer, operators, prepare
from self_supervised import train, features
from short_transfer import tubes

OUT = Path("results/generative")
OP = operators()
PARAM = np.array([(*row, v) for row in BANK for v in VELOCITY])
T, R, NOISE, V = PARAM.T
A = R * np.exp(1j * np.pi * V)
INV = OP[0].reshape(-1, 4, 4)
TC = T[:, None] * np.ones((1, 4))
BC = A[:, None] ** np.arange(3, -1, -1)


def complex_noise(g, shape):
    return (g.normal(size=shape) + 1j * g.normal(size=shape)) / np.sqrt(2)


def distribution(y, net=None):
    if y.ndim != 2 or y.shape[1] != 4:
        raise ValueError("Expected four complex echoes")
    p, _, s, h = infer(y, OP)
    if net is not None:
        with torch.no_grad():
            h = h + net(torch.Tensor(features(y))).numpy()
    weights = (softmax(h, -1)[:, :, None] * p).reshape(len(y), -1)
    return weights, (s / OP[-1]).reshape(len(y), -1)


def means(y, weights, steps):
    # Average state means over all 1176 hypotheses before scoring.
    t = y @ np.einsum("hi,hij->hj", TC, INV).T
    b = y @ np.einsum("hi,hij->hj", BC, INV).T
    tissue = (t * weights).sum(1)
    return tissue, (b * weights) @ (A[:, None] ** np.arange(steps + 1))


def generate(y, w, energy, steps, g, draws=64):
    # Draw once per path. Conditional simulation via Gaussian residual correction.
    j = np.stack([g.choice(len(A), draws, p=p) for p in w])
    s = np.sqrt(np.take_along_axis(energy, j, axis=1) / g.gamma(4, size=j.shape))
    a = A[j]

    def cn():
        return complex_noise(g, j.shape) * s

    tissue = cn() * np.sqrt(T[j])
    blood = cn()
    innovation = np.sqrt(1 - R[j] ** 2)
    noise = np.sqrt(NOISE[j])
    fake = []
    for t in range(4):
        if t:
            blood = a * blood + innovation * cn()
        fake.append(blood + tissue + noise * cn())
    z = np.einsum("ndij,ndj->ndi", INV[j], y[:, None, :] - np.stack(fake, -1))
    tissue += (TC[j] * z).sum(-1)
    blood += (BC[j] * z).sum(-1)
    paths = np.empty((*j.shape, steps), complex)
    for t in range(steps):
        blood = a * blood + innovation * cn()
        paths[..., t] = tissue + blood + noise * cn()
    return paths


def energy_score(draws, truth):
    # Independent pairs, avoiding the finite-ensemble diagonal bias.
    a, b = np.split(draws, 2, axis=1)
    return (
        np.linalg.norm(draws - truth[:, None, :], axis=-1).mean()
        - 0.5 * np.linalg.norm(a - b, axis=-1).mean()
    )


def forecast_metrics(y, truth, mu, paths):
    err = lambda a: np.linalg.norm(a - truth)
    base = err(y[:, 3:4])
    lo, hi = np.quantile(paths.real, [0.05, 0.95], axis=1)
    return dict(
        ratio=float(err(mu) / base),
        mean4=float(err(y.mean(1, keepdims=True)) / base),
        energy=float(
            energy_score(paths, truth)
            / np.linalg.norm(truth - y[:, 3:4], axis=1).mean()
        ),
        real_coverage=float(np.mean((truth.real >= lo) & (truth.real <= hi))),
    )


def spectra(z, n=128):
    p = abs(np.fft.fft(z - z.mean(-1, keepdims=True), n=n, axis=-1)) ** 2
    return p / np.maximum(p.sum(-1, keepdims=True), 1e-40)


def js(p, q):
    mid = (p + q) / 2
    return float((rel_entr(p, mid) + rel_entr(q, mid)).sum(-1).mean() / 2)


def study(cache):
    # Fit once per tube using the first 40 frames of the earlier clip.
    early = {name: q[m] for name, q, m, v, _ in tubes(cache)}
    nets = {}
    for name, q in early.items():
        # prepare constructs auxiliary references, but train only uses y, ll and d of packets 0..7.
        nets[name] = train(prepare(q, 1.0, 16, True, OP), 501)
    rows, examples = {}, {}
    for name, q, m, v, _ in tubes(cache, start=18000):
        data = q[m].astype(complex)
        y = data[:, :4]
        rows[name] = {}
        for label, net in [("Bayes", None), ("Learned", nets[name])]:
            w, e = distribution(y, net)
            t, b = means(y, w, 124)
            paths = generate(y, w, e, 124, np.random.default_rng(12801))
            rows[name][label] = {}
            for length in (32, 64, 128):
                h = length - 4
                target = data[:, 4:length]
                metric = forecast_metrics(
                    y, target, t[:, None] + b[:, 1 : h + 1], paths[:, :, :h]
                )
                rows[name][label][length] = metric
                print("P0", name, label, length, metric, flush=True)
            examples[name, label] = paths
    for name, q, m, v, _ in tubes(cache, start=18000):
        data = q[m].astype(complex)
        raw = spectra(data[:, :4])
        for length in (32, 64, 128):
            ref = spectra(data[:, 4:length])
            for label in ("Bayes", "Learned"):
                spec = spectra(examples[name, label][:, :, : length - 4]).mean(1)
                row = rows[name][label][length]
                row.update(
                    js=js(spec, ref),
                    js_four=js(raw, ref),
                    js_flat=js(np.full_like(raw, 1 / 128), ref),
                )
                print(
                    "P1", name, label, length, row["js"], row["js_four"], row["js_flat"]
                )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "sequences.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    plot(rows)


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.55), layout="constrained")
    for i, (keys, title, unit) in enumerate(
        [
            (
                ["mean4", "ratio", "ratio"],
                "A   Forecast error",
                "IQ error / persistence",
            ),
            (
                ["energy", "energy"],
                "B   Predictive distribution",
                "Energy score / persistence",
            ),
            (["js_four", "js", "js"], "C   Spectrum", "JS divergence (nats)"),
        ]
    ):
        for j, k in enumerate(keys):
            method = "Learned" if j == len(keys) - 1 else "Bayes"
            label = (
                ("Four-echo mean" if i == 0 else "Four-echo FFT")
                if len(keys) == 3 and j == 0
                else method
            )
            vals = [r[method][h][k] for r in rows.values() for h in (32, 64, 128)]
            ax[i].bar(
                np.arange(6) + (j - (len(keys) - 1) / 2) * 0.26,
                vals,
                0.25,
                label=label,
                color=["#a6a6a6", "#c26433", "#117871"][j + 3 - len(keys)],
            )
        ax[i].set(
            xticks=range(6),
            xticklabels=["32", "64", "128"] * 2,
            xlabel="4 mm                 2 mm",
            title=title,
            ylabel=unit,
        )
        ax[i].axvline(2.5, color=".8", lw=0.8)
        ax[i].set_ylim(top=ax[i].get_ylim()[1] * 1.42)
        ax[i].legend(fontsize=8, loc="upper center", ncol=2)
        ax[i].spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "sequences.png", dpi=150)


if __name__ == "__main__":
    study(Path(sys.argv[1]))
