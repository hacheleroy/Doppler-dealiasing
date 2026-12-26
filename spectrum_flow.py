"""Conditional affine flow on log ratios of hidden Doppler spectral power."""

import json, sys, urllib.request
from pathlib import Path
import numpy as np
from scipy.linalg import helmert
from scipy.special import softmax
from scipy.spatial import cKDTree
import torch
from torch import nn
import matplotlib.pyplot as plt
from experimental import disk, DISK_URL
from short_transfer import tubes
from self_supervised import features
from generative import js, OUT

H = helmert(27)


def target(y):
    # Hidden echoes 5..32 only. DC is omitted. No padding or future-based mask.
    p = abs(np.fft.fft(y[:, 4:32].astype(complex), axis=1)[:, 1:]) ** 2
    return p / p.sum(1, keepdims=True).clip(min=1e-30)


def transform(p):
    return np.log(p.clip(min=1e-10)) @ H.T


def spectrum(z):
    return softmax(z @ H, axis=-1)


class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(65, 48), nn.SiLU(), nn.Linear(48, 24))
        self.blocks = nn.ModuleList()
        for _ in range(6):
            layer = nn.Sequential(nn.Linear(37, 64), nn.SiLU(), nn.Linear(64, 26))
            nn.init.zeros_(layer[-1].weight)
            nn.init.zeros_(layer[-1].bias)
            self.blocks.append(layer)

    def forward(self, y, x, inverse=False):
        ctx = self.context(x)
        det = 0
        order = range(len(self.blocks))
        for i in reversed(order) if inverse else order:
            a, b = y.chunk(2, -1)
            if i % 2:
                a, b = b, a
            u, t = self.blocks[i](torch.cat([a, ctx], -1)).chunk(2, -1)
            u = 0.8 * u.tanh()
            if inverse:
                b = (b - t) * (-u).exp()
                det = det - u.sum(-1)
            else:
                b = b * u.exp() + t
                det = det + u.sum(-1)
            y = torch.cat([b, a] if i % 2 else [a, b], -1)
        return y, det


def fit(x, p, seed=771):
    torch.manual_seed(seed)
    model = Flow()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    y = torch.Tensor(transform(p))
    x = torch.Tensor(x)
    for _ in range(28):
        for j in torch.randperm(len(x)).split(256):
            z, ld = model(y[j], x[j])
            loss = (0.5 * (z * z).sum(1) - ld).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def draw(model, x, g, count=96):
    output = []
    for q in np.array_split(x, 1 + len(x) // 128):
        z = torch.Tensor(g.normal(size=(len(q) * count, 26)))
        a, _ = model(z, torch.Tensor(np.repeat(q, count, axis=0)), True)
        output.append(spectrum(a.numpy().reshape(len(q), count, 26)))
    return np.concatenate(output)


def scores(draws, p):
    # Euclidean energy score on square-root power, independent pairs.
    u = np.sqrt(draws)
    a, b = np.split(u, 2, axis=1)
    norm = lambda z: np.linalg.norm(z, axis=-1).mean()
    es = norm(u - np.sqrt(p[:, None])) - 0.5 * norm(a - b)
    # Strictly positive frequencies, excluding the Nyquist bin.
    mass = lambda x: x[..., :13].sum(-1)
    l, h = np.quantile(mass(draws), [0.05, 0.95], axis=1)
    return dict(
        js=js(draws.mean(1), p),
        energy=float(es),
        coverage=float(np.mean((l <= mass(p)) & (mass(p) <= h))),
        width=float((h - l).mean()),
    )


def records(cache, mice):
    cache.mkdir(exist_ok=True, parents=True)
    file = cache / "disk.mat"
    if not file.exists():
        urllib.request.urlretrieve(DISK_URL, file)
    z, _ = disk(file)
    u, v = np.mgrid[-50:51, -50:51]
    test = {"Disk": z[u * u + v * v <= 23**2]}
    early = []
    for name, q, m, _, _ in tubes(cache):
        early.append(q[m][:, :128].reshape(-1, 32))
    for name, q, m, _, _ in tubes(cache, start=18000):
        test[name] = q[m][:, :128].reshape(-1, 32)

    def mouse(i):
        # Use a fixed spatial grid, without SVD or selection on future power.
        return (
            np.load(mice / f"iq{i}.npy")[4::8, 4::8, :96]
            .reshape(-1, 32)
            .astype(complex)
        )

    test.update({"Mouse 11": mouse(11), "Mouse 12": mouse(12)})
    return np.vstack(early), mouse(10), test


def study(cache, mice):
    early, m10, test = records(cache, mice)
    rows = {}
    for label, train in [("phantom", early), ("mixed", np.vstack([early, m10]))]:
        x, p = features(train[:, :4]), target(train)
        model = fit(x, p)
        tree = cKDTree(x)
        rows[label] = {}
        for name, y in test.items():
            rng = np.random.default_rng(413)
            obs = features(y[:, :4])
            ref = target(y)
            out = draw(model, obs, rng)
            ix = tree.query(obs, k=32)[1]
            knn = p[np.take_along_axis(ix, rng.integers(32, size=(len(y), 96)), axis=1)]
            row = dict(
                packets=len(y),
                flow=scores(out, ref),
                neighbors=scores(knn, ref),
                shuffled=scores(out[rng.permutation(len(y))], ref),
            )
            rows[label][name] = row
            print(label, name, row, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "density.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    names = ["4 mm", "2 mm", "Disk", "Mouse 11", "Mouse 12"]
    for axis, key, title in zip(
        ax,
        ["energy", "coverage", "width"],
        ["A   Energy score", "B   Coverage", "C   Interval width"],
    ):
        for i, (setname, method, legend, c) in enumerate(
            [
                ("phantom", "flow", "Flow, tubes", "#bd6036"),
                ("mixed", "neighbors", "Neighbors, mixed", "#425d83"),
                ("mixed", "flow", "Flow, mixed", "#0c7d70"),
            ]
        ):
            axis.bar(
                np.arange(5) + 0.25 * (i - 1),
                [rows[setname][a][method][key] for a in names],
                0.245,
                label=legend,
                color=c,
            )
        axis.set_xticks(np.arange(5), names, rotation=35, ha="right")
        axis.set_title(title)
        axis.spines[["top", "right"]].set_visible(False)
    ax[1].axhline(0.9, ls=":", color=".2")
    ax[1].set_ylim(0, 1.05)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        frameon=False,
    )
    fig.savefig(OUT / "density.png", dpi=150)


if __name__ == "__main__":
    study(Path(sys.argv[1]), Path(sys.argv[2]))
