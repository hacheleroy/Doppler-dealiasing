"""Joint velocity and last-frame blood IQ regression / conditional flow matching."""

import json
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from short_iq import LENGTHS, OUT, VN, simulate, target, save

torch.set_num_threads(2)


def features(q):
    n = q.shape[-1]
    ref = np.exp(1j * np.angle(q[..., -1]))
    a = [np.full(q.shape[:-1], np.log2(n) / 5)]
    for y in [q, np.diff(q), np.diff(q, n=2)]:
        if y.shape[-1] == 0:
            a.extend([np.zeros_like(a[0])] * 5)
            continue
        rms = np.sqrt((abs(y) ** 2).mean(-1) + 1e-10)
        c = (y[..., 1:] * y[..., :-1].conj()).sum(-1) / (rms**2 * y.shape[-1])
        last = y[..., -1] * ref.conj() / rms
        a.extend([np.log(rms) / 4, c.real, c.imag, last.real, last.imag])
    return torch.tensor(np.stack(a, 1), dtype=torch.float32), ref


def data(seed, count):
    q, u, b, v, m, db, p = simulate(count, seed)
    data = []
    for n in LENGTHS:
        f, r = features(q[..., :n])
        y = u[..., n - 1] * r.conj()
        a = torch.tensor(
            np.stack([target(v, p, n), y.real, y.imag], 1), dtype=torch.float32
        )
        data.append((f, a, torch.tensor(m)))
    return data


def model(flow):
    return nn.Sequential(
        nn.Conv2d(20 if flow else 16, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 3, 1),
    )


def mix(f, x, t):
    return torch.cat([f, x, t.expand_as(x[:, :1])], 1)


def train():
    torch.manual_seed(720)
    parts = [d for s in range(6) for d in data(72001 + s, 128)]
    F, A, M = [torch.cat(items) for items in zip(*parts)]
    del parts
    for flow in (False, True):
        net = model(flow)
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        for epoch in range(9):
            avg = 0
            for ids in torch.randperm(len(M)).split(32):
                f, a, m = F[ids], A[ids], M[ids]
                if flow:
                    t = torch.rand(len(ids), 1, 1, 1)
                    z = torch.randn_like(a)
                    f = mix(f, (1 - t) * z + t * a, t)
                    a = a - z
                err = (net(f) - a).square()
                loss = ((err[:, 0] * 2 + err[:, 1:].mean(1)) * (0.2 + m.float())).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                avg += loss.item()
            print(flow, epoch, round(avg, 3))
        torch.save(net.state_dict(), OUT / ("flow.pt" if flow else "cnn.pt"))


def restore(flow):
    net = model(flow)
    net.load_state_dict(
        torch.load(OUT / ("flow.pt" if flow else "cnn.pt"), weights_only=True)
    )
    return net.eval()


@torch.no_grad()
def sample(net, f, num=32, steps=10):
    draws = []
    for _ in range(num):
        x = torch.randn(len(f), 3, *f.shape[2:])
        for j in range(steps):
            x = x + net(mix(f, x, x.new_full((len(f), 1, 1, 1), j / steps))) / steps
        draws.append(x)
    return torch.stack(draws)


def score(a, x, m):
    v = a[:, 0]
    fold = v.abs() > 1
    e = (v - x[:, 0]) * VN
    return dict(
        rmse=[float(e[k].square().mean().sqrt()) for k in (m, m & ~fold, m & fold)],
        blood_nrmse=float(
            (
                (a[:, 1:] - x[:, 1:]).square().sum(1)[m].sum()
                / a[:, 1:].square().sum(1)[m].sum()
            ).sqrt()
        ),
    )


@torch.no_grad()
def test():
    torch.manual_seed(817)
    cnn, flow = restore(False), restore(True)
    rows = {}
    for n, (f, a, m) in zip(LENGTHS, data(71601, 96)):
        y = cnn(f)
        d = sample(flow, f)
        v = d[:, :, 0]
        truth = a[:, 0]
        lo, hi = torch.quantile(v, torch.tensor([0.05, 0.95]), dim=0)
        cover = (lo <= truth) & (truth <= hi)
        fold = truth.abs() > 1
        crps = (v - truth).abs().mean(0) - 0.5 * (v[:16] - v[16:]).abs().mean(0)
        rows[n] = dict(
            cnn=score(a, y, m),
            flow=score(a, d.mean(0), m),
            coverage=[float(cover[k].float().mean()) for k in (m, m & ~fold, m & fold)],
            mean_width=float((hi - lo)[m].mean() * VN),
            crps=float(crps[m].mean() * VN),
            brier=float(
                ((v.abs() > 1).float().mean(0) - fold.float()).square()[m].mean()
            ),
        )
        print(n, rows[n])
    save(
        "learned",
        dict(
            train_fields=768,
            test_fields=96,
            columns=["all", "unfolded", "folded"],
            scores=rows,
        ),
    )
    plot(rows)


def plot(rows):
    ctrl = json.loads((OUT / "controls.json").read_text())["rmse_m_s"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.55), layout="constrained")
    for name, color in [
        ("raw", "#97a1ab"),
        ("svd", "#7262a1"),
        ("pencil", "#bf902f"),
        ("cnn", "#006d77"),
        ("flow", "#c55036"),
    ]:
        ax[0].plot(
            LENGTHS,
            [
                (
                    rows[n][name]["rmse"][0]
                    if name in rows[n]
                    else ctrl[str(n)].get(name, [np.nan])[0]
                )
                for n in LENGTHS
            ],
            ".-",
            label=name.upper(),
            color=color,
        )
    ax[0].set_ylabel("Velocity RMSE (m/s)")
    ax[0].legend(fontsize=8, ncol=2)
    for name, color in [("cnn", "#006d77"), ("flow", "#c55036")]:
        ax[1].plot(
            LENGTHS,
            [rows[n][name]["blood_nrmse"] for n in LENGTHS],
            ".-",
            color=color,
            label=name.upper(),
        )
    ax[1].plot(
        LENGTHS,
        [ctrl[str(n)]["svd_blood_nrmse"] for n in LENGTHS],
        ".-",
        color="#7262a1",
        label="SVD",
    )
    ax[1].set_yscale("log")
    ax[1].set_ylabel("Blood IQ error / blood norm")
    ax[1].legend(fontsize=8)
    for i, name in enumerate(["All", "Unfolded", "Folded"]):
        ax[2].plot(
            LENGTHS,
            [100 * rows[n]["coverage"][i] for n in LENGTHS],
            ".-",
            label=name,
            color=["#1b3853", "#006d77", "#c55036"][i],
        )
    ax[2].axhline(90, ls=":", color="k")
    ax[2].set_ylim(0, 104)
    ax[2].legend(fontsize=8)
    ax[2].set_ylabel("90% interval coverage (%)")
    for a, title in zip(
        ax, ["A   Axial speed", "B   Last echo", "C   Flow calibration"]
    ):
        a.set(title=title, xlabel="Consecutive pulses", xscale="log")
        a.set_xticks(LENGTHS, LENGTHS)
        a.minorticks_off()
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "short.png", dpi=165)


if __name__ == "__main__":
    train()
    test()
