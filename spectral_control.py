"""Learn the normalized hidden-tail spectrum. Compare with an input-blind prior."""

import json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from generative import OUT, features, tubes, js, spectra


def fit(data, length, seed):
    torch.manual_seed(seed)
    q = data[:, :128].reshape(-1, length)
    x = torch.Tensor(features(q[:, :4]))
    p = torch.Tensor(spectra(q[:, 4:]))
    base = p.mean(0).numpy()
    net = nn.Sequential(nn.Linear(65, 32), nn.SiLU(), nn.Linear(32, 128))
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    for _ in range(32):
        for j in torch.randperm(len(x)).split(128):
            loss = -(p[j] * net(x[j]).log_softmax(1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net, base


def main(cache):
    early = {n: q[m] for n, q, m, _, _ in tubes(cache)}
    rows = {}
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.3), layout="constrained")
    for i, (name, q, m, _, _) in enumerate(tubes(cache, start=18000)):
        q = q[m]
        x = torch.Tensor(features(q[:, :4]))
        rows[name] = {}
        for length in (32, 64, 128):
            ref = spectra(q[:, 4:length])
            preds = []
            for seed in range(33, 36):
                net, base = fit(early[name], length, seed)
                with torch.no_grad():
                    preds.append(net(x).softmax(1).numpy())
            p = np.mean(preds, 0)
            rows[name][length] = {
                "prior": js(base, ref),
                "network": js(p, ref),
                "shuffled": js(p[np.random.default_rng(42).permutation(len(p))], ref),
            }
            if length == 128:
                for s, c, label in [
                    (ref.mean(0), "#242c35", "Held out"),
                    (base, "#c06430", "Prior"),
                    (p.mean(0), "#137971", "Network"),
                ]:
                    ax[i].plot(
                        np.arange(-64, 64) / 64,
                        np.fft.fftshift(s),
                        color=c,
                        label=label,
                    )
                ax[i].set(
                    xlabel="Frequency / Nyquist",
                    ylabel="Mean normalized power",
                    title=name + " tube",
                )
                ax[i].legend(fontsize=8)
                ax[i].spines[["top", "right"]].set_visible(False)
    print(rows)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "spectral.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    fig.savefig(OUT / "spectral.png", dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
