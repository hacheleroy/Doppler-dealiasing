"""Paired seed sensitivity and illustrative conditional draws from the spectral flow."""

import sys, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from spectrum_flow import records, target, features, fit, draw, scores, OUT


def study(cache, mice):
    early, m10, test = records(cache, mice)
    rows = {}
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.55), layout="constrained")
    for label, train in [("phantom", early), ("mixed", np.vstack([early, m10]))]:
        x, p = features(train[:, :4]), target(train)
        rows[label] = {}
        for seed in range(771, 774):
            model = fit(x, p, seed)
            rows[label][seed] = {}
            for name, y in test.items():
                ref = target(y)
                out = draw(model, features(y[:, :4]), np.random.default_rng(413))
                rows[label][seed][name] = scores(out, ref)
                # Same fixed row across domains, selected independently of the result.
                names = ["2 mm", "Disk", "Mouse 12"]
                if name in names and seed == 771 and label == "mixed":
                    a = ax[names.index(name)]
                    # DFT order is 1..13, -14..-1.
                    order = np.r_[13:27, 0:13]
                    freq = np.r_[-14:0, 1:14] / 14
                    q = out[0][:, order]
                    lo, hi = np.quantile(q, [0.05, 0.95], axis=0)
                    a.fill_between(
                        freq, lo, hi, color="#b5e0dc", label="90% pointwise interval"
                    )
                    a.plot(freq, q.mean(0), color="#087f70", label="Predicted mean")
                    a.plot(freq, ref[0, order], color="#a64622", label="Observed")
                    a.set(
                        title=name,
                        xlabel="Frequency / Nyquist",
                        ylabel="Power fraction",
                    )
                    a.spines[["top", "right"]].set_visible(False)
            print(label, seed, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "seeds.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        frameon=False
    )
    fig.savefig(OUT / "examples.png", dpi=150)


if __name__ == "__main__":
    study(Path(sys.argv[1]), Path(sys.argv[2]))
