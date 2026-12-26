"""Paired synthetic tests of component recovery and alias order from four echoes."""

from pathlib import Path
import json
import numpy as np
from scipy.special import softmax
import matplotlib.pyplot as plt
from generative import OUT, complex_noise, VELOCITY

UNIFORM = np.arange(4.0)
IRREGULAR = np.array([0.0, 0.75, 2.25, 3.0])
DRIFT = np.linspace(-0.08, 0.08, 9)
ORDERS = np.arange(-1, 2)
POWER = 100
CORR = 0.94
NOISE = 0.1


def kernels(times, v, tissue):
    delta = np.subtract.outer(times, times)

    def phase(f):
        return np.exp(1j * np.pi * f[:, None, None] * delta)

    b = phase(v) * CORR ** abs(delta)
    c = POWER * phase(tissue)
    return b, c


def sample(times, seed=182, n=2048, drift=True, aliased=False):
    g = np.random.default_rng(seed)
    v = g.uniform(-1, 1, n)
    u = g.uniform(-0.08, 0.08, n) * int(drift)
    j = g.integers(3, size=n) if aliased else np.ones(n, dtype=int)
    b, _ = kernels(times, v + 2 * ORDERS[j], u)
    blood = (np.linalg.cholesky(b) @ complex_noise(g, (n, 4, 1)))[:, :, 0]
    tissue = (
        np.sqrt(POWER)
        * complex_noise(g, (n, 1))
        * np.exp(1j * np.pi * u[:, None] * times)
    )
    y = blood + tissue + np.sqrt(NOISE) * complex_noise(g, blood.shape)
    return y, blood, tissue, j


def estimate(y, times, drifts, orders):
    j, v, u = np.meshgrid(orders, VELOCITY, drifts, indexing="ij")
    b, c = kernels(times, (v + 2 * j).ravel(), u.ravel())
    cov = b + c + NOISE * np.eye(4)
    inv = np.linalg.inv(cov)
    det = np.linalg.slogdet(cov)[1]
    result = []
    for q in np.array_split(y, 1 + len(y) // 128):
        outer = np.einsum("bi,bj->bij", q.conj(), q).reshape(len(q), 16)
        ll = -(outer @ inv.reshape(-1, 16).T).real - det
        w = softmax(ll, axis=1)

        def mean(m):
            filt = (m @ inv).reshape(len(m), 16)
            return ((w @ filt).reshape(-1, 4, 4) @ q[..., None])[..., 0]

        result.append((mean(b), mean(c), w.reshape(len(q), len(orders), -1).sum(-1)))
    return tuple(np.concatenate(x) for x in zip(*result))


def separation():
    rows = {}
    for drifting in (False, True):
        y, b, c, _ = sample(UNIFORM, drift=drifting)
        mean = np.broadcast_to(y.mean(1, keepdims=True), y.shape)
        estimates = {"Centre": (y - mean, mean)}
        for name, u in [("Static", [0.0]), ("Motion", DRIFT)]:
            estimates[name] = estimate(y, UNIFORM, u, [0])[:2]
        rows["Moving" if drifting else "Static"] = {
            m: dict(
                blood=float(np.linalg.norm(x - b) / np.linalg.norm(b)),
                tissue=float(np.linalg.norm(z - c) / np.linalg.norm(c)),
            )
            for m, (x, z) in estimates.items()
        }
    return rows


def aliases():
    rows = {}
    for name, times in [("Uniform", UNIFORM), ("Irregular", IRREGULAR)]:
        y, _, _, j = sample(times, seed=904, n=3072, aliased=True)
        for label, u in [("Static", [0.0]), ("Motion", DRIFT)]:
            _, _, p = estimate(y, times, u, ORDERS)
            # Split ties equally, especially for exactly equivalent uniform samples.
            ties = np.isclose(p, p.max(-1, keepdims=True), rtol=0, atol=1e-8)
            truth = np.eye(3)[j]
            rows[name + " " + label] = dict(
                accuracy=float(
                    (truth * ties / ties.sum(1, keepdims=True)).sum(1).mean()
                ),
                brier=float(((p - truth) ** 2).sum(1).mean()),
                max_spread=float(np.ptp(p, axis=1).max()),
                confidence=float(p.max(1).mean()),
            )
    return rows


def main():
    s = separation()
    print("P2", s, flush=True)
    r = aliases()
    print("P3", r)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "controls.json").write_text(
        json.dumps(dict(separation=s, orders=r), indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.55), layout="constrained")
    for j, key in enumerate(["blood", "tissue"]):
        for i, (m, col) in enumerate(
            zip(["Centre", "Static", "Motion"], ["#9b9ba0", "#ce6536", "#127775"])
        ):
            ax[j].bar(
                np.arange(2) + 0.23 * (i - 1),
                [v[m][key] for v in s.values()],
                0.22,
                color=col,
                label=m,
            )
        ax[j].set(
            xticks=[0, 1],
            xticklabels=["Static tissue", "Moving tissue"],
            ylabel="Relative IQ error",
            title=["A   Blood", "B   Tissue"][j],
        )
        ax[j].set_ylim(top=ax[j].get_ylim()[1] * 1.4)
    ax[0].legend(fontsize=8, loc="upper center", ncol=3)
    for i, (m, col) in enumerate(zip(["Static", "Motion"], ["#ce6536", "#127775"])):
        ax[2].bar(
            np.arange(2) + 0.28 * (i - 0.5),
            [r[k + " " + m]["accuracy"] for k in ["Uniform", "Irregular"]],
            0.27,
            color=col,
            label=m,
        )
    ax[2].axhline(1 / 3, color=".2", ls=":", label="Chance")
    ax[2].set(
        xticks=[0, 1],
        xticklabels=["Uniform", "Irregular"],
        ylabel="Correct order fraction",
        ylim=(0, 1),
        title="C   Alias order",
    )
    ax[2].legend(fontsize=8, ncol=2)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "controls.png", dpi=150)


if __name__ == "__main__":
    main()
