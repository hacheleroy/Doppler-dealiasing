"""Four-pulse fixed-rate inference. Fit mixture weights on a different recording."""

from pathlib import Path
import sys, json, urllib.request
import numpy as np
from scipy.special import softmax, logsumexp
import matplotlib.pyplot as plt
from short_transfer import tubes
from experimental import disk, corr, DISK_URL
from short_iq import lag

OUT = Path("results/packet")
VELOCITY = np.arange(-24, 25) / 24.5
BANK = [
    (t, r, n)
    for t in (0.0, 1.0, 100.0, 1.0e4)
    for r in (0.65, 0.94, 0.998)
    for n in (0.003, 0.1)
]


def covariance():
    # Normalized covariance of five IQ samples. Scale is integrated separately.
    d = np.subtract.outer(np.arange(5), np.arange(5))
    phase = np.exp(1j * np.pi * VELOCITY[:, None, None] * d)
    return np.stack([t + phase * r ** abs(d) + n * np.eye(5) for t, r, n in BANK])


def operators():
    c = covariance()
    h = c[..., :4, :4]
    inv = np.linalg.inv(h)
    w = (c[..., 4:5, :4] @ inv)[..., 0, :]
    var = (c[..., 4, 4] - (w * c[..., :4, 4]).sum(-1)).real
    assert var.min() > 0
    return inv, np.linalg.slogdet(h)[1], w, var


def infer(y, op):
    # Return one-step generative mixture components from just four observations.
    if y.shape[-1] != 4:
        raise ValueError("Four echoes required")
    inv, ld, w, var = op
    quad = np.einsum("bi,bj->bij", y.conj(), y).reshape(len(y), 16)
    e = (quad @ inv.reshape(-1, 16).T).real.reshape(len(y), *ld.shape).clip(min=1e-28)
    lp = -ld - 4 * np.log(e)
    # Jeffreys prior on common power. Equal prior for the discrete hypotheses.
    z = logsumexp(lp, (1, 2), keepdims=True)
    hyper = logsumexp(lp, axis=2)
    p = softmax(lp, axis=2)
    mu = (y @ w.reshape(-1, 4).T).reshape(e.shape)
    return p, mu, e * var, hyper - z[..., 0]


def forecast(y, op):
    p, mu, s, logmix = infer(y, op)
    # velocity in the principal range, an arithmetic posterior mean
    return p @ VELOCITY, (p * mu).sum(-1), logmix


def block(y, held, op):
    p, mu, s, logmix = infer(y, op)
    density = 4 / (np.pi * s) * (1 + abs(held[:, None, None] - mu) ** 2 / s) ** -5
    cdf = (np.exp(logmix)[..., None] * p).sum(1).cumsum(-1)
    bounds = VELOCITY[(cdf[:, :, None] < np.array([0.05, 0.95])).sum(1)]
    return p @ VELOCITY, (p * mu).sum(-1), logmix, (p * density).sum(-1), bounds


def stack(densities):
    # Combine experts by EM, giving equal total weight to each training recording.
    w = np.ones(len(BANK)) / len(BANK)
    for _ in range(100):
        new = []
        for d in densities:
            a = d * w
            new.append((a / a.sum(-1, keepdims=True)).mean(0))
        w = 0.99 * np.mean(new, 0) + 0.01 / len(BANK)
    return w


def clips(cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "disk.mat"
    if not path.exists():
        urllib.request.urlretrieve(DISK_URL, path)
    y, v = disk(path)
    c = corr(y[..., 20:])
    power = (abs(y[..., 20:]) ** 2).mean(-1)
    roi = (abs(c) > 0.95) & (power > np.median(power))
    yield "Disk", y[roi], v, 4, False
    for name, q, m, v, _ in tubes(cache):
        yield name, q[m], v, 16, True


def prepare(y, v, n, dc, op):
    ref = y[:, 5 * n :]
    c = corr(ref - ref.mean(-1, keepdims=True) if dc else ref)
    select = abs(c) > 0.8
    raw = (
        y[:, : 5 * n]
        .reshape(len(y), n, 5)
        .transpose(1, 0, 2)
        .reshape(-1, 5)
        .astype(complex)
    )
    obs = raw[:, :4]
    held = raw[:, 4]
    parts = [
        block(a[:, :4], a[:, 4], op)
        for a in np.array_split(raw, (len(raw) + 191) // 192)
    ]
    speed, echo, ll, density, bounds = [np.concatenate(vals) for vals in zip(*parts)]
    return dict(
        v=v,
        n=n,
        ref=np.angle(c) / np.pi,
        select=select,
        y=obs,
        held=held,
        speed=speed,
        echo=echo,
        ll=ll,
        d=density,
        bounds=bounds,
    )


def evaluate(a, w):
    y = a["y"]
    held = a["held"]
    v = a["v"]
    n = a["n"]
    sel = a["select"]
    shape = (n, len(sel))

    def error(speed, echo):
        x = np.abs((speed.reshape(shape) - a["ref"]) * v)
        num = abs(echo - held).reshape(shape) ** 2
        den = abs(y[:, -1] - held).reshape(shape) ** 2
        return dict(
            mae=float(x[:, sel].mean()),
            all_mae=float(x.mean()),
            ratio=float(np.sqrt(num.sum() / den.sum())),
            per_packet_mae=x[:, sel].mean(1).tolist(),
            per_packet_ratio=np.sqrt(num.sum(1) / den.sum(1)).tolist(),
        )

    raw = lag(y)
    center = y.mean(1)
    dc = lag(y - center[:, None])
    result = {
        "Persistence": error(np.zeros(len(y)), y[:, -1]),
        "Kasai": error(raw, y[:, -1] * np.exp(1j * np.pi * raw)),
        "Centred": error(dc, center + (y[:, -1] - center) * np.exp(1j * np.pi * dc)),
    }
    for key, weights in [("Bayes", np.exp(a["ll"])), ("Stack", w[None, :])]:
        z = error((weights * a["speed"]).sum(-1), (weights * a["echo"]).sum(-1))
        z["mean_log_density"] = float(np.log((weights * a["d"]).sum(-1)).mean())
        if key == "Bayes":
            lo, hi = a["bounds"].T.reshape(2, *shape)
            z["late_reference_in_interval"] = float(
                ((lo <= a["ref"]) & (a["ref"] <= hi))[:, sel].mean()
            )
            z["mean_width"] = float((hi - lo)[:, sel].mean() * v)
        result[key] = z
    return dict(
        n=n,
        roi=len(sel),
        selected=int(sel.sum()),
        nyquist=v,
        weights=w.tolist(),
        scores=result,
    )


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.55), layout="constrained")
    styles = ["#999999", "#c47a44", "#766699", "#146781", "#14976b"]
    for i, (name, r) in enumerate(rows.items()):
        for j, (k, s) in enumerate(r["scores"].items()):
            for a, key in zip(ax[:2], ["mae", "ratio"]):
                a.bar(
                    i + 0.16 * (j - 2),
                    s[key],
                    0.15,
                    color=styles[j],
                    label=k if i == 0 else None,
                )
        v = np.array(r["scores"]["Bayes"]["per_packet_ratio"])
        ax[2].scatter(
            np.arange(len(v)) + 1,
            v,
            color=["#766699", "#146781", "#c47a44"][i],
            s=22,
            label=name,
        )
    for a, title, unit in zip(
        ax,
        ["A   Late reference", "B   Fifth echo", "C   Bayes by packet"],
        ["Velocity MAE (m/s)", "IQ error / persistence", "IQ error / persistence"],
    ):
        a.set(title=title, ylabel=unit)
        a.spines[["top", "right"]].set_visible(False)
    for a in ax[:2]:
        a.set_xticks(np.arange(len(rows)), rows.keys())
    for a in ax[1:]:
        a.axhline(1, color="#333333", lw=1, ls=":")
    ax[0].legend(fontsize=7)
    ax[0].set_ylim(top=ax[0].get_ylim()[1] * 1.3)
    ax[2].set(xlabel="Packet index", xticks=[1, 4, 8, 12, 16])
    ax[2].legend(fontsize=7)
    fig.savefig(OUT / "packet.png", dpi=155)


def main(cache):
    op = operators()
    data = {name: prepare(q, v, n, dc, op) for name, q, v, n, dc in clips(cache)}
    rows = {}
    for name, a in data.items():
        train = [k for k in data if (k == "Disk") != (name == "Disk")]
        w = stack([data[k]["d"] for k in train])
        rows[name] = dict(train=train, **evaluate(a, w))
        print(name, rows[name]["selected"], rows[name]["roi"])
        for key, r in rows[name]["scores"].items():
            print(key, r["mae"], r["ratio"], r.get("mean_log_density"))
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "metrics.json").write_text(
        json.dumps(dict(bank=BANK, results=rows), indent=2, allow_nan=False) + "\n"
    )
    plot(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
