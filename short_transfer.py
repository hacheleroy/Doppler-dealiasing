"""Frozen four-pulse replay. No fitting or shot selection from future echoes."""

import urllib.request, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from short_iq import lag, save, OUT
from short_flow import features, restore, sample
from experimental import disk, corr, DISK_URL
from resolve import beamformer, NYQ
from flow_data import RangeReader


def tubes(cache, start=16000):
    import h5py, hdf5plugin

    r = RangeReader(cache / "flow")
    with h5py.File(r) as f:
        ref = f["custom/computed_references"]
        mask = ref["tube_mask"][()]
        pts = ref["coordinates"][()].reshape(*mask.shape, 3)
        tr = f["tracks/track_0"]
        s = tr["scan"]
        elem = f["probe/probe_geometry"][()]
        assert not np.any(elem[:, 0] == 0)
        data = tr["data/raw_data"]
        for k, name in [(1, "4 mm"), (2, "2 mm")]:
            iz, iy, ix = np.where(mask == k)
            z, y, x = [int(np.median(v)) for v in (iz, iy, ix)]
            box = np.s_[z - 32 : z + 32, y, x - 48 : x + 48]
            plane = pts[box].reshape(-1, 3).astype(float)
            roi = mask[box] == k
            a = beamformer(
                plane,
                elem,
                s["focus_distances"][()].item(),
                s["initial_times"][()].item(),
                s["tgc_gain_curve"][()],
            )
            left = a.multiply(np.tile(elem[:, 0] < 0, 320)).tocsr()
            left.eliminate_zeros()
            raw = data[start : start + 144, 0].astype("f")
            raw = np.ascontiguousarray(
                (raw[..., 0] + 1j * raw[..., 1]).reshape(len(raw), -1).T
            )
            full = (a @ raw).reshape(*roi.shape, -1)
            l = (left @ raw).reshape(*roi.shape, -1) * 2
            right = 2 * full - l
            yield name, full, roi, NYQ, [l, right]


def phasor(x):
    return np.exp(1j * np.pi * x)


@torch.no_grad()
def replay(q, roi, vn, subs, cnn, flow):
    # Fixed disjoint late reference. Phantom mask comes from geometry.
    ref = q[..., 8:]
    if subs:
        ref = ref - ref.mean(-1, keepdims=True)
    c = corr(ref)
    if not subs:
        roi = (abs(c) > 0.95) & (
            (abs(ref) ** 2).mean(-1) > np.median((abs(ref) ** 2).mean(-1))
        )
    use = roi & (abs(c) > 0.8)
    v = np.angle(c) / np.pi
    y = q[..., :4].copy()
    held = q[..., 4]

    def delta(x):
        return x - x.mean(-1, keepdims=True)

    def predict(x, gen=False):
        scale = max(float(np.median(np.sqrt(np.mean(abs(np.diff(x)) ** 2, -1)))), 1e-10)
        f, r = features((x / scale)[None])
        d = sample(flow, f)[:, 0].numpy() if gen else cnn(f).numpy()
        speed = d[:, 0]
        u = (d[:, 1] + 1j * d[:, 2]) * r[0] * scale
        return speed.mean(0), x[..., -1] + (u * (phasor(speed) - 1)).mean(0)

    # The simple prediction layer holds tissue fixed for a single step.
    raw = lag(y)
    dc = lag(delta(y))
    models = {
        "persistence": (np.zeros_like(v), y[..., -1]),
        "Kasai": (raw, y[..., -1] * phasor(raw)),
        "centred": (dc, y.mean(-1) + delta(y)[..., -1] * phasor(dc)),
        "CNN": predict(y),
        "flow": predict(y, True),
    }
    if subs:
        split = [predict(u[..., :4]) for u in subs]
        models["split CNN"] = tuple(np.mean(a, axis=0) for a in zip(*split))
        z = sum(corr(delta(u[..., :4])) for u in subs)
        phi = np.angle(z) / np.pi
        models["split phase"] = (phi, y.mean(-1) + delta(y)[..., -1] * phasor(phi))
    assert use.sum() > 0
    stats = {}
    for name, (pred, next_iq) in models.items():
        stats[name] = dict(
            mae_m_s=float(vn * np.mean(abs(pred - v)[use])),
            full_roi_mae=float(vn * np.mean(abs(pred - v)[roi])),
            next_iq_error_ratio=float(
                np.linalg.norm((next_iq - held)[roi])
                / np.linalg.norm((y[..., -1] - held)[roi])
            ),
        )
    return dict(
        shape=list(q.shape),
        selected=int(use.sum()),
        roi=int(roi.sum()),
        nyquist=float(vn),
        scores=stats,
    )


def plot(rows):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.55), layout="constrained")
    names = list(rows["4 mm"]["scores"])
    colors = ["#697b88", "#006d77", "#c55036"]
    for i, (label, r) in enumerate(rows.items()):
        for a, k in zip(ax, ["mae_m_s", "next_iq_error_ratio"]):
            a.scatter(
                [s[k] for s in r["scores"].values()],
                np.arange(len(r["scores"])) + (i - 1) * 0.18,
                label=label,
                color=colors[i],
                s=24,
            )
    for a, title, x in zip(
        ax,
        ["A   Agreement with later echoes", "B   Predicting the fifth echo"],
        ["Velocity MAE (m/s)", "Complex IQ error / persistence error"],
    ):
        a.set_yticks(range(len(names)), names)
        a.invert_yaxis()
        a.set(title=title, xlabel=x)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.2)
    ax[0].legend(loc="lower right", fontsize=8)
    ax[1].axvline(1, color="#333333", ls=":", lw=1)
    fig.savefig(OUT / "transfer.png", dpi=165)


def main(cache):
    torch.manual_seed(1018)
    cnn, flow = restore(False), restore(True)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "disk.mat"
    if not path.exists():
        urllib.request.urlretrieve(DISK_URL, path)
    q, v = disk(path)
    rows = {"Disk": replay(q, None, v, [], cnn, flow)}
    for name, q, m, v, subs in tubes(cache):
        rows[name] = replay(q, m, v, subs, cnn, flow)
    print(rows)
    save("transfer", rows)
    plot(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
