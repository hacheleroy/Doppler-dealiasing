"""Sparse 3D DAS for Resolve Stroke, Open-H-RF, CC BY 4.0. Credits in README."""

from pathlib import Path
import sys
import json
import numpy as np
from scipy.sparse import csr_matrix
import matplotlib.pyplot as plt
import torch

from experimental import OUT, corr, baseline, score, train
from flow_data import RangeReader, URL, BLOCK

PRF = 4000
FC = 2031250
C = 1540
NYQ = PRF * C / (4 * FC)


def beamformer(points, elements, focus, t0, gain, sign=1):
    tx = np.linalg.norm(points - [0, 0, focus], axis=1) - abs(focus)
    rx = np.linalg.norm(points[:, None, :] - elements[None, :, :], axis=2)
    tau = (tx[:, None] + rx) / C
    k = (tau - t0) * FC
    i = np.floor(k).astype(int)
    if i.min() < 0 or i.max() + 1 >= len(gain):
        raise ValueError("Outside receive gate")
    n = len(elements)
    phase = np.exp(sign * 2j * np.pi * FC * tau) / n
    cols = i * n + np.arange(n)
    rows = np.broadcast_to(np.arange(len(points))[:, None], i.shape)
    return sum(
        csr_matrix(
            ((phase * w / gain[i + j]).ravel(), (rows.ravel(), (cols + j * n).ravel())),
            shape=(len(points), len(gain) * n),
            dtype=np.complex64,
        )
        for j, w in enumerate((1 - (k - i), k - i))
    )


def extract(folder, sign=1, *, prefetch=True):
    import h5py
    import hdf5plugin  # registers HDF5 filters

    r = RangeReader(folder / "flow")
    if prefetch:
        for start in (0, 1000):
            r.warm(start * BLOCK, (start + 10) * BLOCK)
    with h5py.File(r, "r") as f:
        track = f["tracks/track_0"]
        d = track["data/raw_data"]
        s = track["scan"]
        assert d.shape == (20000, 1, 320, 256, 2)
        assert s["sound_speed"][()].item() == C
        for key in ["demodulation_frequency", "sampling_frequency", "center_frequency"]:
            assert np.isclose(s[key][()].item(), FC)
        g = f["custom/computed_references"]
        m = g["tube_mask"][()]
        idx = np.concatenate(
            [np.flatnonzero(m == i)[np.linspace(0, (m == i).sum() - 1, 800, dtype=int)] for i in [1, 2]]
        )
        pts = g["coordinates"][()].reshape(-1, 3)[idx].astype(float)
        v = g["velocity_radial_avg"][()].ravel()[idx]
        points = np.vstack([pts, pts + [0, 0.006, 0]])
        a = beamformer(
            points,
            f["probe/probe_geometry"][()],
            s["focus_distances"][()].item(),
            s["initial_times"][()].item(),
            s["tgc_gain_curve"][()],
            sign,
        )
        clips = []
        for start in [0, 16000]:
            iq = d[start : start + 144, 0].astype(np.float32)
            x = iq[..., 0] + 1j * iq[..., 1]
            clips.append((a @ np.ascontiguousarray(x.reshape(len(x), -1).T)).astype(complex))
    return np.array(clips), pts, v


def main(folder):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    clips, _, v = extract(folder)
    centered = clips - clips.mean(-1, keepdims=True)
    power = np.mean(abs(centered) ** 2, -1)
    gain = 10 * np.log10(power[1] / power[0])
    c = corr(centered[1])
    ref = NYQ * np.angle(c) / np.pi
    report = dict(source=URL, starts=[0, 16000], frames=144, native_nyquist=NYQ, tubes={}, synthetic={})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    styles = [("#17677c", "4 mm"), ("#ce6d33", "2 mm")]
    for j, (color, name) in enumerate(styles):
        ids = np.arange(800) + 800 * j
        use = ids[(gain[ids] > 6) & (abs(c[ids]) > 0.8)]
        valid = use[np.isfinite(v[use])]
        report["tubes"][name] = dict(
            total=len(ids),
            selected=len(use),
            gain_db=np.median(gain[ids]),
            background_gain_db=np.median(gain[ids + 1600]),
            vendor_count=len(valid),
            vendor_correlation=np.corrcoef(ref[valid], v[valid])[0, 1],
            vendor_median_absolute_difference=np.median(abs(ref[valid] - v[valid])),
            vendor_beyond_nyquist=int((abs(v[ids]) > NYQ).sum()),
        )
        axes[0].scatter(v[valid], ref[valid], color=color, s=4, alpha=0.55, label=name)
    for k in (2, 4, 8):
        net = train(k)
        limits, controls = baseline(k, net, remove_dc=True)
        report["synthetic"][str(k)] = controls
        for j, (color, name) in enumerate(styles):
            ids = np.arange(800) + 800 * j
            use = ids[(gain[ids] > 6) & (abs(c[ids]) > 0.8)]
            run, a, b = score(clips[1, use, 10:], ref[use], NYQ, k, net, limits, remove_dc=True)
            report["tubes"][name][str(k)] = run
            print(k, name, run)
            if k == 4:
                for ax, y in zip(axes[1:], [a, b]):
                    ax.scatter(ref[use], y, color=color, s=4, alpha=0.5)
    axes[0].legend(markerscale=2, fontsize=8)
    for ax, title, xlabel, ylabel in zip(
        axes,
        ["Full bolus vs clip", "Uniform 1 kHz", "Staggered + Bayes"],
        ["Device map (m/s)", "Native (m/s)", "Native (m/s)"],
        ["Native (m/s)", "Estimate (m/s)", "Estimate (m/s)"],
    ):
        ax.axline((0, 0), slope=1, c=".35", ls="--", zorder=-1)
        ax.set(
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            xlim=(-1.5, 0.6) if ax == axes[0] else (-0.8, 0.8),
            ylim=(-0.8, 0.8),
        )
        ax.grid(alpha=0.15)
    fig.savefig(OUT / "resolve.png", dpi=140)
    (OUT / "resolve.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
