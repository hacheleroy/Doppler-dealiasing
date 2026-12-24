"""Posada-style integer lookup and single-tone MAP on identical 15-pulse packets."""

from pathlib import Path
import sys, json, urllib.request
import numpy as np
from scipy.special import softmax
import matplotlib.pyplot as plt
from experimental import clocks, corr, disk, labels, DISK_URL

OUT = Path("results/matched")


def lookup(y, k):
    # Unit is the native Nyquist velocity. Two alternating lags a,b are coprime.
    a, b = k - 1, k + 1
    if np.gcd(a, b) != 1 or y.shape[1] != 15:
        raise ValueError("Need coprime lags and 15 pulses")
    pair = y[:, 1:] * y[:, :-1].conj()
    pa, pb = [np.angle(pair[:, j::2].sum(1)) / np.pi for j in (0, 1)]
    # b*n_a - a*n_b = round((a*pb - b*pa)/2). Use one residue per native period.
    coeff = np.rint((a * pb - b * pa) / 2).astype(int)
    na = np.arange(a)
    lut = np.empty(a, dtype=int)
    lut[(b * na) % a] = na
    i = lut[coeff % a]
    j = (b * i - coeff) // a
    v = ((pa + 2 * i) + (pb + 2 * j)) / (a + b)
    return (v + 1) % 2 - 1


def tone(y, k):
    x = (np.arange(128 * k) + 0.5) / (64 * k) - 1
    atom = np.exp(-1j * np.pi * clocks(k)[1][:15, None] * x)
    spec = abs(y @ atom) ** 2 / np.maximum((abs(y) ** 2).sum(1, keepdims=True), 1.0e-30)
    post = softmax(4 * spec, axis=1)
    mass = post @ (labels(x, k)[:, None] == np.arange(k + 1))
    return x[spec.argmax(1)], mass


def evaluate(y, x, k, vmax, *, strata=False):
    lut = lookup(y, k)
    point, p = tone(y, k)
    truth = labels(x, k)
    fold = truth != k // 2
    out = {"count": len(y), "folded": int(fold.sum()), "native_nyquist": float(vmax)}
    for name, v in [("lookup", lut), ("map", point)]:
        ok = labels(v, k) == truth
        out[name] = dict(
            mae=float(vmax * np.mean(abs(v - x))),
            order_accuracy=ok.mean(),
            folded_accuracy=ok[fold].mean() if fold.any() else None,
        )
        if strata:
            out[name]["correct"] = int(ok.sum())
            for subset, mask in [("folded", fold), ("unfolded", ~fold)]:
                out[name][subset] = dict(
                    count=int(mask.sum()),
                    correct=int(ok[mask].sum()),
                    mae=(
                        float(vmax * np.mean(abs(v[mask] - x[mask])))
                        if mask.any()
                        else None
                    ),
                )
    if strata:
        # Count strict per-voxel wins without treating voxels as independent trials.
        diff = abs(lut - x) - abs(point - x)
        out["paired"] = dict(
            lookup_closer=int((diff < 0).sum()),
            map_closer=int((diff > 0).sum()),
            ties=int((diff == 0).sum()),
            mean_lookup_minus_map=float(vmax * diff.mean()),
        )
    out["posterior_order_accuracy"] = (p.argmax(1) == truth).mean()
    out["posterior_brier"] = np.mean(
        ((p - (truth[:, None] == np.arange(k + 1))) ** 2).sum(1)
    )
    return out


def packet(y, k, center):
    a = y[:, clocks(k)[1][:15]]
    return a - a.mean(1, keepdims=True) if center else a


def synthetic(k):
    rng = np.random.default_rng(811 + k)
    x = rng.uniform(-1, 1, 4096)
    y = np.exp(1j * np.pi * x[:, None] * clocks(k)[1][:15])
    noise = (rng.normal(size=y.shape) + 1j * rng.normal(size=y.shape)) / np.sqrt(2)
    return evaluate(
        y + noise * 10 ** (-rng.uniform(5, 30, (len(x), 1)) / 20), x, k, 1.0
    )


def shift_check(clip, reference, k, vmax):
    """Same 32 starts for all factors. Overlap precludes independent replication."""
    count = 144 - 14 * 8
    if clip.shape != (len(reference), 144):
        raise ValueError("Expected 144 native frames per voxel")
    errors = []
    for start in range(count):
        y = packet(clip[:, start:], k, True)
        a, b = lookup(y, k), tone(y, k)[0]
        errors.append([abs(v - reference) for v in (a, b)])
    errors = np.asarray(errors)
    folded = labels(reference, k) != k // 2
    result = shift_summary(vmax * errors.mean(-1))
    for key, sel in [("folded", folded), ("unfolded", ~folded)]:
        result[key] = (
            shift_summary(vmax * errors[:, :, sel].mean(-1)) if sel.any() else None
        )
    return result


def shift_summary(values):
    count = len(values)
    delta = values[:, 0] - values[:, 1]
    return dict(
        first=0,
        last=count - 1,
        lookup_lower=int((delta < 0).sum()),
        map_lower=int((delta > 0).sum()),
        ties=int((delta == 0).sum()),
        mean_lookup=float(values[:, 0].mean()),
        mean_map=float(values[:, 1].mean()),
        min_delta=float(delta.min()),
        max_delta=float(delta.max()),
        lookup=values[:, 0].tolist(),
        map=values[:, 1].tolist(),
    )


def measured(folder, flow):
    path = folder / "disk.mat"
    if not path.exists():
        urllib.request.urlretrieve(DISK_URL, path)
    y, v = disk(path)
    c = corr(y)
    power = (abs(y) ** 2).mean(-1)
    use = (abs(c) > 0.95) & (power > np.median(power))
    out = {
        "Disk / 2": evaluate(packet(y[use], 2, False), np.angle(c[use]) / np.pi, 2, v)
    }
    if flow:
        from resolve import extract, NYQ

        cache = folder / "clip.npz"
        if not cache.exists():
            np.savez(cache, clips=extract(folder, prefetch=False)[0])
        clips = np.load(cache)["clips"]
        if clips.shape != (2, 3200, 144) or not np.isfinite(clips).all():
            raise ValueError("Invalid Resolve Stroke clip cache")
        z = clips - clips.mean(-1, keepdims=True)
        c = corr(z[1])
        power = (abs(z) ** 2).mean(-1)
        gain = 10 * np.log10(power[1] / power[0])
        for k in (2, 4, 8):
            for j, name in enumerate(["4 mm", "2 mm"]):
                idx = np.arange(800) + 800 * j
                use = idx[(gain[idx] > 6) & (abs(c[idx]) > 0.8)]
                out[f"{name} / {k}"] = evaluate(
                    packet(clips[1, use, 10:], k, True),
                    np.angle(c[use]) / np.pi,
                    k,
                    NYQ,
                    strata=True,
                )
                out[f"{name} / {k}"]["start_check"] = shift_check(
                    clips[1, use], np.angle(c[use]) / np.pi, k, NYQ
                )
    return out


def plot_flow(rows):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), layout="constrained")
    names = [f"{d} mm / {k}" for d in (4, 2) for k in (2, 4, 8)]
    for j, (ax, title, xlabel) in enumerate(
        zip(
            axes,
            [
                "A   All selected voxels",
                "B   Native order recovered",
                "C   Folded voxels only",
            ],
            ["Mean absolute error (m/s)", "Order agreement (%)", "Order agreement (%)"],
        )
    ):
        for dy, method, label, color, marker in [
            (-0.12, "lookup", "Dual-PRF lookup", "#126d76", "o"),
            (0.12, "map", "Tone MAP", "#c45123", "s"),
        ]:
            vals = [rows[n][method] for n in names]
            points = [
                (
                    v["mae"]
                    if j == 0
                    else (
                        100 * v["order_accuracy"]
                        if j == 1
                        else (
                            100 * v["folded_accuracy"]
                            if v["folded_accuracy"] is not None
                            else np.nan
                        )
                    )
                )
                for v in vals
            ]
            ax.scatter(
                points,
                np.arange(6) + dy,
                color=color,
                s=34,
                marker=marker,
                label=label,
                zorder=3,
            )
        labels_ = [
            (
                n.replace(" / ", "  ×")
                if j == 0
                else f"n = {rows[n]['folded']}" if j == 2 else ""
            )
            for n in names
        ]
        ax.set_yticks(range(6), labels_)
        ax.set(title=title, xlabel=xlabel, ylim=(5.55, -0.55))
        if j:
            ax.set_xlim(-4, 104)
            ax.set_xticks([0, 25, 50, 75, 100])
        else:
            ax.set_xlim(left=0)
        ax.tick_params(axis="y", length=0)
        ax.axhline(2.5, color="#9ba8b5", lw=0.8)
        ax.grid(axis="x", alpha=0.22)
        ax.spines[["right", "top", "left"]].set_visible(False)
    for i, key in enumerate(names):
        if not rows[key]["folded"]:
            axes[2].text(
                50,
                i,
                "No folded voxels",
                ha="center",
                va="center",
                color="#526578",
                fontsize=9,
            )
    axes[0].legend(loc="upper right", fontsize=8, frameon=False)
    fig.savefig(OUT / "flow.png", dpi=160)
    plt.close(fig)


def main(folder, flow):
    folder.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    s = {str(k): synthetic(k) for k in [2, 4, 8]}
    r = measured(folder, flow)
    if flow:
        tubes = {k: v for k, v in r.items() if not k.startswith("Disk")}
        from flow_data import URL

        report = {
            "source": URL,
            "packet_size": 15,
            "first_frame_in_clip": 10,
            "reference_frames": 144,
            "starts": [0, 16000],
            "units": "m/s",
            "measured": tubes,
        }
        (OUT / "flow.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        plot_flow(tubes)
    result = {"synthetic": s, "measured": {"Disk / 2": r["Disk / 2"]}}
    (OUT / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        [
            (k, round(v["lookup"]["mae"], 4), round(v["map"]["mae"], 4))
            for k, v in r.items()
        ]
    )
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, rows, metric, label, title in [
        (axs[0], s, "order_accuracy", "Correct order (%)", "Simulated tones"),
        (
            axs[1],
            result["measured"],
            "mae",
            "Mean absolute error (m/s)",
            "Native-rate agreement",
        ),
    ]:
        xx = np.arange(len(rows))
        for offset, name, color, legend in [
            (-0.19, "lookup", "#167679", "Dual-PRF lookup"),
            (0.19, "map", "#ca5e2c", "Tone MAP"),
        ]:
            yy = [
                v[name][metric] * (100 if metric == "order_accuracy" else 1)
                for v in rows.values()
            ]
            ax.bar(xx + offset, yy, width=0.36, label=legend, color=color)
        ax.set_xticks(xx, rows.keys())
        ax.set(
            ylabel=label,
            title=title,
            xlabel="Decimation factor" if ax is axs[0] else "Recording / decimation",
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    axs[0].legend(loc="lower left", fontsize=8)
    fig.savefig(OUT / "paired.png", dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--flow" in sys.argv)
