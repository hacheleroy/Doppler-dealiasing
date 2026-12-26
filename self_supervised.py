"""Learn a four-echo conditional density using only withheld fifth echoes."""

from pathlib import Path
import json, sys
import numpy as np
from scipy.special import softmax
import torch
from torch import nn
import matplotlib.pyplot as plt
from packet_posterior import prepare, clips, operators, lag, BANK

OUT = Path("results/self_supervised")
TRAIN = np.arange(8)
TEST = np.arange(10, 16)


def features(y):
    # Remove arbitrary constant phase and gain, retain relative modulation.
    if y.shape[1] != 4:
        raise ValueError("Four inputs required")

    def gram(a):
        u = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-20)
        return (u[:, :, None] * u[:, None, :].conj()).reshape(len(a), -1)

    d = y - y.mean(1, keepdims=True)
    g = np.column_stack([gram(y), gram(d)])
    ratio = np.linalg.norm(d, axis=1) / np.maximum(np.linalg.norm(y, axis=1), 1e-20)
    return np.column_stack([g.real, g.imag, np.log(np.maximum(1e-6, ratio))])


def rows(a, packets):
    return (
        len(a["ref"]) * np.asarray(packets)[:, None] + np.arange(len(a["ref"]))
    ).ravel()


def train(a, seed, conditional=True, initial=None):
    torch.manual_seed(seed)
    j = rows(a, TRAIN if initial is None else [0, 1])
    x = torch.Tensor(features(a["y"][j]))
    base = torch.Tensor(a["ll"][j])
    target = torch.Tensor(np.log(a["d"][j].clip(min=1e-35)))
    net = (
        nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, len(BANK)))
        if conditional
        else nn.Linear(x.shape[1], len(BANK))
    )
    if not conditional:
        nn.init.zeros_(net.weight)
        net.weight.requires_grad_(False)
    if initial is not None:
        net.load_state_dict(initial.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    for _ in range(32 if initial is None else 12):
        for i in torch.randperm(len(x)).split(256):
            corr = net(x[i])
            lp = (base[i] + corr).log_softmax(-1)
            loss = (
                -torch.logsumexp(lp + target[i], dim=1).mean()
                + 0.001 * corr.square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def predict(a, j, net=None):
    logits = a["ll"][j].copy()
    if net is not None:
        with torch.no_grad():
            logits += net(torch.Tensor(features(a["y"][j]))).numpy()
    w = softmax(logits, axis=-1)
    return {k: (w * a[k][j]).sum(1) for k in ("echo", "speed", "d")}


def score(a, ix, forecasts):
    j = rows(a, ix)
    held = a["held"][j]
    shape = (len(ix), -1)
    mean = {k: np.mean([f[k] for f in forecasts], axis=0) for k in forecasts[0]}
    sq = abs(mean["echo"] - held) ** 2
    den = abs(a["y"][j, -1] - held) ** 2
    v = abs(mean["speed"].reshape(shape) - a["ref"]) * a["v"]
    out = dict(
        ratio=float(np.sqrt(sq.sum() / den.sum())),
        per_packet_ratio=np.sqrt(
            sq.reshape(shape).sum(1) / den.reshape(shape).sum(1)
        ).tolist(),
        all_mae=float(v.mean()),
        selected_mae=float(v[:, a["select"]].mean()),
    )
    if "d" in mean:
        log = np.log(mean["d"])
        out.update(
            log_score=float(log.mean()),
            per_packet_log=log.reshape(shape).mean(1).tolist(),
            seed_log_scores=[float(np.log(f["d"]).mean()) for f in forecasts],
        )
    return out


def evaluate(a, ix, trained):
    j = rows(a, ix)
    res = {"Bayes": score(a, ix, [predict(a, j)])}
    for label, nets in trained.items():
        res[label] = score(a, ix, [predict(a, j, net) for net in nets])
    y = a["y"][j]
    for label, offset in [("Raw", np.zeros(len(j))), ("Centred", y.mean(1))]:
        v = lag(y - offset[:, None])
        z = offset + (y[:, -1] - offset) * np.exp(1j * np.pi * v)
        res[label] = score(a, ix, [dict(speed=v, echo=z)])
    return res


def plot(r):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    names = ["4 mm", "2 mm", "Disk"]
    for i, (m, color) in enumerate(
        zip(
            ["Bayes", "Constant", "Conditional", "Centred", "Raw"],
            ["#627a90", "#deb775", "#097d73", "#795b98", "#c75830"],
        )
    ):
        for j, key in enumerate(["log_score", "ratio", "all_mae"]):
            if j == 0 and i > 2:
                continue
            val = [
                r[n]["test"][m][key] - (r[n]["test"]["Bayes"][key] if j == 0 else 0)
                for n in names
            ]
            ax[j].bar(
                np.arange(3) + 0.165 * (i - (1 if j == 0 else 2)),
                val,
                0.16,
                label=m,
                color=color,
            )
    for i, title in enumerate(
        ["A   Log score gain", "B   Fifth echo", "C   Late reference"]
    ):
        ax[i].set(
            xticks=range(3),
            xticklabels=names,
            title=title,
            ylabel=[
                "nats / echo vs Bayes",
                "IQ error / persistence",
                "All-ROI MAE (m/s)",
            ][i],
        )
        ax[i].axhline([0, 1, 0][i], color=".3", ls=":", lw=1)
        ax[i].spines[["top", "right"]].set_visible(False)
    ax[1].set_ylim(top=ax[1].get_ylim()[1] * 1.45)
    ax[1].legend(fontsize=8, ncol=2)
    fig.savefig(OUT / "forecast.png", dpi=150)
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.4), layout="constrained")
    for j, key in enumerate(["log_score", "ratio"]):
        for i, (split, m, label, col) in enumerate(
            [
                ("test", "Conditional", "Other tube", "#c56030"),
                ("two_local", "Adapted", "Other + 2 local", "#7560a4"),
                ("two_local", "Local only", "2 local", "#5298bc"),
                ("same_tube", "Conditional", "8 local", "#087974"),
            ]
        ):
            diff = [r[n][split][m][key] - r[n]["test"]["Bayes"][key] for n in names[:2]]
            ax[j].bar(
                np.arange(2) + 0.18 * (i - 1.5), diff, 0.17, color=col, label=label
            )
        ax[j].axhline(0, color=".2", lw=0.8)
        ax[j].set(
            xticks=[0, 1],
            xticklabels=names[:2],
            title=[
                "A   Log score change (higher is better)",
                "B   Error change (lower is better)",
            ][j],
            ylabel=["nats / echo", "IQ error / persistence"][j],
        )
        ax[j].spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=8, ncol=2, loc="lower center")
    ax[0].set_ylim(bottom=-0.51)
    fig.savefig(OUT / "adapt.png", dpi=150)


def main(cache):
    op = operators()
    data = {name: prepare(q, v, n, dc, op) for name, q, v, n, dc in clips(cache)}
    trained = {}
    for name in ["4 mm", "2 mm"]:
        trained[name] = {
            key: [train(data[name], s, c) for s in (501, 502, 503)]
            for c, key in [(False, "Constant"), (True, "Conditional")]
        }
    result = {}
    for name, other in [("4 mm", "2 mm"), ("2 mm", "4 mm"), ("Disk", None)]:
        models = (
            trained[other]
            if other
            else {k: trained["4 mm"][k] + trained["2 mm"][k] for k in trained["4 mm"]}
        )
        ix = TEST if other else np.arange(4)
        scores = evaluate(data[name], ix, models)
        result[name] = dict(
            source=other or "both tubes", packets=ix.tolist(), test=scores
        )
        if other:
            few = [
                train(data[name], s, True, net)
                for s, net in zip((501, 502, 503), models["Conditional"])
            ]
            fresh = [
                train(
                    data[name],
                    s,
                    True,
                    nn.Sequential(
                        nn.Linear(65, 32), nn.SiLU(), nn.Linear(32, len(BANK))
                    ),
                )
                for s in (501, 502, 503)
            ]
            result[name]["two_local"] = evaluate(
                data[name], ix, {"Adapted": few, "Local only": fresh}
            )
        if other:
            result[name]["same_tube"] = evaluate(data[name], ix, trained[name])
        print(
            name,
            [
                (
                    k,
                    (
                        round(v["log_score"] - scores["Bayes"]["log_score"], 4)
                        if "log_score" in v
                        else None
                    ),
                    round(v["ratio"], 4),
                    round(v["all_mae"], 4),
                )
                for k, v in scores.items()
            ],
        )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    plot(result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
