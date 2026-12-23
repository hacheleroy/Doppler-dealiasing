"""When should Doppler inference abandon the neural shortlist?"""
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax, xlogy
from scipy.stats import rankdata

from amortized import V, make_bank, observations, sp, student, teacher, train

OUT = Path("results/selective")
SEEDS = (521, 525, 526)


def fit_member(seed):
    y, _ = observations(seed, 32768)
    bank = make_bank()
    p = np.vstack([teacher(x, bank) for x in np.split(y, 128)])
    return train(y, p)[0]


def order(v):
    return np.floor(v/sp.A.period+.5).astype(int)


LABELS = np.unique(order(V))
IND = order(V)[:, None] == LABELS


def shortlist(q, threshold=.95):
    ranking = np.argsort(-q, axis=1)
    ordered = np.take_along_axis(q, ranking, axis=1)
    k = (ordered.cumsum(axis=1) < threshold).sum(axis=1, keepdims=True)+1
    return ranking.argsort(axis=1) < k


def robust_bank(bank):
    # Half of the total mass on each spectral family (27 versus 9 terms).
    tail = [sp.bank(u, -.3, db, V) for u in sp.U for db in (20, 30, 40)]
    return (np.vstack([bank[0]]+[x for x, _ in tail]),
            np.concatenate([bank[1]]+[ld-np.log(3.) for _, ld in tail]))


def separate(bank):
    return [(bank[0][m], bank[1][m]) for m in
            [np.tile(sel, len(bank[0])//len(V)) for sel in IND.T]]


def packed(y):
    return sp.pack(y[:, :, None]*y[:, None, :].conj())


def restricted(y, mask, banks):
    """Only score retained orders, stabilizing across tissue and blood nodes."""
    x = packed(y)
    scores = np.full(mask.shape, -np.inf)
    for j, (prec, ld) in enumerate(banks):
        rows = np.flatnonzero(mask[:, j])
        if not len(rows):
            continue
        z = x[rows]@prec.T
        z += ld
        z *= -1
        mx = z.max(axis=1)
        z -= mx[:, None]
        np.exp(z, out=z)
        scores[rows, j] = mx+np.log(z.sum(axis=1))
    return softmax(scores, axis=1)


def full(y, bank):
    z = packed(y)@bank[0].T
    z += bank[1]
    z *= -1
    z -= z.max(axis=1, keepdims=True)
    np.exp(z, out=z)
    z = z.reshape(len(y), -1, len(V)).sum(axis=1)@IND
    return z/z.sum(axis=1, keepdims=True)


def entropy(q):
    return -xlogy(q, q).sum(axis=-1)


def diagnostic(name, y, q, models):
    if name == "Entropy":
        return entropy(q)
    if name == "Disagreement":
        ps = np.stack([q]+[student(y, model)@IND for model in models[1:]])
        return entropy(ps.mean(0))-entropy(ps).mean(0)
    if name == "Residual":
        # Gaussian tissue spectra are smooth. Measure energy outside their
        # leading temporal eigenvectors against unit blood power + noise.
        _, basis = np.linalg.eigh(sp.kernel(8))
        return np.mean(np.abs(y@basis[:, :-5])**2, axis=1)/1.01
    raise ValueError(name)


def infer(y, name, models, banks, mix, thresholds):
    if name == "Full mixture":
        return full(y, mix)
    q = student(y, models[0])@IND
    if name == "Student":
        return q
    mask = shortlist(q)
    reject = (diagnostic(name, y, q, models) > thresholds[name] if name in thresholds
              else np.zeros(len(y), dtype=bool))
    out = np.empty_like(q)
    if reject.any():
        out[reject] = full(y[reject], mix)
    if (~reject).any():
        out[~reject] = restricted(y[~reject], mask[~reject], banks)
    return out


def evaluate(models, out=OUT):
    out.mkdir(exist_ok=True, parents=True)
    bank = make_bank()
    mix = robust_bank(bank)
    banks = separate(bank)
    validation, _ = observations(7301, 4096)
    qval = student(validation, models[0])@IND
    gates = ["Entropy", "Disagreement", "Residual"]
    thresholds = {k: np.quantile(diagnostic(k, validation, qval, models), .95) for k in gates}
    methods = ["Student", "Shortlist", *gates, "Full mixture"]
    report = dict(train_seeds=SEEDS, thresholds=thresholds)
    metrics = {}
    diagnostics = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.65), layout="constrained")
    for label, shifted in [("Gaussian", False), ("Lorentzian", True)]:
        batches = [observations(seed, 512, shifted) for seed in range(7401, 7409)]
        y, v = map(np.concatenate, zip(*batches))
        hit = order(v)[:, None] == LABELS
        q = student(y, models[0])@IND
        mask = shortlist(q)
        stats = {"recall": (hit & mask).any(axis=1).mean(),
                 "orders": mask.sum(axis=1).mean()}
        diagnostics[label] = {k: diagnostic(k, y, q, models) for k in gates}
        calls = {name: (lambda x, name=name: infer(x, name, models, banks, mix, thresholds))
                 for name in methods}
        predictions = {name: np.vstack([fn(x) for x, _ in batches]) for name, fn in calls.items()}
        # Paired warm wall timings include the gate and all rescoring.
        times = {k: [] for k in methods}
        for j in range(7):
            for name in np.roll(methods, j):
                start = perf_counter()
                calls[name](batches[0][0])
                times[name].append((perf_counter()-start)*1e6/512)
        bootstrap = np.random.default_rng(788).integers(len(v), size=(1000, len(v)))
        for name, p in predictions.items():
            fallback = np.full(len(v), name == "Full mixture")
            if name in gates:
                fallback = diagnostics[label][name] > thresholds[name]
            brier = ((p-hit)**2).sum(axis=1)
            diff = brier-((predictions["Shortlist"]-hit)**2).sum(axis=1)
            stats[name] = dict(accuracy=(p.argmax(axis=1) == hit.argmax(axis=1)).mean(),
                               brier=brier.mean(), fallback=fallback.mean(),
                               delta_brier_ci=np.quantile(diff[bootstrap].mean(1), [.025, .975]).tolist(),
                               retained=((hit & mask).any(axis=1) | fallback).mean()
                               if name != "Student" else None,
                               median_us=np.median(times[name][1:]))
        metrics[label] = stats
        print(label, stats, flush=True)
    report.update(metrics)
    report["auroc"] = {}
    for k in gates:
        a, b = [v[k] for v in diagnostics.values()]
        report["auroc"][k] = (rankdata(np.r_[a, b])[len(a):].mean()-(len(b)+1)/2)/len(a)
    for ax, metric, title in zip(axes, ["fallback", "brier"],
                                 ["Packets sent to full mixture (%)", "Alias-order Brier score"]):
        pos = np.arange(5)
        for i, (label, scores) in enumerate(metrics.items()):
            v = np.array([scores[m][metric] for m in methods[1:]])
            ax.bar(pos+(i-.5)*.37, v*(100 if metric == "fallback" else 1), width=.37,
                   color=["#17677c", "#ce6d33"][i], label=label)
        ax.set_xticks(pos, ["Shortlist", "Entropy", "Ensemble", "Residual", "Full"], rotation=22, ha="right")
        ax.set_title(title)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.savefig(out/"gates.png", dpi=150)
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    evaluate([fit_member(seed) for seed in SEEDS])
