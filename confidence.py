"""Error detection and split conformal alias-order sets under tissue shift."""
from pathlib import Path
import json
from time import perf_counter
from resource import getrusage, RUSAGE_SELF

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn

from amortized import observations, features, V, sp
from selective import LABELS, order, entropy, diagnostic

OUT = Path('results/confidence')
SEEDS = [103, 104, 105, 106, 107]
TRAIN, HEAD, CAL, TEST = 32768, 8192, 4096, 4096
CASES = ['Gaussian', 'Mixture', 'Skewed', 'Drift']


def tissue(kind):
    if kind == 'Mixture':
        return .7*sp.kernel(3)+.3*np.exp(-sp.K*.0012*abs(sp.DT))
    if kind == 'Skewed':
        return (.8*sp.kernel(3)*np.exp(-1j*sp.K*.005*sp.DT)
                +.2*sp.kernel(7)*np.exp(1j*sp.K*.020*sp.DT))
    if kind == 'Drift':
        # Linear change in tissue speed from -35 to +35 mm/s during one packet.
        u = .035*sp.T*(sp.T/sp.T[-1]-1)
        return sp.kernel(4)*np.exp(1j*sp.K*np.subtract.outer(u, u))
    raise ValueError(kind)


def packets(seed, n, kind='Gaussian'):
    if kind == 'Gaussian':
        y, v = observations(seed, n)
    else:
        rng = np.random.default_rng(seed)
        v = rng.choice(V, n)
        u = rng.choice(sp.U, n)
        power = rng.choice([100., 1000., 10000.], n)
        d = sp.A.phasor(v)
        c = d[:, :, None]*sp.A.blood*d[:, None, :].conj()
        c += power[:, None, None]*tissue(kind)*np.exp(1j*sp.K*u[:, None, None]*sp.DT)
        z = (rng.normal(size=d.shape)+1j*rng.normal(size=d.shape))/np.sqrt(2)
        y = (np.linalg.cholesky(c+.01*np.eye(16))@z[:, :, None])[:, :, 0]
    return y, np.searchsorted(LABELS, order(v))


def fit(x, y, seed, width=128, epochs=18, out=len(LABELS)):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], width), nn.ReLU(), nn.Linear(width, out))
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    generator = torch.Generator().manual_seed(307)
    for k in range(epochs):
        if k == epochs-3:
            opt.param_groups[0]['lr'] = .0005
        for idx in torch.randperm(len(x), generator=generator).split(512):
            loss = nn.functional.cross_entropy(net(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def inputs(p, residual=None):
    cols = [np.sort(p), entropy(p)[:, None]]
    if residual is not None:
        cols.append(np.log(np.maximum(residual[:, None], 1e-8)))
    return torch.Tensor(np.hstack(cols))


def cutoff(p, label, alpha=.1):
    scores = 1-p[np.arange(len(p)), label]
    rank = int(np.ceil((len(scores)+1)*(1-alpha)))
    return np.sort(scores)[rank-1] if rank <= len(scores) else np.inf


def metrics(err, score):
    n = len(err)
    m = int(err.sum())
    curve = err[np.argsort(score)].cumsum()/np.arange(1, n+1)
    auc = (rankdata(score)[err].sum()-m*(m+1)/2)/(m*(n-m))
    return np.array([auc, curve.mean(), curve[n*4//5-1]])


@torch.no_grad()
def predict(net, x):
    return net(x).softmax(1).numpy().astype(float)


def evaluate(probs, label, residual, heads, limits):
    disagreement = entropy(probs.mean(0))-entropy(probs).mean(0)
    rows, sets, errors = {}, [], []
    for p, pair, limit in zip(probs, heads, limits):
        err = p.argmax(1) != label
        errors.append(err)
        inside = (1-p <= limit)
        sets.append([inside[np.arange(len(label)), label].mean(), inside.sum(1).mean(), err.mean()])
        scores = {'Entropy': entropy(p), 'Ensemble': disagreement, 'Residual': residual,
                  'Risk net': predict(pair[0], inputs(p))[:, 1],
                  'Risk + physics': predict(pair[1], inputs(p, residual))[:, 1]}
        for name, score in scores.items():
            rows.setdefault(name, []).append(metrics(err, score))
    stats = {k: dict(mean=np.mean(v, 0).tolist(), per_seed=np.array(v).tolist()) for k, v in rows.items()}
    # Resample the same packet indices across all five initializations.
    idx = np.random.default_rng(433).integers(len(label), size=(1000, len(label)))
    hits = np.mean([1-p[np.arange(len(label)), label] <= t for p, t in zip(probs, limits)], axis=0)
    return dict(methods=stats, set_and_error=np.mean(sets, 0).tolist(), by_seed=sets,
                coverage_ci=np.quantile(hits[idx].mean(1), [.025, .975]).tolist())


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    y, label = packets(8010, TRAIN)
    x = torch.Tensor(features(y))
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-7)
    def transform(y):
        return (torch.Tensor(features(y))-mu)/sd
    x = (x-mu)/sd
    yh, labels = packets(8020, HEAD)
    xh = transform(yh)
    res = diagnostic('Residual', yh, None, None)
    yc, lc = packets(8030, CAL)
    xc = transform(yc)
    nets, heads, limits = [], [], []
    for seed in SEEDS:
        net = fit(x, torch.LongTensor(label), seed)
        p = predict(net, xh)
        errors = torch.LongTensor((p.argmax(1) != labels).astype(int))
        pair = [fit(inputs(p, a), errors, seed+100, width=32, epochs=24, out=2)
                for a in (None, res)]
        limits.append(cutoff(predict(net, xc), lc))
        nets.append(net)
        heads.append(pair)
        print('Trained', seed, flush=True)
    results = {}
    timings = []
    for i, kind in enumerate(CASES):
        y, label = packets(8040+i, TEST, kind)
        for rep in range(4):
            start = perf_counter()
            feats = transform(y)
            p = np.stack([predict(net, feats) for net in nets])
            residual = diagnostic('Residual', y, None, None)
            for pair, pi in zip(heads, p):
                predict(pair[1], inputs(pi, residual))
            if rep:
                timings.append(1e6*(perf_counter()-start)/TEST)
        results[kind] = evaluate(p, label, residual, heads, limits)
        print(kind, results[kind]['set_and_error'], flush=True)
    report = dict(seeds=SEEDS, sizes=[TRAIN, HEAD, CAL, TEST], results=results, thresholds=limits,
                  metrics=['error_auroc', 'aurc', 'risk_at_80pct'], set_and_error=['coverage','size','error'],
                  median_us=np.median(timings), torch=str(torch.__version__),
                  peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)
    (OUT/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    plot(results)


def plot(r):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.85), layout='constrained')
    x = np.arange(len(r))
    for j, (name, c) in enumerate(zip(r['Gaussian']['methods'],
            ['#25557e', '#925990', '#bd650c', '#65a3b7', '#087459'])):
        y = [v['methods'][name]['mean'][0] for v in r.values()]
        axes[0].plot(x, y, marker='o', color=c, label=name, markersize=4, ls=['-', '--', ':', '-.', '-'][j])
    axes[0].set(title='Detection of incorrect orders', ylabel='Error AUROC')
    axes[0].axhline(.5, color='gray', ls=':')
    y = np.array([v['set_and_error'][0] for v in r.values()])
    lo, hi = np.array([v['coverage_ci'] for v in r.values()]).T
    axes[1].bar(x, y*100, width=.6, color='#25557e', yerr=np.array([y-lo, hi-y])*100, capsize=3)
    axes[1].axhline(90, color='#bd650c', ls='--')
    axes[1].set(title='Split conformal sets at 90% nominal', ylabel='Coverage (%)', ylim=(0, 102))
    for ax in axes:
        ax.set_xticks(x, list(r))
        ax.grid(axis='y', alpha=.18)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=5, fontsize=9)
    fig.savefig(OUT/'risk.png', dpi=140)


if __name__ == '__main__':
    main()
