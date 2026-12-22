"""Distil the velocity posterior of a finite Gaussian mixture into a small MLP."""
import json
from itertools import product
from pathlib import Path
from time import process_time

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import log_softmax, softmax

from robustness import spectra as sp

OUT = Path("results/amortized")
V = np.linspace(-2, 2, 201)
NUISANCE = list(product(sp.U, [2, 4, 8], [20, 30, 40]))


def observations(seed, n, shifted=False):
    rng = np.random.default_rng(seed)
    ind = rng.integers(len(V), size=n)
    group = rng.integers(len(NUISANCE), size=n)
    z = (rng.normal(size=(n, 16))+1j*rng.normal(size=(n, 16)))/np.sqrt(2)
    y = np.empty_like(z)
    for i, (u, width, power) in enumerate(NUISANCE):
        select = group == i
        cov = sp.components(u, -.3 if shifted else width, power, V[ind[select]])
        y[select] = (np.linalg.cholesky(cov)@z[select, :, None])[..., 0]
    return y, V[ind]


def make_bank():
    items = [sp.bank(u, s, db, V) for u, s, db in NUISANCE]
    return np.vstack([x for x, _ in items]), np.concatenate([ld for _, ld in items])


def teacher(y, bank):
    precision, logdet = bank
    packed = sp.pack(y[:, :, None]*y[:, None, :].conj())
    ll = -(packed@precision.T)-logdet
    return softmax(ll, axis=1).reshape(len(y), -1, len(V)).sum(axis=1)


def features(y):
    # Remove the three strongest smooth temporal modes. Retain global phase invariance.
    _, basis = np.linalg.eigh(sp.kernel(8))
    residual = y@basis[:, :-3]
    energy = np.sum(abs(residual)**2, axis=1, keepdims=True)
    z = residual@basis[:, :-3].T
    outer = z[:, :, None]*z[:, None, :].conj()
    return np.column_stack([sp.pack(outer)/np.maximum(energy, 1e-12), np.log(energy+1e-12)])


def loss_grad(x, p, params):
    a, b, c, d = params
    h = np.maximum(0, x@a+b)
    logq = log_softmax(h@c+d, axis=1)
    g = (np.exp(logq)-p)/len(x)
    dh = (g@c.T)*(h > 0)
    return -np.sum(p*logq)/len(x), [x.T@dh, dh.sum(0), h.T@g, g.sum(0)]


def train(y, p, epochs=32):
    rng = np.random.default_rng(520)
    x = features(y)
    mu, sd = x.mean(0), x.std(0)+1e-8
    x = (x-mu)/sd
    params = [rng.normal(size=(x.shape[1], 192))*.06, np.zeros(192),
              rng.normal(size=(192, len(V)))*.04, np.zeros(len(V))]
    first = [np.zeros_like(w) for w in params]
    second = [np.zeros_like(w) for w in params]
    step = 0
    history = []
    for epoch in range(epochs):
        total = 0.
        for idx in np.array_split(rng.permutation(len(x)), len(x)//256):
            step += 1
            loss, gradients = loss_grad(x[idx], p[idx], params)
            total += loss*len(idx)
            for j, g in enumerate(gradients):
                first[j] = .9*first[j]+.1*g
                second[j] = .999*second[j]+.001*g*g
                m = first[j]/(1-.9**step)
                v = second[j]/(1-.999**step)
                params[j] -= (.002 if epoch < 24 else .0005)*m/(np.sqrt(v)+1e-8)
        history.append(total/len(x))
    return (mu, sd, *params), history


def student(y, model):
    mu, sd, a, b, c, d = model
    h = np.maximum(0, (features(y)-mu)/sd@a+b)
    return softmax(h@c+d, axis=1)


def metrics(p, ref, truth):
    def order(v):
        return np.floor(v/sp.A.period+.5).astype(int)
    labels = np.unique(order(V))
    mass = p@(order(V)[:, None] == labels)
    targets = order(truth)[:, None] == labels
    lo, hi = [V[np.argmax(p.cumsum(axis=1) >= q, axis=1)] for q in (.025, .975)]
    return dict(tv=.5*np.abs(p-ref).sum(axis=1).mean(),
                accuracy=(mass.argmax(axis=1) == targets.argmax(axis=1)).mean(),
                brier=np.square(mass-targets).sum(axis=1).mean(),
                coverage95=((truth >= lo) & (truth <= hi)).mean(),
                width=(hi-lo).mean(), rmse=np.mean((p@V-truth)**2)**.5)


def timed(f, y):
    times = []
    for _ in range(6):
        start = process_time()
        p = f(y)
        times.append((process_time()-start)*1e6/len(y))
    return p, np.median(times[1:])


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    bank = make_bank()
    start = process_time()
    y, _ = observations(521, 32768)
    p = np.vstack([teacher(batch, bank) for batch in np.split(y, 128)])
    model, loss = train(y, p)
    results = dict(offline_cpu_s=process_time()-start, training_ce=loss)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.1), layout="constrained")
    for ax, label in zip(axes, ["Gaussian", "Lorentzian"]):
        y, truth = observations(522, 1024, shifted=label == "Lorentzian")
        ref, t0 = timed(lambda data: teacher(data, bank), y)
        pred, t1 = timed(lambda data: student(data, model), y)
        results[label] = {"Teacher": metrics(ref, ref, truth), "Student": metrics(pred, ref, truth),
                          "teacher_us": t0, "student_us": t1}
        # Show a typical packet by distance to the reference.
        i = np.argsort(abs(pred-ref).sum(axis=1))[len(y)//2]
        for name, prob, color in [("Teacher", ref, "#17657b"), ("Student", pred, "#de7028")]:
            ax.plot(V, prob[i], lw=1.7, color=color, label=name)
        ax.axvline(truth[i], color=".35", ls=":", label="Truth")
        ax.set(xlabel="Blood velocity (m/s)", title=label+" tissue")
        results[label]["example_index"] = int(i)
    axes[0].set_ylabel("Probability per velocity bin")
    axes[0].legend(fontsize=8)
    fig.savefig(OUT/"student.png", dpi=150)
    (OUT/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
