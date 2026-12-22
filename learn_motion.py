"""Empirical Bayes estimation of tissue motion from unlabelled IQ packets."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax

from benchmark import Acquisition, GRID, log_likelihood, simulate

OUT = Path("results/learn_motion")
U = np.arange(-16, 17, 2) / 1000  # m/s
FINE = np.arange(-128, 129) / 8000
BATCH = 32
COUNT = 512


def log_joint(a, y, grid=GRID, nodes=U):
    """Packet x tissue x blood. Dropped constants are independent of both speeds."""
    return np.stack([log_likelihood(replace(a, tissue_speeds=(u,)), y, grid)
                     for u in nodes], axis=1)


def fit_weights(evidence, steps=100, pseudocount=0.5):
    """Regularized EM. Each component has a symmetric Dirichlet(1+pseudocount) prior."""
    w = np.full(evidence.shape[1], 1/evidence.shape[1])
    history = []
    for _ in range(steps):
        scores = evidence+np.log(w)
        history.append(float(logsumexp(scores, axis=1).sum()+pseudocount*np.log(w).sum()))
        counts = softmax(scores, axis=1).sum(axis=0)+pseudocount
        w = counts/counts.sum()
    return w, history


def packets(a, seed, center):
    rng = np.random.default_rng(seed)
    v = rng.choice(GRID, COUNT)
    u = rng.normal(center, .0025, COUNT)
    y = sum(simulate(a, v, rng, tissue_velocity=u))
    return y, v


def learn(a, y, nodes=U):
    evidence = np.concatenate([logsumexp(log_joint(a, batch, nodes=nodes), axis=2)-np.log(len(GRID))
                               for batch in np.split(y, len(y)//BATCH)])
    return fit_weights(evidence)


def marginal(joint, weights):
    # Subtract a packet-specific constant before summing over tissue velocities.
    density = np.exp(joint-joint.max(axis=(1, 2), keepdims=True))
    mix = np.einsum("tu,buv->btv", weights, density)
    return mix/mix.sum(axis=2, keepdims=True)


def evaluate(a, y, v, learned, fine=None):
    methods = {"Three nodes": np.isin(U, a.tissue_speeds).astype(float),
               "Uniform": np.ones(len(U)), "Learned": learned}
    if fine is not None:
        methods.update({"Uniform fine": np.ones(len(FINE)), "Learned fine": fine})
    nodes = FINE if fine is not None else U
    order = lambda x: np.floor(x/a.period+.5).astype(int)
    classes = np.unique(order(GRID))
    targets = order(v)[:, None] == classes
    scores = []
    for start in range(0, len(y), BATCH):
        joint = log_joint(a, y[start:start+BATCH], nodes=nodes)
        # Each support needs its own offset to avoid underflow.
        three = np.isin(nodes, a.tissue_speeds)
        coarse = np.isin(nodes, U)
        original = marginal(joint[:, three], np.ones((1, three.sum())))
        estimates = marginal(joint[:, coarse], np.stack([np.ones(len(U)), learned]))
        blocks = [original, estimates]
        if fine is not None:
            blocks.append(marginal(joint, np.stack([np.ones(len(FINE)), fine])))
            quarter = marginal(joint[:, ::2], np.ones((1, len(FINE[::2]))))
            blocks.append(quarter)
        p = np.concatenate(blocks, axis=1)
        pk = p @ (order(GRID)[:, None] == classes)
        target = targets[start:start+BATCH, None, :]
        truth = v[start:start+BATCH, None]
        cdf = p.cumsum(axis=-1)
        lo, hi = [GRID[(cdf >= q).argmax(axis=-1)] for q in (.025, .975)]
        scores.append(np.stack([pk.argmax(axis=-1) == target.argmax(axis=-1),
                                ((pk-target)**2).sum(axis=-1),
                                (p@GRID-truth)**2, (lo <= truth) & (truth <= hi),
                                hi-lo], axis=-1))
    scores = np.concatenate(scores)
    idx = np.random.default_rng(128).integers(len(v), size=(2000, len(v)))
    result = {}
    if fine is not None:
        methods["Uniform quarter"] = np.ones(len(FINE[::2]))
    for name, row in zip(methods, scores.mean(axis=0), strict=True):
        acc, brier, mse, coverage, width = row
        result[name] = dict(alias_accuracy=acc, alias_brier=brier, rmse_m_s=mse**.5,
                            coverage95=coverage, width95_m_s=width)
    comparisons = [(2, 1, "learned_minus_uniform")]
    if fine is not None:
        comparisons += [(4, 3, "learned_minus_uniform_fine"), (3, 1, "fine_minus_coarse"),
                        (3, 5, "fine_minus_quarter")]
    for left, right, key in comparisons:
        delta = scores[:, left, 1]-scores[:, right, 1]
        result[key+"_brier_ci95"] = np.quantile(delta[idx].mean(axis=1), [.025, .975]).tolist()
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = dict(nodes_mm_s=(1000*U).tolist(), packets_per_split=COUNT)
    for db in (10, 30):
        a = Acquisition(tissue_db=db)
        train, _ = packets(a, 8100, .006)
        w, history = learn(a, train)
        row = dict(weights=w.tolist(), mean_mm_s=w@U*1000,
                   penalized_log_likelihood_change=history[-1]-history[0])
        fine = None
        if db == 30:
            fine, _ = learn(a, train, FINE)
            row.update(fine_nodes_mm_s=(1000*FINE).tolist(), fine_weights=fine.tolist(),
                       fine_mean_mm_s=fine@FINE*1000)
        for name, center in [("matched", .006), ("reversed", -.006)]:
            test, truth = packets(a, 8101, center)
            row[name] = evaluate(a, test, truth, w, fine)
        results[str(db)] = row
        print(db, row["matched"], flush=True)
    (OUT/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
