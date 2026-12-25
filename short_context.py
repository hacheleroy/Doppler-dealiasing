"""Diagnostic only. Scramble a frozen network's neighbourhood or reverse velocity."""

import torch
import numpy as np
import matplotlib.pyplot as plt
from short_iq import OUT, VN, simulate, target, save, lag
from short_flow import features, restore


@torch.no_grad()
def main():
    q, u, b, v, m, db, p = simulate(96, 71601)
    truth = target(v, p, 4)
    f, r = features(q[..., :4])
    cnn = restore(False)
    a = cnn(f)[:, 0].numpy()
    shuffled = torch.randperm(1024, generator=torch.Generator().manual_seed(411))
    scrambled = cnn(f.flatten(-2)[:, :, shuffled].reshape(f.shape))[:, 0]
    restored = scrambled.flatten(1)[:, shuffled.argsort()].reshape(a.shape).numpy()
    flip = -cnn(features(q[..., :4].conj())[0])[:, 0].numpy()
    rows = {}
    for name, pred in [
        ("cnn", a),
        ("shuffled", restored),
        ("conjugate", flip),
        ("zero", 0),
        ("raw", lag(q[..., :4])),
    ]:
        e = (pred - truth) * VN
        mse = (e**2 * m).sum((1, 2))
        rows[name] = dict(
            rmse=float(np.sqrt(mse.sum() / m.sum())),
            per_field_mse=(mse / m.sum((1, 2))).tolist(),
            rmse_by_db={
                int(x): float(np.mean(e[m & (db[:, None, None] == x)] ** 2) ** 0.5)
                for x in np.unique(db)
            },
        )
    save("context", rows)
    i = 0
    fig, ax = plt.subplots(1, 4, figsize=(10, 2.85), layout="constrained")
    for axis, img, name in zip(
        ax,
        [truth, lag(q[..., :4]), a, restored],
        ["Reference", "Raw Kasai", "Spatial CNN", "Shuffled input"],
    ):
        im = axis.imshow(img[i] * VN, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
        axis.set(title=name, xticks=[], yticks=[])
    fig.colorbar(im, ax=ax, shrink=0.73, label="Axial velocity (m/s)")
    fig.savefig(OUT / "context.png", dpi=165)
    print({k: x["rmse"] for k, x in rows.items()}, db[i])


if __name__ == "__main__":
    main()
